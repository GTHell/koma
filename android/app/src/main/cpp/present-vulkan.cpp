// SPDX-License-Identifier: LicenseRef-AGPL-3.0-only-OpenSSL
//
// Milestone 1: pure Vulkan 1.1 zero-copy present path for chiaki-ng Android.
//
// WHY THIS EXISTS
// The GLES path (GLSurfaceView + SurfaceTexture + samplerExternalOES) cannot share buffers with
// Vulkan without a CPU round trip, and its RENDERMODE_CONTINUOUSLY loop competes with the decoder.
// This replaces it with:
//
//   AMediaCodec -> Surface(ImageReader, PRIVATE, USAGE_GPU_SAMPLED_IMAGE)
//               -> AHardwareBuffer  (NEVER locked)
//               -> VkImage          (VK_ANDROID_external_memory_android_hardware_buffer)
//               -> YCbCr conversion sampler  (zero CPU colour conversion)
//               -> swapchain present (MAILBOX when available)
//
// No AHardwareBuffer_lock, no glReadPixels, no memcpy of pixels, no vkQueueWaitIdle in the frame
// loop. Decode and presentation are separate threads joined only by an atomic newest-frame handle,
// so the decoder never waits for a present and a present never waits for a decode. That is what
// removes the input lag.
//
// Deliberately NO optical flow here. This is the throughput harness: if a plain blit cannot hold
// 60 Hz in well under 1 ms of GPU time, adding flow stages is pointless.

#include <jni.h>
#include <android/log.h>

// AHardwareBuffer, VK_ANDROID_external_memory_android_hardware_buffer and the ImageReader
// PRIVATE path all require API 26. minSdk is 24, so the whole presenter is compiled out below
// that level and the Java side falls back to the ordinary SurfaceView path.
#include <android/api-level.h>
#include <sys/system_properties.h>
#if __ANDROID_API__ >= 26

#include <android/hardware_buffer.h>
#include <android/hardware_buffer_jni.h>
#include <android/native_window.h>
#include <android/native_window_jni.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <algorithm>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#include <vulkan/vulkan.h>
#include <vulkan/vulkan_android.h>

#define PV_TAG "VkPresent"
#define PV_LOGI(...) __android_log_print(ANDROID_LOG_INFO,  PV_TAG, __VA_ARGS__)
#define PV_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, PV_TAG, __VA_ARGS__)
#define PV_LOGW(...) __android_log_print(ANDROID_LOG_WARN,  PV_TAG, __VA_ARGS__)

#define PV_TRY(x) do { VkResult _r = (x); if(_r != VK_SUCCESS) { \
    PV_LOGE("%s: %s (%d)", #x, vkstr(_r), (int)_r); return -1; } } while(0)

namespace {

constexpr int RING = 3;          // frames in flight
constexpr float TARGET_HZ = 60.0f;


// Debug override: `adb shell setprop debug.pv.rotation 180` (and debug.pv.ycbcr 0|1|2).
// The rotation is read every frame so the correct angle can be found by screenshot instead of by
// rebuilding, and the value baked in once known.
static int propInt(const char* name, int fallback)
{
    char buf[PROP_VALUE_MAX] = {0};
    int n = __system_property_get(name, buf);
    if(n <= 0) return fallback;
    return atoi(buf);
}

const char* vkstr(VkResult r)
{
    switch(r) {
    case VK_SUCCESS: return "VK_SUCCESS";
    case VK_ERROR_OUT_OF_HOST_MEMORY: return "OUT_OF_HOST_MEMORY";
    case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "OUT_OF_DEVICE_MEMORY";
    case VK_ERROR_INITIALIZATION_FAILED: return "INITIALIZATION_FAILED";
    case VK_ERROR_DEVICE_LOST: return "DEVICE_LOST";
    case VK_ERROR_FORMAT_NOT_SUPPORTED: return "FORMAT_NOT_SUPPORTED";
    case VK_ERROR_SURFACE_LOST_KHR: return "SURFACE_LOST";
    case VK_ERROR_OUT_OF_DATE_KHR: return "OUT_OF_DATE";
    default: return "other";
    }
}

uint32_t memType(VkPhysicalDevice phys, uint32_t bits, VkMemoryPropertyFlags want)
{
    VkPhysicalDeviceMemoryProperties mp{};
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    for(uint32_t i = 0; i < mp.memoryTypeCount; i++)
        if((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & want) == want) return i;
    return UINT32_MAX;
}

VkShaderModule moduleFromSpv(VkDevice dev, const uint32_t* code, uint32_t words, const char* what)
{
    VkShaderModuleCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    ci.codeSize = (size_t)words * 4;
    ci.pCode = code;
    VkShaderModule m = VK_NULL_HANDLE;
    VkResult r = vkCreateShaderModule(dev, &ci, nullptr, &m);
    if(r != VK_SUCCESS) {
        PV_LOGE("vkCreateShaderModule(%s): %s", what, vkstr(r));
        return VK_NULL_HANDLE;
    }
    return m;
}

// One imported decode buffer. Created once per AHardwareBuffer and reused forever.
struct ImportedFrame {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkDescriptorSet desc = VK_NULL_HANDLE;
    // Manual YUV path (concrete 2-plane import): per-plane views and a 4-binding set.
    VkImageView viewY = VK_NULL_HANDLE;     // plane 0, R8_UNORM
    VkImageView viewUV = VK_NULL_HANDLE;    // plane 1, R8G8_UNORM (R=Cb, G=Cr)
    VkDescriptorSet descP = VK_NULL_HANDLE;
    bool planes = false;
    const void* descPrevKey = nullptr;     // AHB key currently bound to descP bindings 2/3
    uint32_t w = 0, h = 0;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
};

struct Presenter {
    ANativeWindow* window = nullptr;

    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t qfam = 0;

    VkSurfaceKHR surface = VK_NULL_HANDLE;
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    VkFormat swapFormat = VK_FORMAT_UNDEFINED;
    VkExtent2D extent{};
    std::vector<VkImage> swapImages;
    std::vector<VkImageView> swapViews;
    // Counter-rotation needed by the shader, derived from the surface's currentTransform.
    int rotation = 0;
    // Codec output is stored bottom-up relative to how we sample it: a vertical flip is needed,
    // and a 180 rotation would flip horizontally as well (upright but mirrored).
    int flipY = 1;
    VkRenderPass renderPass = VK_NULL_HANDLE;
    std::vector<VkFramebuffer> framebuffers;

    VkCommandPool cmdPool = VK_NULL_HANDLE;
    VkCommandBuffer cmds[RING]{};
    VkSemaphore semAcquire[RING]{};
    VkSemaphore semRender[RING]{};
    VkFence fence[RING]{};
    uint32_t frameIdx = 0;

    VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
    VkDescriptorPool descPool = VK_NULL_HANDLE;
    VkPipelineLayout pipeLayout = VK_NULL_HANDLE;
    VkPipeline blit = VK_NULL_HANDLE;

    // Manual YUV path: 4-binding descriptor layout (curr Y/UV, prev Y/UV), own pipeline.
    VkDescriptorSetLayout setLayoutPlanes = VK_NULL_HANDLE;
    VkDescriptorPool descPoolPlanes = VK_NULL_HANDLE;
    VkPipelineLayout pipeLayoutPlanes = VK_NULL_HANDLE;
    VkPipeline blitPlanes = VK_NULL_HANDLE;
    VkSampler plainSampler = VK_NULL_HANDLE;

    // YCbCr conversion: one per buffer family. Sampled 4:2:0 conversion happens in the texture
    // unit, so the shader sees RGB and the CPU never touches chroma.
    VkSampler ycbcrSampler = VK_NULL_HANDLE;
    VkSamplerYcbcrConversion ycbcrConv = VK_NULL_HANDLE;
    uint64_t ycbcrExternalFormat = 0;
    // How vendor-private AHBs are imported, resolved on the first buffer of a session:
    // 0 = external format (VK_FORMAT_UNDEFINED + VkExternalFormatANDROID, driver decides layout),
    // 1 = concrete VK_FORMAT_G8_B8R8_2PLANE_420_UNORM (spec-defined NV12 layout). Forced with
    //     debug.pv.import; -1 (auto) tries concrete first and falls back to external.
    int importMode = -1;

    // Frame source. 0 = AHB ImageReader (zero-copy; dead on UBWC decoders), 1 = decoder
    // ByteBuffer output copied into Vulkan-owned linear NV12 images (debug.pv.src, default 1:
    // this device's decoder only emits UBWC, which no linear GPU read can decode).
    int srcMode = 1;
    ImportedFrame yuvRing[3];
    uint8_t* yuvMap[3] = {};              // mapped host memory per ring slot
    VkDeviceSize yuvPlaneOff[3][2] = {};  // [slot][plane] byte offsets from subresource layout
    VkDeviceSize yuvPitch[3][2] = {};     // [slot][plane] row pitches in bytes
    bool ringReady = false;
    int yuvNewest = -1, yuvPrev = -1;     // guarded by pubMutex
    uint64_t yuvPts[3] = {};               // codec PTS (us) per ring slot, same guard
    uint64_t yuvInNs[3] = {};              // steady-clock ingest time per slot (latency probe)
    // End-to-end latency of REAL frames: decode-arrival -> present submit. The eye's
    // 'latency' is exactly this plus the display's own vblank wait.
    double latSumMs = 0.0, latMaxMs = 0.0;
    uint64_t latN = 0;
    // Console pacing telemetry: per-PAIR true pts delta, accumulated on the present
    // thread and logged/reset on the 5 s rate cadence. pts is the ENCODE timestamp,
    // so these deltas are the console's own frame pacing - network/decode jitter
    // does not touch them (that's the point).
    uint32_t paceN = 0, paceBad = 0;        // pairs counted / pts missing or insane
    double paceSum = 0.0, paceSq = 0.0;
    double paceMin = 1e9, paceMax = 0.0;
    uint32_t paceHist[8] = {};             // <25, 25-30, 30-33, 33-35, 35-38, 38-43, 43-50, 50+ ms
    uint32_t vidW = 0, vidH = 0;          // stream resolution, set on the first decoded frame

    // ---- Stage-2 classical frame generation (all resources lazily created) ----
    // debug.pv.fg: 0 = off, 1 = forward extrapolation (alpha 1.5, present real immediately),
    //              2 = early-midpoint interpolation (alpha 0.35, hold one frame).
    // The compute chain runs on a WORKER THREAD: the present loop stays sub-ms, so presents
    // track decodes 1:1 and the ring slots never sit exposed long enough to be reused mid-read.
    int fgBroken = 0;                     // set when fgInit fails; stops retrying
    bool fgReady = false;
    std::atomic<uint64_t> fgOutReady{0};  // seq of the newest CPU-confirmed synthetic frame
    uint64_t fgLastShown = 0;             // render-loop side: last presented synth seq
    // Rubber-instead-of-drop (PxPlay behaviour): when a synth slot is presented and no new
    // real has arrived, the present loop asks the worker to extrapolate the SAME pair one
    // further display interval out. Starved slots then show fresh warped content instead of
    // a repeat, and the panel never falls back to a 30 Hz beat.
    std::atomic<int> fgChaseReq{0};       // pending chase requests (present -> worker)
    // App settings (settings screen), overridable per session by the debug props:
    std::atomic<int> tuneSharp{300};      // unsharp strength x100
    std::atomic<int> tuneChase{1};        // keep 60 Hz through console stalls
    std::atomic<int> tuneGridlock{0};     // present reals on a fixed display phase
    // VK_GOOGLE_display_timing: lets us report when a frame ACTUALLY reached the glass,
    // so "latency" is a measurement (submit vs actualPresentTime) rather than inference.
    bool displayTiming = false;
    PFN_vkGetRefreshCycleDurationGOOGLE fnGetCycle = nullptr;
    PFN_vkGetPastPresentationTimingGOOGLE fnGetPast = nullptr;
    uint64_t dispBaseNs = 0;              // steady-clock ns paired with the first report
    static const int kDispRing = 64;
    uint64_t dispSubmitNs[kDispRing] = {}; // presentID -> submit time (CLOCK_MONOTONIC)
    // SCHEDULED PRESENT (debug.pv.sched): instead of letting the frame queue wherever it
    // lands, target a specific vsync. Submitting for the NEXT refresh pins the frame to a
    // known scanout slot; leaving desiredPresentTime = 0 lets SurfaceFlinger queue it into
    // whatever slot is free, which is where the extra refresh intervals come from.
    // ON by default: measured on device, aiming each present at the next refresh cut
    // submit->glass from 41.9 ms to 20-28 ms with an even R S R S cadence. The clock-skew
    // EMA below removes the constant offset that would otherwise land every target a
    // refresh late. debug.pv.sched 0 disables it.
    bool     schedOn = propInt("debug.pv.sched", 1) != 0;
    uint64_t refreshNs = 16666667ull;      // filled from vkGetRefreshCycleDurationGOOGLE
    uint64_t schedNextNs = 0;              // next vsync we intend to hit
    double   timingCompMs = 0.0;           // measured offset between our clock and scanout
    bool     refreshKnown = false;
    bool     timingHave = false;
    uint64_t schedGridNs = 0;             // absolute refresh grid for scheduled present
    double dispLatSumMs = 0.0, dispLatMaxMs = 0.0;
    uint64_t dispLatN = 0;
    double fgLastAlpha = 1.5;             // compose alpha of the last consumed pair
    double fgLastEmaMs = 33.34;           // console-clock EMA the pair was paced against
    // Worker-side diagnostics: wall time per synth pair (submit round trips + CPU GM solve
    // included), how many missed the 16.7 ms present slot, and the CPU GM solve cost.
    std::atomic<uint64_t> fgWN{0};
    std::atomic<uint64_t> fgWLatNs{0};
    std::atomic<uint64_t> fgWMaxNs{0};
    std::atomic<uint64_t> fgWLate{0};
    std::atomic<uint64_t> fgGmNs{0};
    std::atomic<uint64_t> fgGmN{0};
    std::atomic<double> fgGmMagSum{0.0};   // |GM translation| px, pan-speed telemetry
    std::atomic<double> fgGmMagMax{0.0};
    // Frame generation selected by the APP SETTING (0 = off, 1 = extrapolation), set from Kotlin
    // at open(). The debug.pv.fg prop overrides this for bring-up only.
    std::atomic<int> fgAppMode{0};
    int fgPairsDone = 0;

    // FG resources (see fgInit).
    struct FgImage {
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        uint32_t w = 0, h = 0;
    };
    FgImage fgColor[3];                    // triple-buffered RGBA8 copies of the real frames
    FgImage fgOut;                         // wfg_synth output (RGBA8)
    FgImage fgLumaP[4], fgLumaC[4];        // luma pyramids, levels 0..3
    FgImage fgCStab[2];                    // global-motion-stabilised curr luma, levels 3 and 2
    FgImage fgFlowLv[2];                   // solved flow at level-3/level-2 dims (full-res px)
    FgImage fgFlowZero;                    // flat predictor for the coarsest level
    FgImage fgFwd, fgBwd;                  // full-res flow pair for wfg_synth
    FgImage fgSel;                         // half-res select map (fg_sel): winning vector + cost
    VkRenderPass fgRenderPass = VK_NULL_HANDLE;
    VkFramebuffer fgFB[3] = {};            // one per fgColor triple-buffer slot
    VkDescriptorSetLayout fgSetLayout = VK_NULL_HANDLE;
    VkPipelineLayout fgPipeLayout = VK_NULL_HANDLE;
    VkDescriptorPool fgDescPool = VK_NULL_HANDLE;
    VkDescriptorSet fgSets[16] = {};
    // fgSets indices: 0 lumaP, 1 lumaC, 2-4 downsampleP L0->1..L2->3, 5-7 downsampleC,
    // 8 reduce, 9 prewarp L3, 10 prewarp L2, 11 flow L3, 12 flow L2, 13 expand, 14 synth.
    VkPipeline fgPipes[8] = {};            // luma, downsample, reduce, prewarp, flow, expand, synth, select
    VkBuffer fgUbo = VK_NULL_HANDLE;
    VkDeviceMemory fgUboMem = VK_NULL_HANDLE;
    uint8_t* fgUboMap = nullptr;
    // UBO regions (one host buffer): 0 SimpleU(level3), 16 SimpleU(level2), 32 SimpleU(expand),
    // 48 SynthU(48B), 96 GmBlock(64B).
    VkBuffer fgPartials = VK_NULL_HANDLE;  // 512 threads * 32 floats
    VkDeviceMemory fgPartMem = VK_NULL_HANDLE;
    float* fgPartMap = nullptr;
    VkCommandPool fgCmdPool = VK_NULL_HANDLE;
    VkCommandBuffer fgCmd = VK_NULL_HANDLE;
    VkFence fgFence = VK_NULL_HANDLE;
    // Edge-triggered objective dump (debug.pv.fgdump): each NEW value dumps the current pair.
    // Read back luma/flow/synth content so zero-flow and copy-only synth show up as numbers.
    VkBuffer fgDumpBuf = VK_NULL_HANDLE;
    VkDeviceMemory fgDumpMem = VK_NULL_HANDLE;
    uint8_t* fgDumpMap = nullptr;
    int fgDumpToken = 0;
    int fgPrevRingSlot = -1;
    uint64_t fgPrevPairNs = 0;
    VkDescriptorSet fgPresentDesc = VK_NULL_HANDLE;   // fgOut blit -> swapchain (p->setLayout)
    VkPipeline fgBlitPlanes = VK_NULL_HANDLE;         // planes blit variant for the UNORM offscreen pass
    VkDescriptorSet fgCopySets[3] = {};               // ring slot -> fgColor offscreen copy (bindings 0..3)
    // Present-cadence HUD: host-formatted text (R/S/D per second + GPU ms), drawn top-left.
    VkBuffer hudBuf = VK_NULL_HANDLE;
    VkDeviceMemory hudMem = VK_NULL_HANDLE;
    uint32_t* hudMap = nullptr;
    VkDescriptorSetLayout hudSetLayout = VK_NULL_HANDLE;
    VkPipelineLayout hudPipeLayout = VK_NULL_HANDLE;
    VkDescriptorPool hudPool = VK_NULL_HANDLE;
    VkDescriptorSet hudSet = VK_NULL_HANDLE;
    VkPipeline hudPipe = VK_NULL_HANDLE;
    // Worker thread plumbing: the loop notifies a pending pair; the chain consumes the newest.
    std::thread fgThread;
    std::mutex fgMtx;
    std::condition_variable fgCv;
    // The Vulkan spec requires a VkQueue to be externally synchronized: the FG worker and the
    // present loop submit to the same queue from two threads, so every queue access goes
    // through this. Adreno answers unlocked concurrent submits with INITIALIZATION_FAILED.
    std::mutex queueMtx;
    bool fgWake = false;
    bool fgQuit = false;
    struct FgPair {
        uint64_t seq;
        int ringSlot;
        int model, range;
        double ptsDms = 0.0;        // true console interval of this pair (encode pts delta)
    } fgPending{};
    double fgPaceEmaMs = 0.0;      // EMA of ptsDms - the smoothed console clock (worker side)
    uint64_t fgSeq = 0;                   // pairs handed to the worker (fgMtx)
    int fgThreadPairs = 0;                // worker-side: pairs consumed (thread-local state base)
    float fgGm[6] = {};                   // worker-thread-private solved affine
    float fgGmPrev[6] = {};               // affine solved for the previous pair
    float fgGmPrev2[6] = {};              // affine two pairs ago (velocity source)
    int   fgGmHave = 0;                   // 0 none, 1 one pair, 2+ velocity available

    VkQueryPool queryPool = VK_NULL_HANDLE;
    bool haveTimestamps = false;

    std::unordered_map<uint64_t, ImportedFrame> cache;
    std::mutex cacheMutex;

    std::mutex pubMutex;
    AHardwareBuffer* newest = nullptr;
    AHardwareBuffer* previous = nullptr;

    std::atomic<bool> running{false};
    std::atomic<bool> dirty{false};
    std::atomic<bool> blendNext{false};
    std::thread renderThread;

    std::atomic<double> lastGpuUs{0.0};
    std::atomic<uint64_t> nPresented{0};
    std::atomic<uint64_t> nBlend{0};
    std::atomic<uint64_t> nImport{0};
    std::atomic<uint64_t> nSynth{0};
    std::atomic<uint64_t> nDecode{0};

    bool ready = false;
};

} // namespace

#include "pv_vert.h"
#include "pv_frag.h"
#include "pv_frag_planes.h"
#include "pv_hud.h"

// Stage-2 classical frame generation (see framegen-vulkan.cpp for the engine description).
// The presenter embeds the same seven compute shaders and runs them on its own device, so the
// generated frames share the present queue with no cross-instance/cross-device buffers.
#include "of3_luma_spv.h"
#include "of3_downsample_spv.h"
#include "of3_gm_reduce_spv.h"
#include "of3_gm_prewarp_spv.h"
#include "of3_flow_spv.h"
#include "of3_expand_spv.h"
#include "wfg_synth_spv.h"

// VK_GOOGLE_display_timing entry points, resolved from the driver when present.
typedef VkResult (VKAPI_PTR *PFN_vkGetRefreshCycleDurationGOOGLE)(
    VkDevice, VkSwapchainKHR, VkRefreshCycleDurationGOOGLE*);
typedef VkResult (VKAPI_PTR *PFN_vkGetPastPresentationTimingGOOGLE)(
    VkDevice, VkSwapchainKHR, uint32_t*, VkPastPresentationTimingGOOGLE*);
#include "fg_sel_spv.h"

namespace {

// ---------------------------------------------------------------------------------------------
// Device bring-up
// ---------------------------------------------------------------------------------------------
int createInstanceAndDevice(Presenter* p)
{
    const char* exts[] = {
        VK_KHR_SURFACE_EXTENSION_NAME,
        VK_KHR_ANDROID_SURFACE_EXTENSION_NAME,
    };
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "chiaki-ng-vkpresent";
    app.apiVersion = VK_API_VERSION_1_1;

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    ici.enabledExtensionCount = 2;
    ici.ppEnabledExtensionNames = exts;
    PV_TRY(vkCreateInstance(&ici, nullptr, &p->instance));

    uint32_t n = 0;
    vkEnumeratePhysicalDevices(p->instance, &n, nullptr);
    if(n == 0) { PV_LOGE("no physical devices"); return -1; }
    std::vector<VkPhysicalDevice> devs(n);
    vkEnumeratePhysicalDevices(p->instance, &n, devs.data());
    p->phys = devs[0];

    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(p->phys, &props);
    PV_LOGI("device: %s api=%u.%u.%u", props.deviceName,
            VK_VERSION_MAJOR(props.apiVersion), VK_VERSION_MINOR(props.apiVersion),
            VK_VERSION_PATCH(props.apiVersion));

    VkAndroidSurfaceCreateInfoKHR sci{};
    sci.sType = VK_STRUCTURE_TYPE_ANDROID_SURFACE_CREATE_INFO_KHR;
    sci.window = p->window;
    PV_TRY(vkCreateAndroidSurfaceKHR(p->instance, &sci, nullptr, &p->surface));

    uint32_t qn = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(p->phys, &qn, nullptr);
    std::vector<VkQueueFamilyProperties> qs(qn);
    vkGetPhysicalDeviceQueueFamilyProperties(p->phys, &qn, qs.data());
    bool found = false;
    for(uint32_t i = 0; i < qn; i++) {
        VkBool32 present = VK_FALSE;
        vkGetPhysicalDeviceSurfaceSupportKHR(p->phys, i, p->surface, &present);
        if((qs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && present) {
            p->qfam = i; found = true; break;
        }
    }
    if(!found) { PV_LOGE("no graphics+present queue"); return -1; }

    // Required device extensions. Each is checked; a missing one is logged rather than assumed.
    // VK_KHR_dynamic_rendering is deliberately NOT requested: Adreno 650 does not expose it, and
    // asking for a missing feature fails vkCreateDevice outright. A classic render pass is used.
    const char* want[] = {
        VK_KHR_SWAPCHAIN_EXTENSION_NAME,
        VK_ANDROID_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME,
        VK_KHR_SAMPLER_YCBCR_CONVERSION_EXTENSION_NAME,
    };
    uint32_t dn = 0;
    vkEnumerateDeviceExtensionProperties(p->phys, nullptr, &dn, nullptr);
    std::vector<VkExtensionProperties> avail(dn);
    vkEnumerateDeviceExtensionProperties(p->phys, nullptr, &dn, avail.data());
    // Capability report for the QCOM hardware block matcher (the reference RP6 frame-gen
    // layer estimates motion with textureBlockMatchSADQCOM in the texture unit instead of
    // shader ALU search - 2.1 ms for the whole chain at 1080p). Whether THIS Adreno 650
    // driver exposes it decides if that path is even available to us, so log the answer
    // rather than assuming either way.
    {
        bool hasIP = false, hasBM = false;
        for(uint32_t i = 0; i < dn; i++) {
            if(strcmp(avail[i].extensionName, "VK_QCOM_image_processing") == 0) hasIP = true;
            if(strcmp(avail[i].extensionName, "VK_QCOM_image_processing2") == 0) hasBM = true;
        }
        PV_LOGI("caps: VK_QCOM_image_processing=%d VK_QCOM_image_processing2=%d (of %u device extensions)",
                hasIP ? 1 : 0, hasBM ? 1 : 0, dn);
    }
    std::vector<const char*> enable;
    for(const char* w : want) {
        bool ok = false;
        for(auto& a : avail) if(std::strcmp(a.extensionName, w) == 0) { ok = true; break; }
        if(ok) { enable.push_back(w); PV_LOGI("extension: %s", w); }
        else PV_LOGW("extension MISSING: %s", w);
    }
    // Present-timing capability probe: with VK_GOOGLE_display_timing we can (a) MEASURE the
    // real display latency instead of inferring it and (b) schedule each present to a
    // specific vsync instead of hoping FIFO lands on the next one. Logged on every start so
    // the decision is data, not assumption.
    static const char* kDisplayTiming = "VK_GOOGLE_display_timing";
    bool hasDisplayTiming = false;
    for(auto& a : avail) if(std::strcmp(a.extensionName, kDisplayTiming) == 0) hasDisplayTiming = true;
    PV_LOGI("display timing: VK_GOOGLE_display_timing %s", hasDisplayTiming ? "AVAILABLE" : "missing");
    if(hasDisplayTiming) { enable.push_back(kDisplayTiming); p->displayTiming = true; }

    VkPhysicalDeviceSamplerYcbcrConversionFeatures ycbcrFeat{};
    ycbcrFeat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SAMPLER_YCBCR_CONVERSION_FEATURES;
    ycbcrFeat.samplerYcbcrConversion = VK_TRUE;


    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = p->qfam;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.pNext = &ycbcrFeat;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = (uint32_t)enable.size();
    dci.ppEnabledExtensionNames = enable.data();
    PV_TRY(vkCreateDevice(p->phys, &dci, nullptr, &p->device));
    // Resolve display-timing entry points now that the device exists.
    if(p->displayTiming) {
        p->fnGetCycle = (PFN_vkGetRefreshCycleDurationGOOGLE)
            vkGetDeviceProcAddr(p->device, "vkGetRefreshCycleDurationGOOGLE");
        p->fnGetPast  = (PFN_vkGetPastPresentationTimingGOOGLE)
            vkGetDeviceProcAddr(p->device, "vkGetPastPresentationTimingGOOGLE");
        if(!p->fnGetCycle || !p->fnGetPast) p->displayTiming = false;
        PV_LOGI("display timing funcs: cycle=%p past=%p", (void*)p->fnGetCycle, (void*)p->fnGetPast);
    }

    vkGetDeviceQueue(p->device, p->qfam, 0, &p->queue);

    // 64-bit timestamps, so one query is enough.
    VkPhysicalDeviceProperties2 p2{};
    p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    VkPhysicalDeviceLimits& lim = props.limits;
    p->haveTimestamps = lim.timestampComputeAndGraphics != 0;
    return 0;
}

int createSwapchain(Presenter* p)
{
    VkSurfaceCapabilitiesKHR caps{};
    PV_TRY(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(p->phys, p->surface, &caps));

    p->extent = caps.currentExtent;
    if(p->extent.width == UINT32_MAX) {
        p->extent.width = (uint32_t)ANativeWindow_getWidth(p->window);
        p->extent.height = (uint32_t)ANativeWindow_getHeight(p->window);
    }

    uint32_t fn = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(p->phys, p->surface, &fn, nullptr);
    std::vector<VkSurfaceFormatKHR> fmts(fn);
    vkGetPhysicalDeviceSurfaceFormatsKHR(p->phys, p->surface, &fn, fmts.data());
    // UNORM swapchain, not _SRGB.
    //
    // Video Y'CbCr decode (narrow expansion + BT.709 matrix) yields DISPLAY-READY nonlinear
    // R'G'B' — gamma is already baked into the samples, no transfer function may be applied
    // anywhere. An _SRGB attachment makes the hardware re-encode on store (double gamma):
    // lifted blacks and clipped highlights, the "brightness maxed" look. _SRGB would only be
    // right for a shader doing its math in linear light and encoding at the end.
    //
    // Overridable: adb shell setprop debug.pv.swfmt <vkFormat>    (43=RGBA8_SRGB 37=RGBA8_UNORM)
    p->swapFormat = fmts[0].format;
    VkColorSpaceKHR cs = fmts[0].colorSpace;
    for(auto& f : fmts)
        PV_LOGI("surface format[%d] format=%d colorSpace=%d", (int)(&f - fmts.data()),
                (int)f.format, (int)f.colorSpace);
    for(auto& f : fmts) {
        if(f.format == VK_FORMAT_R8G8B8A8_UNORM) { p->swapFormat = f.format; cs = f.colorSpace; break; }
    }
    {
        int forced = propInt("debug.pv.swfmt", -1);
        if(forced > 0) { p->swapFormat = (VkFormat)forced; PV_LOGI("swapchain format forced=%d", forced); }
        PV_LOGI("swapchain chosen format=%d colorSpace=%d", (int)p->swapFormat, (int)cs);
    }

    // NO +1: minImageCount + 1 hands the compositor a spare image, which FIFO will happily
    // queue a frame into - up to a full extra vblank of latency the user feels as input lag
    // with no visual benefit (the loop already paces at 60). Latency budget check on device:
    // decode->present submit is 0.3 ms, so queue depth is the whole remaining term.
    // Override for A/B: adb shell setprop debug.pv.extraimg 1
    uint32_t imgCount = (uint32_t)caps.minImageCount + (propInt("debug.pv.extraimg", 0) ? 1u : 0u);
    if(imgCount < 2u) imgCount = 2u;
    if(caps.maxImageCount && imgCount > caps.maxImageCount) imgCount = caps.maxImageCount;

    // FIFO, always. MAILBOX was chosen for latency, but it made presentation a race between the
    // loop's SOFTWARE 16.67 ms clock and the panel's hardware vblank clock: whenever the two
    // disagree (a 59.94 Hz panel vs a 60.00 Hz clock, or scheduling jitter), the compositor
    // silently drops or repeats a frame and the eye reads a periodic pulse as "still 30 fps"
    // even while the present-rate log says a perfect 60. FIFO makes the display itself pace the
    // loop: the image queue blocks acquire, locking every presented frame to exactly one vblank.
    // The loop's software grid gate still prevents running more than one slot ahead, so FIFO's
    // queue stays 0-1 deep and costs at most one vblank when the clocks beat.
    // Overridable for A/B: adb shell setprop debug.pv.pm 1   (1 = MAILBOX, 0/unset = FIFO)
    uint32_t pmn = 0;
    vkGetPhysicalDeviceSurfacePresentModesKHR(p->phys, p->surface, &pmn, nullptr);
    std::vector<VkPresentModeKHR> pms(pmn);
    vkGetPhysicalDeviceSurfacePresentModesKHR(p->phys, p->surface, &pmn, pms.data());
    VkPresentModeKHR mode = VK_PRESENT_MODE_FIFO_KHR;
    if(propInt("debug.pv.pm", 0) != 0)
        for(auto m : pms) if(m == VK_PRESENT_MODE_MAILBOX_KHR) mode = m;
    if(std::find(pms.begin(), pms.end(), mode) == pms.end())
        mode = VK_PRESENT_MODE_FIFO_KHR;

    VkSwapchainCreateInfoKHR sci{};
    sci.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    sci.surface = p->surface;
    sci.minImageCount = imgCount;
    sci.imageFormat = p->swapFormat;
    sci.imageColorSpace = cs;
    sci.imageExtent = p->extent;
    sci.imageArrayLayers = 1;
    sci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    sci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    // Rotation handling.
    //
    // preTransform tells the presentation engine whether the CONTENT we supply is already in the
    // surface's transform. Setting it to currentTransform means "do not rotate for me", which
    // forces the app to pre-rotate — and produces 90-degree-sideways video if it does not.
    //
    // Preferred: claim IDENTITY and let the compositor apply the device rotation, so the shader
    // stays a plain blit. Only if IDENTITY is unsupported do we keep currentTransform and
    // counter-rotate in the shader.
    if(caps.supportedTransforms & VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR) {
        sci.preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
        // The compositor will rotate our content BY currentTransform. To end up upright we must
        // pre-rotate by the complementary angle: 90 -> 270, 180 -> 180, 270 -> 90.
        int deg = 0;
        switch(caps.currentTransform) {
        case VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR:  deg = 90;  break;
        case VK_SURFACE_TRANSFORM_ROTATE_180_BIT_KHR: deg = 180; break;
        case VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR: deg = 270; break;
        default: deg = 0; break;
        }
        // Measured on this device with IDENTITY: shader 0 gave an upside-down image (180 error)
        // and shader 270 gave 90 degrees right, i.e. error = (180 + shader) mod 360. So the
        // upright value is 180, not the complementary angle.
        (void)deg;
        p->rotation = 0;
        p->flipY = 1;
        PV_LOGI("preTransform=IDENTITY; currentTransform=%d -> shader rotation=%d",
                (int)caps.currentTransform, p->rotation);
    } else {
        sci.preTransform = caps.currentTransform;
        switch(caps.currentTransform) {
        case VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR:  p->rotation = 90;  break;
        case VK_SURFACE_TRANSFORM_ROTATE_180_BIT_KHR: p->rotation = 180; break;
        case VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR: p->rotation = 270; break;
        default: p->rotation = 0; break;
        }
        PV_LOGI("preTransform=CURRENT; shader rotation=%d (identity unsupported)", p->rotation);
    }
    sci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    sci.presentMode = mode;
    sci.clipped = VK_TRUE;
    PV_TRY(vkCreateSwapchainKHR(p->device, &sci, nullptr, &p->swapchain));

    uint32_t sn = 0;
    vkGetSwapchainImagesKHR(p->device, p->swapchain, &sn, nullptr);
    p->swapImages.resize(sn);
    vkGetSwapchainImagesKHR(p->device, p->swapchain, &sn, p->swapImages.data());
    p->swapViews.resize(sn);
    for(uint32_t i = 0; i < sn; i++) {
        VkImageViewCreateInfo vci{};
        vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        vci.image = p->swapImages[i];
        vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vci.format = p->swapFormat;
        vci.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        PV_TRY(vkCreateImageView(p->device, &vci, nullptr, &p->swapViews[i]));
    }
    // Classic render pass: clear to black, store for present.
    VkAttachmentDescription ca{};
    ca.format = p->swapFormat;
    ca.samples = VK_SAMPLE_COUNT_1_BIT;
    ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    ca.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    ca.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    ca.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    ca.finalLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;

    VkAttachmentReference ref{ 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &ref;

    VkSubpassDependency dep{};
    dep.srcSubpass = VK_SUBPASS_EXTERNAL;
    dep.dstSubpass = 0;
    dep.srcStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep.srcAccessMask = 0;
    dep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;

    VkRenderPassCreateInfo rpci{};
    rpci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpci.attachmentCount = 1;
    rpci.pAttachments = &ca;
    rpci.subpassCount = 1;
    rpci.pSubpasses = &sub;
    rpci.dependencyCount = 1;
    rpci.pDependencies = &dep;
    PV_TRY(vkCreateRenderPass(p->device, &rpci, nullptr, &p->renderPass));

    p->framebuffers.resize(sn);
    for(uint32_t i = 0; i < sn; i++) {
        VkFramebufferCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fci.renderPass = p->renderPass;
        fci.attachmentCount = 1;
        fci.pAttachments = &p->swapViews[i];
        fci.width = p->extent.width;
        fci.height = p->extent.height;
        fci.layers = 1;
        PV_TRY(vkCreateFramebuffer(p->device, &fci, nullptr, &p->framebuffers[i]));
    }

    PV_LOGI("swapchain format=%d colorSpace=%d", (int)p->swapFormat, (int)cs);
    PV_LOGI("swapchain %ux%u images=%u mode=%s", p->extent.width, p->extent.height, sn,
            mode == VK_PRESENT_MODE_MAILBOX_KHR ? "MAILBOX" : "FIFO");
    return 0;
}

int createCommandResources(Presenter* p)
{
    VkCommandPoolCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = p->qfam;
    PV_TRY(vkCreateCommandPool(p->device, &pci, nullptr, &p->cmdPool));

    VkCommandBufferAllocateInfo cbi{};
    cbi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbi.commandPool = p->cmdPool;
    cbi.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbi.commandBufferCount = RING;
    PV_TRY(vkAllocateCommandBuffers(p->device, &cbi, p->cmds));

    VkSemaphoreCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    for(int i = 0; i < RING; i++) {
        PV_TRY(vkCreateSemaphore(p->device, &sci, nullptr, &p->semAcquire[i]));
        PV_TRY(vkCreateSemaphore(p->device, &sci, nullptr, &p->semRender[i]));
        PV_TRY(vkCreateFence(p->device, &fci, nullptr, &p->fence[i]));
    }

    VkQueryPoolCreateInfo qpi{};
    qpi.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qpi.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpi.queryCount = RING * 2;
    if(vkCreateQueryPool(p->device, &qpi, nullptr, &p->queryPool) != VK_SUCCESS) {
        PV_LOGW("no query pool: GPU timing disabled");
        p->queryPool = VK_NULL_HANDLE;
        p->haveTimestamps = false;
    }
    return 0;
}

int createDescriptorsAndPipeline(Presenter* p)
{
    VkDescriptorSetLayoutBinding binds[2]{};
    for(int i = 0; i < 2; i++) {
        binds[i].binding = (uint32_t)i;
        binds[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        binds[i].descriptorCount = 1;
        binds[i].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    }
    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 2;
    dslci.pBindings = binds;
    PV_TRY(vkCreateDescriptorSetLayout(p->device, &dslci, nullptr, &p->setLayout));

    // Manual YUV path: curr Y/UV + prev Y/UV, all sampled with the plain sampler.
    VkDescriptorSetLayoutBinding pbinds[4]{};
    for(int i = 0; i < 4; i++) {
        pbinds[i].binding = (uint32_t)i;
        pbinds[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        pbinds[i].descriptorCount = 1;
        pbinds[i].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    }
    VkDescriptorSetLayoutCreateInfo pdslci{};
    pdslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    pdslci.bindingCount = 4;
    pdslci.pBindings = pbinds;
    PV_TRY(vkCreateDescriptorSetLayout(p->device, &pdslci, nullptr, &p->setLayoutPlanes));

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    pcr.offset = 0;
    pcr.size = sizeof(int) * 3 + sizeof(float);   // { mode, rotation, flipY, sharpK }

    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &p->setLayout;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    PV_TRY(vkCreatePipelineLayout(p->device, &plci, nullptr, &p->pipeLayout));

    // Manual YUV path push constants: { mode, rotation, flipY, model, range }.
    VkPushConstantRange ppcr{};
    ppcr.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    ppcr.offset = 0;
    ppcr.size = sizeof(int) * 5 + sizeof(float);   // + sharpK
    VkPipelineLayoutCreateInfo pplci{};
    pplci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pplci.setLayoutCount = 1;
    pplci.pSetLayouts = &p->setLayoutPlanes;
    pplci.pushConstantRangeCount = 1;
    pplci.pPushConstantRanges = &ppcr;
    PV_TRY(vkCreatePipelineLayout(p->device, &pplci, nullptr, &p->pipeLayoutPlanes));

    VkDescriptorPoolSize sz{};
    sz.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    sz.descriptorCount = 16 * 2;
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    dpci.maxSets = 16;
    dpci.poolSizeCount = 1;
    dpci.pPoolSizes = &sz;
    PV_TRY(vkCreateDescriptorPool(p->device, &dpci, nullptr, &p->descPool));

    VkDescriptorPoolSize psz{};
    psz.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    psz.descriptorCount = 16 * 4;
    VkDescriptorPoolCreateInfo pdpci{};
    pdpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pdpci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    pdpci.maxSets = 16;
    pdpci.poolSizeCount = 1;
    pdpci.pPoolSizes = &psz;
    PV_TRY(vkCreateDescriptorPool(p->device, &pdpci, nullptr, &p->descPoolPlanes));

    // Plain sampler for the per-plane views: no YCbCr conversion anywhere in the chain.
    VkSamplerCreateInfo psi{};
    psi.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    psi.magFilter = VK_FILTER_LINEAR;
    psi.minFilter = VK_FILTER_LINEAR;
    psi.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    psi.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    psi.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    psi.maxLod = 0.0f;
    PV_TRY(vkCreateSampler(p->device, &psi, nullptr, &p->plainSampler));

    VkShaderModule vs = moduleFromSpv(p->device, pv_blit_vert_spv, pv_blit_vert_spv_word_count, "blit.vert");
    VkShaderModule fs = moduleFromSpv(p->device, pv_blit_frag_spv, pv_blit_frag_spv_word_count, "blit.frag");
    VkShaderModule fsp = moduleFromSpv(p->device, pv_blit_planes_frag_spv,
                                      pv_blit_planes_frag_spv_word_count, "blit_planes.frag");
    if(!vs || !fs || !fsp) return -1;

    // Identical fixed-function state for both blit pipelines; only the fragment stage and the
    // layout differ.
    auto makePipeline = [&](VkShaderModule f, VkPipelineLayout layout, VkPipeline* out) -> int {
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vs;
        stages[0].pName = "main";
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = f;
        stages[1].pName = "main";

        VkPipelineVertexInputStateCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        VkPipelineInputAssemblyStateCreateInfo ia{};
        ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkPipelineViewportStateCreateInfo vps{};
        vps.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        vps.viewportCount = 1;
        vps.scissorCount = 1;
        VkPipelineRasterizationStateCreateInfo rs{};
        rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{};
        ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = 0xf;
        VkPipelineColorBlendStateCreateInfo cb{};
        cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cb.attachmentCount = 1;
        cb.pAttachments = &cba;
        VkDynamicState dyn[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
        VkPipelineDynamicStateCreateInfo ds{};
        ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        ds.dynamicStateCount = 2;
        ds.pDynamicStates = dyn;

        VkGraphicsPipelineCreateInfo gp{};
        gp.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gp.renderPass = p->renderPass;
        gp.stageCount = 2;
        gp.pStages = stages;
        gp.pVertexInputState = &vi;
        gp.pInputAssemblyState = &ia;
        gp.pViewportState = &vps;
        gp.pRasterizationState = &rs;
        gp.pMultisampleState = &ms;
        gp.pColorBlendState = &cb;
        gp.pDynamicState = &ds;
        gp.layout = layout;

        VkResult r = vkCreateGraphicsPipelines(p->device, VK_NULL_HANDLE, 1, &gp, nullptr, out);
        if(r != VK_SUCCESS) {
            PV_LOGE("vkCreateGraphicsPipelines: %s (%d)", vkstr(r), (int)r);
            return -1;
        }
        return 0;
    };
    int rr = makePipeline(fs, p->pipeLayout, &p->blit);
    if(rr == 0) rr = makePipeline(fsp, p->pipeLayoutPlanes, &p->blitPlanes);
    if(rr == 0) {
        // Present-cadence HUD: host-visible 256B SSBO holding the last 60 present kinds
        // (1 new real, 2 dup real, 3 synth), drawn as a bottom strip over every frame.
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = 256;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        if(vkCreateBuffer(p->device, &bci, nullptr, &p->hudBuf) == VK_SUCCESS) {
            VkMemoryRequirements mr{};
            vkGetBufferMemoryRequirements(p->device, p->hudBuf, &mr);
            uint32_t type = memType(p->phys, mr.memoryTypeBits,
                                     VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
            VkMemoryAllocateInfo mai{};
            mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            mai.allocationSize = mr.size;
            mai.memoryTypeIndex = type;
            if(type != UINT32_MAX &&
               vkAllocateMemory(p->device, &mai, nullptr, &p->hudMem) == VK_SUCCESS &&
               vkBindBufferMemory(p->device, p->hudBuf, p->hudMem, 0) == VK_SUCCESS &&
               vkMapMemory(p->device, p->hudMem, 0, VK_WHOLE_SIZE, 0, (void**)&p->hudMap) == VK_SUCCESS) {
                VkDescriptorSetLayoutBinding lb{};
                lb.binding = 0;
                lb.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                lb.descriptorCount = 1;
                lb.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
                VkDescriptorSetLayoutCreateInfo lci{};
                lci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
                lci.bindingCount = 1;
                lci.pBindings = &lb;
                if(vkCreateDescriptorSetLayout(p->device, &lci, nullptr, &p->hudSetLayout) == VK_SUCCESS) {
                    VkPipelineLayoutCreateInfo plci{};
                    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
                    plci.setLayoutCount = 1;
                    plci.pSetLayouts = &p->hudSetLayout;
                    if(vkCreatePipelineLayout(p->device, &plci, nullptr, &p->hudPipeLayout) == VK_SUCCESS) {
                        VkDescriptorPoolSize ps{};
                        ps.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                        ps.descriptorCount = 1;
                        VkDescriptorPoolCreateInfo pci{};
                        pci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
                        pci.maxSets = 1;
                        pci.poolSizeCount = 1;
                        pci.pPoolSizes = &ps;
                        if(vkCreateDescriptorPool(p->device, &pci, nullptr, &p->hudPool) == VK_SUCCESS) {
                            VkDescriptorSetAllocateInfo ai{};
                            ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
                            ai.descriptorPool = p->hudPool;
                            ai.descriptorSetCount = 1;
                            ai.pSetLayouts = &p->hudSetLayout;
                            if(vkAllocateDescriptorSets(p->device, &ai, &p->hudSet) == VK_SUCCESS) {
                                VkDescriptorBufferInfo dbi{ p->hudBuf, 0, VK_WHOLE_SIZE };
                                VkWriteDescriptorSet w{};
                                w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                                w.dstSet = p->hudSet;
                                w.dstBinding = 0;
                                w.descriptorCount = 1;
                                w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                                w.pBufferInfo = &dbi;
                                vkUpdateDescriptorSets(p->device, 1, &w, 0, nullptr);
                                VkShaderModule hud = moduleFromSpv(p->device, pv_hud_frag_spv,
                                                                    pv_hud_frag_spv_word_count, "hud.frag");
                                if(hud) {
                                    rr = makePipeline(hud, p->hudPipeLayout, &p->hudPipe);
                                    vkDestroyShaderModule(p->device, hud, nullptr);
                                }
                            }
                        }
                    }
                }
            }
        }
        if(rr != 0 || !p->hudPipe)
            PV_LOGW("HUD unavailable; cadence strip disabled");
        rr = 0;    // HUD failure must not kill the present path
    }
    vkDestroyShaderModule(p->device, vs, nullptr);
    vkDestroyShaderModule(p->device, fs, nullptr);
    vkDestroyShaderModule(p->device, fsp, nullptr);
    return rr;
}

// ---------------------------------------------------------------------------------------------
// Zero-copy AHardwareBuffer -> VkImage
// ---------------------------------------------------------------------------------------------
int importBuffer(Presenter* p, AHardwareBuffer* ahb, ImportedFrame* out)
{
    VkAndroidHardwareBufferFormatPropertiesANDROID fmt{};
    fmt.sType = VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_FORMAT_PROPERTIES_ANDROID;
    VkAndroidHardwareBufferPropertiesANDROID props{};
    props.sType = VK_STRUCTURE_TYPE_ANDROID_HARDWARE_BUFFER_PROPERTIES_ANDROID;
    props.pNext = &fmt;
    VkResult r = vkGetAndroidHardwareBufferPropertiesANDROID(p->device, ahb, &props);
    if(r != VK_SUCCESS) { PV_LOGE("vkGetAndroidHardwareBufferPropertiesANDROID: %s", vkstr(r)); return -1; }

    AHardwareBuffer_Desc desc{};
    AHardwareBuffer_describe(ahb, &desc);
    out->w = desc.width;
    out->h = desc.height;
    static int ahb_logs = 0;
    if(ahb_logs++ < 3)
        PV_LOGI("AHB desc: %ux%u format=0x%x layers=%u usage=0x%llx",
                desc.width, desc.height, desc.format, desc.layers,
                (unsigned long long)desc.usage);

    // Multi-plane formats are exposed as VK_FORMAT_UNDEFINED plus an externalFormat; the shader
    // still sees RGB because the sampler does the YCbCr conversion in hardware.
    const bool externalFmt = (fmt.format == VK_FORMAT_UNDEFINED);

    // Import path for vendor-private AHBs. The external path (VK_FORMAT_UNDEFINED +
    // VkExternalFormatANDROID) lets the driver interpret its own vendor alias (506 here), and on
    // Adreno 650 that samples chroma with a bogus layout, producing a smooth left-right hue ramp
    // over the whole frame. The concrete path imports the very same AHB as
    // VK_FORMAT_G8_B8R8_2PLANE_420_UNORM -- the AHB is NV12 (measured: Y 1280x720 tight,
    // interleaved 640x360 UV) -- so the plane layout is fixed by the spec instead of the driver.
    //   adb shell setprop debug.pv.import -1   auto: concrete first, external fallback
    //   adb shell setprop debug.pv.import  0    external vendor path only
    //   adb shell setprop debug.pv.import  1    concrete 2-plane only (fails loudly if rejected)
    int mode;
    if(!externalFmt)
        mode = 2;                        // concrete, driver-provided format (e.g. RGBA_8888)
    else if(p->importMode >= 0)
        mode = p->importMode;            // resolved on the first buffer of the session
    else {
        int req = propInt("debug.pv.import", -1);
        mode = req == 0 ? 0 : 1;
        if(req >= 0) p->importMode = mode;
    }

    VkFormat useFormat = mode == 1 ? VK_FORMAT_G8_B8R8_2PLANE_420_UNORM : fmt.format;
    bool useExternal = mode == 0;

    // A multi-plane YUV buffer needs a YCbCr conversion whether its format is external (vendor,
    // via VkExternalFormatANDROID) or concrete (YUV_420_888 -> G8_B8R8_2PLANE_420_UNORM).
    // Sampling such a format with a plain sampler is undefined and showed up as a green/magenta
    // hue ramp across the frame. The chroma-sample feature bits are set only for YCbCr formats.
    VkFormatProperties fp{};
    if(!useExternal) vkGetPhysicalDeviceFormatProperties(p->phys, useFormat, &fp);
    const bool ycbcrFmt = !useExternal &&
            (fp.optimalTilingFeatures &
             (VK_FORMAT_FEATURE_COSITED_CHROMA_SAMPLES_BIT |
              VK_FORMAT_FEATURE_MIDPOINT_CHROMA_SAMPLES_BIT)) != 0;
    const bool needsConv = useExternal || ycbcrFmt;

    for(;;) {
        VkExternalFormatANDROID extFmt{};
        extFmt.sType = VK_STRUCTURE_TYPE_EXTERNAL_FORMAT_ANDROID;
        extFmt.externalFormat = fmt.externalFormat;
        VkExternalMemoryImageCreateInfo extMem{};
        extMem.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO;
        extMem.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID;
        extMem.pNext = useExternal ? (void*)&extFmt : nullptr;

        VkImageCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.pNext = &extMem;
        // Plane views (R8/R8G8 on PLANE_0/PLANE_1 aspects) require MUTABLE_FORMAT.
        if(!useExternal) ici.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = useFormat;
        ici.extent = { desc.width, desc.height, 1 };
        ici.mipLevels = 1;
        ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
        ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        r = vkCreateImage(p->device, &ici, nullptr, &out->image);
        if(r == VK_SUCCESS) {
            // Bind the external memory. The allocation size comes from the AHB properties.
            VkMemoryDedicatedAllocateInfoKHR ded{};
            ded.sType = VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO_KHR;
            ded.image = out->image;
            VkImportAndroidHardwareBufferInfoANDROID imp{};
            imp.sType = VK_STRUCTURE_TYPE_IMPORT_ANDROID_HARDWARE_BUFFER_INFO_ANDROID;
            imp.buffer = ahb;
            imp.pNext = &ded;
            VkMemoryAllocateInfo mai{};
            mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
            mai.pNext = &imp;
            mai.allocationSize = props.allocationSize;
            mai.memoryTypeIndex = memType(p->phys, props.memoryTypeBits, 0);
            if(mai.memoryTypeIndex == UINT32_MAX) {
                PV_LOGE("no memory type for AHB import");
                r = VK_ERROR_INITIALIZATION_FAILED;
            } else {
                r = vkAllocateMemory(p->device, &mai, nullptr, &out->memory);
            }
        }
        if(r == VK_SUCCESS)
            r = vkBindImageMemory(p->device, out->image, out->memory, 0);
        if(r == VK_SUCCESS)
            break;

        PV_LOGW("import as %s failed: %s (%d)", useExternal ? "external" : "concrete 2-plane",
                vkstr(r), (int)r);
        if(out->memory) { vkFreeMemory(p->device, out->memory, nullptr); out->memory = VK_NULL_HANDLE; }
        if(out->image) { vkDestroyImage(p->device, out->image, nullptr); out->image = VK_NULL_HANDLE; }
        if(mode == 1 && p->importMode != 1) {
            // Auto mode: the driver refuses the concrete 2-plane import of this vendor AHB. Fall
            // back to the external path and pin it so we do not retry on every frame.
            PV_LOGW("falling back to external-format import for this session");
            mode = 0;
            p->importMode = 0;
            useFormat = VK_FORMAT_UNDEFINED;
            useExternal = true;
            continue;
        }
        PV_LOGE("AHB import failed");
        return -1;
    }
    if(p->importMode < 0 && externalFmt) p->importMode = mode;
    PV_LOGI("import path: %s fmt=%d extFmt=%llu features=0x%x allocSize=%llu",
            useExternal ? "external" : "concrete", (int)useFormat,
            useExternal ? (unsigned long long)fmt.externalFormat : 0ULL,
            useExternal ? (unsigned)fmt.formatFeatures : (unsigned)fp.optimalTilingFeatures,
            (unsigned long long)props.allocationSize);

    // YCbCr conversion, built from the driver's own suggestions so colour is correct.
    VkSamplerYcbcrConversionCreateInfo yci{};
    yci.sType = VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_CREATE_INFO;
    yci.format = useFormat;

    // Overridable so colour can be corrected from a log instead of by rebuilding:
    //   adb shell setprop debug.pv.model 0   (0=RGB_IDENTITY 1=YCBCR_IDENTITY 2=YCBCR_709 3=YCBCR_601)
    //   adb shell setprop debug.pv.range 0   (0=ITU_NARROW 1=ITU_FULL)
    int modelOverride = propInt("debug.pv.model", -1);   // -1 = use the driver suggestion
    int rangeOverride = propInt("debug.pv.range", -1);   // -1 = use the driver suggestion
    yci.ycbcrModel = modelOverride >= 0
            ? (VkSamplerYcbcrModelConversion)modelOverride : fmt.suggestedYcbcrModel;
    yci.ycbcrRange = rangeOverride >= 0
            ? (VkSamplerYcbcrRange)rangeOverride : fmt.suggestedYcbcrRange;
    PV_LOGI("YCbCr: suggested model=%d range=%d components=%d/%d/%d/%d extFmt=%llu "
            "features=0x%x (using model=%d range=%d)",
            (int)fmt.suggestedYcbcrModel, (int)fmt.suggestedYcbcrRange,
            (int)fmt.samplerYcbcrConversionComponents.r,
            (int)fmt.samplerYcbcrConversionComponents.g,
            (int)fmt.samplerYcbcrConversionComponents.b,
            (int)fmt.samplerYcbcrConversionComponents.a,
            (unsigned long long)fmt.externalFormat, (unsigned)fmt.formatFeatures,
            (int)yci.ycbcrModel, (int)yci.ycbcrRange);
    // Component mapping. The driver reported 0/0/0/0 (all IDENTITY) for this private format, and
    // the resulting image has a green/magenta cast, which is the signature of U and V being
    // swapped. Allow an explicit override so it can be corrected without a rebuild:
    //   adb shell setprop debug.pv.cswap 1     (swap R and B -> effectively swaps U and V)
    yci.components = fmt.samplerYcbcrConversionComponents;
    if(propInt("debug.pv.cswap", 0) != 0) {
        yci.components.r = VK_COMPONENT_SWIZZLE_B;
        yci.components.b = VK_COMPONENT_SWIZZLE_R;
        PV_LOGI("component swizzle forced: R<->B");
    }
    yci.xChromaOffset = fmt.suggestedXChromaOffset;
    yci.yChromaOffset = fmt.suggestedYChromaOffset;
    yci.chromaFilter = VK_FILTER_LINEAR;
    yci.forceExplicitReconstruction = VK_FALSE;
    if(useExternal) {
        VkExternalFormatANDROID ef{};
        ef.sType = VK_STRUCTURE_TYPE_EXTERNAL_FORMAT_ANDROID;
        ef.externalFormat = fmt.externalFormat;
        yci.pNext = &ef;
    }
    if(!p->ycbcrConv && needsConv) {
        // Only needed when the buffer is a multi-plane YUV format. An RGBA_8888 ImageReader gives
        // a concrete VkFormat, which must be sampled with a plain sampler.
        if(needsConv) {
            r = vkCreateSamplerYcbcrConversion(p->device, &yci, nullptr, &p->ycbcrConv);
            if(r != VK_SUCCESS) { PV_LOGE("vkCreateSamplerYcbcrConversion: %s", vkstr(r)); return -1; }
            p->ycbcrExternalFormat = fmt.externalFormat;
            PV_LOGI("YCbCr conversion created (external=%d concrete=%d fmt=%d)",
                    (int)useExternal, (int)ycbcrFmt, (int)useFormat);
        }

        VkSamplerYcbcrConversionInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_INFO;
        sci.conversion = p->ycbcrConv;
        VkSamplerCreateInfo sampler{};
        sampler.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sampler.pNext = p->ycbcrConv ? (void*)&sci : nullptr;
        sampler.magFilter = VK_FILTER_LINEAR;
        sampler.minFilter = VK_FILTER_LINEAR;
        sampler.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sampler.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sampler.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sampler.maxLod = 0.0f;
        r = vkCreateSampler(p->device, &sampler, nullptr, &p->ycbcrSampler);
        if(r != VK_SUCCESS) { PV_LOGE("vkCreateSampler(ycbcr): %s", vkstr(r)); return -1; }
    }

    VkSamplerYcbcrConversionInfo viewCi{};
    viewCi.sType = VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_INFO;
    viewCi.conversion = p->ycbcrConv;
    VkImageViewCreateInfo vci{};
    vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vci.pNext = p->ycbcrConv ? (void*)&viewCi : nullptr;
    vci.image = out->image;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = useFormat;
    vci.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    r = vkCreateImageView(p->device, &vci, nullptr, &out->view);
    if(r != VK_SUCCESS) { PV_LOGE("vkCreateImageView(import): %s", vkstr(r)); return -1; }

    // Descriptor set for this buffer, so per-frame binding is a memcpy-free set bind.
    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = p->descPool;
    dsai.descriptorSetCount = 1;
    dsai.pSetLayouts = &p->setLayout;
    r = vkAllocateDescriptorSets(p->device, &dsai, &out->desc);
    if(r != VK_SUCCESS) { PV_LOGE("vkAllocateDescriptorSets(frame): %s", vkstr(r)); return -1; }

    VkDescriptorImageInfo dii{};
    dii.sampler = p->ycbcrSampler;
    dii.imageView = out->view;
    dii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkWriteDescriptorSet w{};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet = out->desc;
    w.dstBinding = 0;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    w.pImageInfo = &dii;
    vkUpdateDescriptorSets(p->device, 1, &w, 0, nullptr);

    // Manual YUV path for concrete NV12 imports (driver-provided or 2-plane fallback): per-plane
    // views with plain samplers, the YCbCr math done in pv_blit_planes.frag. Deterministic: no
    // driver conversion involved.
    if(useFormat == VK_FORMAT_G8_B8R8_2PLANE_420_UNORM) {
        VkImageViewCreateInfo pvci{};
        pvci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        pvci.image = out->image;
        pvci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        pvci.format = VK_FORMAT_R8_UNORM;
        pvci.subresourceRange = { VK_IMAGE_ASPECT_PLANE_0_BIT, 0, 1, 0, 1 };
        r = vkCreateImageView(p->device, &pvci, nullptr, &out->viewY);
        if(r != VK_SUCCESS) { PV_LOGE("vkCreateImageView(plane0): %s", vkstr(r)); return -1; }
        pvci.format = VK_FORMAT_R8G8_UNORM;
        pvci.subresourceRange = { VK_IMAGE_ASPECT_PLANE_1_BIT, 0, 1, 0, 1 };
        r = vkCreateImageView(p->device, &pvci, nullptr, &out->viewUV);
        if(r != VK_SUCCESS) { PV_LOGE("vkCreateImageView(plane1): %s", vkstr(r)); return -1; }

        VkDescriptorSetAllocateInfo pdsai{};
        pdsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        pdsai.descriptorPool = p->descPoolPlanes;
        pdsai.descriptorSetCount = 1;
        pdsai.pSetLayouts = &p->setLayoutPlanes;
        r = vkAllocateDescriptorSets(p->device, &pdsai, &out->descP);
        if(r != VK_SUCCESS) { PV_LOGE("vkAllocateDescriptorSets(planes): %s", vkstr(r)); return -1; }

        VkDescriptorImageInfo pdii[2]{};
        pdii[0].sampler = p->plainSampler;
        pdii[0].imageView = out->viewY;
        pdii[0].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        pdii[1].sampler = p->plainSampler;
        pdii[1].imageView = out->viewUV;
        pdii[1].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        VkWriteDescriptorSet pw[2]{};
        for(int i = 0; i < 2; i++) {
            pw[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            pw[i].dstSet = out->descP;
            pw[i].dstBinding = (uint32_t)i;
            pw[i].descriptorCount = 1;
            pw[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            pw[i].pImageInfo = &pdii[i];
        }
        // Bindings 2/3 (previous frame's planes) are refreshed at render time when prev changes.
        vkUpdateDescriptorSets(p->device, 2, pw, 0, nullptr);
        out->planes = true;
    }

    out->layout = VK_IMAGE_LAYOUT_UNDEFINED;
    p->nImport++;
    PV_LOGI("imported AHB %ux%u fmt=%d ext=%llu", desc.width, desc.height, (int)useFormat,
            useExternal ? (unsigned long long)fmt.externalFormat : 0ULL);
    return 0;
}

ImportedFrame* getOrImport(Presenter* p, AHardwareBuffer* ahb)
{
    uint64_t key = (uint64_t)(uintptr_t)ahb;
    auto it = p->cache.find(key);
    if(it != p->cache.end()) return &it->second;
    if(p->cache.size() >= 16) {
        PV_LOGW("import cache full (%zu), not growing", p->cache.size());
        return nullptr;
    }
    ImportedFrame f{};
    if(importBuffer(p, ahb, &f) != 0) return nullptr;
    auto res = p->cache.emplace(key, f);
    return &res.first->second;
}

// ---------------------------------------------------------------------------------------------
// Decoder buffer-source: linear frame copies into Vulkan-owned NV12 images. This device's
// decoder only emits UBWC-compressed NV12 through the Surface path (format 0x7fa30c06), which
// no linear GPU read can decode; ByteBuffer output is the codec's linear layout by contract.
// One memcpy-sized copy per frame buys fully deterministic colour via the planes shader.
// ---------------------------------------------------------------------------------------------
int ensureYuvRing(Presenter* p, int w, int h)
{
    if(p->ringReady) return 0;
    // LINEAR tiling so the CPU can write the mapped memory directly with the layout the
    // subresource query reports: no staging buffer and no vkCopy in between.
    VkFormatProperties fp{};
    vkGetPhysicalDeviceFormatProperties(p->phys, VK_FORMAT_G8_B8R8_2PLANE_420_UNORM, &fp);
    if(!(fp.linearTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT)) {
        PV_LOGE("G8_B8R8_2PLANE_420_UNORM not sampleable in LINEAR tiling (features=0x%x)",
                (unsigned)fp.linearTilingFeatures);
        return -1;
    }
    for(int s = 0; s < 3; s++) {
        ImportedFrame* f = &p->yuvRing[s];
        VkImageCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;    // plane views require it
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = VK_FORMAT_G8_B8R8_2PLANE_420_UNORM;
        ici.extent = { (uint32_t)w, (uint32_t)h, 1 };
        ici.mipLevels = 1;
        ici.arrayLayers = 1;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_LINEAR;
        ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
        ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkResult r = vkCreateImage(p->device, &ici, nullptr, &f->image);
        if(r != VK_SUCCESS) { PV_LOGE("vkCreateImage(yuv ring): %s", vkstr(r)); return -1; }

        VkMemoryRequirements mr{};
        vkGetImageMemoryRequirements(p->device, f->image, &mr);
        uint32_t type = memType(p->phys, mr.memoryTypeBits,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if(type == UINT32_MAX) { PV_LOGE("no host-visible memory for yuv ring"); return -1; }
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = type;
        r = vkAllocateMemory(p->device, &mai, nullptr, &f->memory);
        if(r != VK_SUCCESS) { PV_LOGE("vkAllocateMemory(yuv ring): %s", vkstr(r)); return -1; }
        r = vkBindImageMemory(p->device, f->image, f->memory, 0);
        if(r != VK_SUCCESS) { PV_LOGE("vkBindImageMemory(yuv ring): %s", vkstr(r)); return -1; }
        r = vkMapMemory(p->device, f->memory, 0, VK_WHOLE_SIZE, 0, (void**)&p->yuvMap[s]);
        if(r != VK_SUCCESS) { PV_LOGE("vkMapMemory(yuv ring): %s", vkstr(r)); return -1; }

        for(int plane = 0; plane < 2; plane++) {
            VkImageSubresource sub{ (plane == 0) ? VK_IMAGE_ASPECT_PLANE_0_BIT
                                                 : VK_IMAGE_ASPECT_PLANE_1_BIT, 0, 0 };
            VkSubresourceLayout layout{};
            vkGetImageSubresourceLayout(p->device, f->image, &sub, &layout);
            p->yuvPlaneOff[s][plane] = layout.offset;
            p->yuvPitch[s][plane] = layout.rowPitch;
        }

        // Per-plane views + 4-binding set: exactly like an imported NV12 buffer, so the render
        // loop treats ring frames and imported frames identically.
        VkImageViewCreateInfo pvci{};
        pvci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        pvci.image = f->image;
        pvci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        pvci.format = VK_FORMAT_R8_UNORM;
        pvci.subresourceRange = { VK_IMAGE_ASPECT_PLANE_0_BIT, 0, 1, 0, 1 };
        r = vkCreateImageView(p->device, &pvci, nullptr, &f->viewY);
        if(r != VK_SUCCESS) { PV_LOGE("vkCreateImageView(ring Y): %s", vkstr(r)); return -1; }
        pvci.format = VK_FORMAT_R8G8_UNORM;
        pvci.subresourceRange = { VK_IMAGE_ASPECT_PLANE_1_BIT, 0, 1, 0, 1 };
        r = vkCreateImageView(p->device, &pvci, nullptr, &f->viewUV);
        if(r != VK_SUCCESS) { PV_LOGE("vkCreateImageView(ring UV): %s", vkstr(r)); return -1; }

        VkDescriptorSetAllocateInfo pdsai{};
        pdsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        pdsai.descriptorPool = p->descPoolPlanes;
        pdsai.descriptorSetCount = 1;
        pdsai.pSetLayouts = &p->setLayoutPlanes;
        r = vkAllocateDescriptorSets(p->device, &pdsai, &f->descP);
        if(r != VK_SUCCESS) { PV_LOGE("vkAllocateDescriptorSets(ring): %s", vkstr(r)); return -1; }

        VkDescriptorImageInfo pdii[2]{};
        pdii[0].sampler = p->plainSampler;  pdii[0].imageView = f->viewY;
        pdii[0].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        pdii[1].sampler = p->plainSampler;  pdii[1].imageView = f->viewUV;
        pdii[1].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        VkWriteDescriptorSet pw[2]{};
        for(int i = 0; i < 2; i++) {
            pw[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            pw[i].dstSet = f->descP;
            pw[i].dstBinding = (uint32_t)i;
            pw[i].descriptorCount = 1;
            pw[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            pw[i].pImageInfo = &pdii[i];
        }
        vkUpdateDescriptorSets(p->device, 2, pw, 0, nullptr);
        f->planes = true;
    }
    p->ringReady = true;
    PV_LOGI("yuv ring ready: 3 linear NV12 images (pitch0=%llu pitch1=%llu)",
            (unsigned long long)p->yuvPitch[0][0], (unsigned long long)p->yuvPitch[0][1]);
    return 0;
}

// Copy one decoded linear frame into a ring slot, honouring both strides. NV12 is a per-row
// memcpy; planar layouts (I420/YV12) are interleaved into semi-planar on the fly.
void copyYuvToRing(Presenter* p, int slot, const uint8_t* data, int w, int h,
                   int stride, int slice, int colorFormat)
{
    uint8_t* base = p->yuvMap[slot];
    const VkDeviceSize yOff = p->yuvPlaneOff[slot][0], yPitch = p->yuvPitch[slot][0];
    const VkDeviceSize uvOff = p->yuvPlaneOff[slot][1], uvPitch = p->yuvPitch[slot][1];
    const uint8_t* srcY = data;
    for(int row = 0; row < h; row++)
        memcpy(base + yOff + row * yPitch, srcY + (size_t)row * stride, (size_t)w);

    const int ch = h / 2, cw = w / 2;
    if(colorFormat == 19 || colorFormat == 0x7F782178 || colorFormat == 0x32315659) {
        // Planar source: interleave into NV12. Chroma rows are stride/2 wide.
        const uint8_t* srcU = data + (size_t)stride * slice;
        const uint8_t* srcV = srcU + (size_t)(stride / 2) * (slice / 2);
        if(colorFormat != 19) { const uint8_t* t = srcU; srcU = srcV; srcV = t; }  // YV12: V first
        for(int row = 0; row < ch; row++) {
            uint8_t* dst = base + uvOff + row * uvPitch;
            const uint8_t* u = srcU + (size_t)row * (stride / 2);
            const uint8_t* v = srcV + (size_t)row * (stride / 2);
            for(int c = 0; c < cw; c++) { dst[2 * c] = u[c]; dst[2 * c + 1] = v[c]; }
        }
        return;
    }
    // Semi-planar (QCOM NV12 and friends): chroma plane at stride*slice, same row stride.
    const uint8_t* srcUV = data + (size_t)stride * slice;
    for(int row = 0; row < ch; row++)
        memcpy(base + uvOff + row * uvPitch, srcUV + (size_t)row * stride, (size_t)w);
}

void publishYuvFrame(Presenter* p, const uint8_t* data, size_t size,
                     int w, int h, int stride, int slice, int colorFormat, int64_t pts_us)
{
    if(!p->ready || w <= 0 || h <= 0) return;
    if(stride < w) stride = w;      // defensive: some codecs omit these keys
    if(slice < h) slice = h;
    if(!p->ringReady && ensureYuvRing(p, w, h) != 0) return;
    p->nDecode++;
    static int cf_logged = 0;
    if(cf_logged++ < 3)
        PV_LOGI("yuv frame %dx%d stride=%d slice=%d cf=0x%x size=%zu",
                w, h, stride, slice, (unsigned)colorFormat, size);
    // Pick the slot the display is not showing: not newest, not previous.
    int cur, prev;
    {
        std::lock_guard<std::mutex> lk(p->pubMutex);
        cur = p->yuvNewest;
        prev = p->yuvPrev;
    }
    int slot = -1;
    for(int i = 0; i < 3; i++)
        if(i != cur && i != prev) { slot = i; break; }
    if(slot < 0) slot = (cur + 1) % 3;
    copyYuvToRing(p, slot, data, w, h, stride, slice, colorFormat);
    {
        std::lock_guard<std::mutex> lk(p->pubMutex);
        p->yuvPts[slot] = (uint64_t)pts_us;
        p->yuvInNs[slot] = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        p->yuvPrev = cur >= 0 ? cur : slot;
        p->yuvNewest = slot;
        p->vidW = (uint32_t)w;
        p->vidH = (uint32_t)h;
        p->dirty.store(true);
    }
}

// ---------------------------------------------------------------------------------------------
// Stage-2 classical frame generation, presenter-integrated.
//
// Pipeline per decoded pair (prev, curr), seven subgroup-free Vulkan 1.1 compute dispatches:
//   luma x2 -> downsample pyramid -> gm_reduce (CPU solves the 6x6) -> gm_prewarp -> flow
//   (coarse->fine, 1/4-res finest) -> expand (+GM add-back, fwd/bwd) -> wfg_synth (alpha).
// The real frame is presented the instant it is decoded; synthetic frames are shown on the
// swapchain slots in between. Everything runs on the presenter's device/queue.
//
// debug.pv.fg      0 off, 1 extrapolate (alpha 1.5), 2 early-midpoint (alpha 0.35)
// debug.pv.fgalpha permille override of alpha (0 = mode default)
// debug.pv.fgfs    permille flowScale for the synth (default 100 = 1.0)
// debug.pv.gm      0 disables the global-motion stage (identity affine; prewarp no-ops)
// ---------------------------------------------------------------------------------------------

static float halfToFloat(uint16_t h)
{    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1fu, m = h & 0x3ffu;
    uint32_t bits;
    if(!e) bits = s;                                  // zero / denormal: report as 0
    else if(e == 31) bits = s | 0x7f800000u | (m << 13);
    else bits = s | ((e - 15u + 127u) << 23) | (m << 13);
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static uint64_t pvNowNs()
{
    return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

int fgCreateImage(Presenter* p, Presenter::FgImage* img, uint32_t w, uint32_t h,
                  VkFormat fmt, VkImageUsageFlags usage)
{
    img->w = w; img->h = h;
    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = fmt;
    ici.extent = { w, h, 1 };
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = usage;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkResult r = vkCreateImage(p->device, &ici, nullptr, &img->image);
    if(r != VK_SUCCESS) { PV_LOGE("fg vkCreateImage: %s", vkstr(r)); return -1; }

    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(p->device, img->image, &req);
    uint32_t type = memType(p->phys, req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if(type == UINT32_MAX) type = memType(p->phys, req.memoryTypeBits, 0);
    if(type == UINT32_MAX) { PV_LOGE("fg no memory type"); return -1; }
    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = type;
    r = vkAllocateMemory(p->device, &mai, nullptr, &img->memory);
    if(r != VK_SUCCESS) { PV_LOGE("fg vkAllocateMemory: %s", vkstr(r)); return -1; }
    vkBindImageMemory(p->device, img->image, img->memory, 0);

    VkImageViewCreateInfo vci{};
    vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vci.image = img->image;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = fmt;
    vci.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    r = vkCreateImageView(p->device, &vci, nullptr, &img->view);
    if(r != VK_SUCCESS) { PV_LOGE("fg vkCreateImageView: %s", vkstr(r)); return -1; }
    return 0;
}

void fgDestroyImage(Presenter* p, Presenter::FgImage* img)
{
    if(img->view) vkDestroyImageView(p->device, img->view, nullptr);
    if(img->image) vkDestroyImage(p->device, img->image, nullptr);
    if(img->memory) vkFreeMemory(p->device, img->memory, nullptr);
    *img = Presenter::FgImage{};
}

// Combined-image descriptor write. storage=true writes an image (no sampler).
void fgWriteImg(Presenter* p, VkDescriptorSet set, uint32_t binding, VkImageView view, bool storage)
{
    VkWriteDescriptorSet w{};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet = set;
    w.dstBinding = binding;
    w.descriptorCount = 1;
    if(storage) {
        VkDescriptorImageInfo ii{ VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_GENERAL };
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        w.pImageInfo = &ii;
    } else {
        VkDescriptorImageInfo ii{ p->plainSampler, view, VK_IMAGE_LAYOUT_GENERAL };
        w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w.pImageInfo = &ii;
    }
    vkUpdateDescriptorSets(p->device, 1, &w, 0, nullptr);
}

void fgWriteUbo(Presenter* p, VkDescriptorSet set, uint32_t binding, VkDeviceSize off, VkDeviceSize size)
{
    VkDescriptorBufferInfo bi{ p->fgUbo, off, size };
    VkWriteDescriptorSet w{};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet = set;
    w.dstBinding = binding;
    w.descriptorCount = 1;
    w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    w.pBufferInfo = &bi;
    vkUpdateDescriptorSets(p->device, 1, &w, 0, nullptr);
}

// Compute-only memory barrier: shader write -> next dispatch's read/write.
void fgMemBarrier(VkCommandBuffer cb)
{
    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    vkCmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 1, &mb, 0, nullptr, 0, nullptr);
}

void fgThreadFunc(Presenter* p);

int fgInit(Presenter* p, uint32_t w, uint32_t h)
{
    PV_LOGI("fg init %ux%u", w, h);
    VkFormat lumaFmt = VK_FORMAT_R32_SFLOAT;
    VkFormat flowFmt = VK_FORMAT_R16G16B16A16_SFLOAT;
    // Deterministic UNORM for every FG intermediate: sRGB views would spec-decode on sample and
    // skew the luma/synthesis math, and sRGB attachment stores are driver-dependent. The
    // swapchain may be _SRGB (this surface offers no UNORM variant; Adreno presents it
    // passthrough), so the FG render pass gets its own compatible pipeline.
    VkFormat colorFmt = VK_FORMAT_R8G8B8A8_UNORM;
    VkFormatProperties fp{};
    vkGetPhysicalDeviceFormatProperties(p->phys, lumaFmt, &fp);
    if(!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT)) lumaFmt = VK_FORMAT_R16_SFLOAT;
    vkGetPhysicalDeviceFormatProperties(p->phys, flowFmt, &fp);
    if(!(fp.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT)) {
        PV_LOGE("fg: no rgba16f storage (features=0x%x)", (unsigned)fp.optimalTilingFeatures);
        return -1;
    }

    // -- render pass + framebuffers for the offscreen RGBA copies of the real frames --
    VkAttachmentDescription ca{};
    ca.format = colorFmt;
    ca.samples = VK_SAMPLE_COUNT_1_BIT;
    ca.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    ca.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    ca.finalLayout = VK_IMAGE_LAYOUT_GENERAL;
    VkAttachmentReference ref{ 0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL };
    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = 1;
    sub.pColorAttachments = &ref;
    VkRenderPassCreateInfo rpci{};
    rpci.sType = VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO;
    rpci.attachmentCount = 1;
    rpci.pAttachments = &ca;
    rpci.subpassCount = 1;
    rpci.pSubpasses = &sub;
    PV_TRY(vkCreateRenderPass(p->device, &rpci, nullptr, &p->fgRenderPass));

    for(int i = 0; i < 3; i++) {
        if(fgCreateImage(p, &p->fgColor[i], w, h, colorFmt,
                         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT) != 0) return -1;
        VkFramebufferCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO;
        fci.renderPass = p->fgRenderPass;
        fci.attachmentCount = 1;
        fci.pAttachments = &p->fgColor[i].view;
        fci.width = w;
        fci.height = h;
        fci.layers = 1;
        PV_TRY(vkCreateFramebuffer(p->device, &fci, nullptr, &p->fgFB[i]));
    }
    if(fgCreateImage(p, &p->fgOut, w, h, colorFmt,
                     VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT) != 0) return -1;

    // -- luma pyramids (levels 0..3) --
    uint32_t lw = w, lh = h;
    for(int i = 0; i < 4; i++) {
        if(fgCreateImage(p, &p->fgLumaP[i], lw, lh, lumaFmt,
                         VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT) != 0) return -1;
        if(fgCreateImage(p, &p->fgLumaC[i], lw, lh, lumaFmt,
                         VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT) != 0) return -1;
        if(i >= 2) {
            // Stabilised curr luma exists only for the two levels the flow search runs on.
            if(fgCreateImage(p, &p->fgCStab[i - 2], lw, lh, lumaFmt,
                             VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT) != 0) return -1;
        }
        lw = (lw + 1) / 2; lh = (lh + 1) / 2;
    }
    // lw/lh are now level-3 dims (160x90 for 720p).
    if(fgCreateImage(p, &p->fgFlowZero, lw, lh, flowFmt,
                     VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT) != 0) return -1;
    if(fgCreateImage(p, &p->fgFlowLv[0], lw, lh, flowFmt,
                     VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT) != 0) return -1;
    uint32_t fw = lw * 2, fh = lh * 2;   // level-2 dims
    if(fgCreateImage(p, &p->fgFlowLv[1], fw, fh, flowFmt,
                     VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT) != 0) return -1;
    if(fgCreateImage(p, &p->fgFwd, w, h, flowFmt,
                     VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT) != 0) return -1;
    if(fgCreateImage(p, &p->fgBwd, w, h, flowFmt,
                     VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT) != 0) return -1;
    // select map: half res, one winning vector + match cost per 2x2 quad of pixels.
    if(fgCreateImage(p, &p->fgSel, p->fgLumaP[1].w, p->fgLumaP[1].h, flowFmt,
                     VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT) != 0) return -1;

    // -- descriptor layout: identical to the standalone engine (see framegen-vulkan.cpp) --
    VkDescriptorSetLayoutBinding binds[9]{};
    binds[0].binding = 0; binds[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    binds[1].binding = 1; binds[1].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    binds[2].binding = 16; binds[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    for(int i = 0; i < 4; i++) {
        binds[3 + i].binding = 32u + (uint32_t)i;
        binds[3 + i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    }
    for(int i = 0; i < 2; i++) {
        binds[7 + i].binding = 48u + (uint32_t)i;
        binds[7 + i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    }
    for(int i = 0; i < 9; i++) { binds[i].descriptorCount = 1; binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT; }
    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 9;
    dslci.pBindings = binds;
    PV_TRY(vkCreateDescriptorSetLayout(p->device, &dslci, nullptr, &p->fgSetLayout));

    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &p->fgSetLayout;
    PV_TRY(vkCreatePipelineLayout(p->device, &plci, nullptr, &p->fgPipeLayout));

    VkDescriptorPoolSize sizes[4]{};
    sizes[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;        sizes[0].descriptorCount = 2 * 16;
    sizes[1].type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER; sizes[1].descriptorCount = 4 * 16;
    sizes[2].type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;          sizes[2].descriptorCount = 2 * 16;
    sizes[3].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;        sizes[3].descriptorCount = 16;
    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = 16;
    dpci.poolSizeCount = 4;
    dpci.pPoolSizes = sizes;
    PV_TRY(vkCreateDescriptorPool(p->device, &dpci, nullptr, &p->fgDescPool));

    VkDescriptorSetLayout layouts[16];
    for(int i = 0; i < 16; i++) layouts[i] = p->fgSetLayout;
    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = p->fgDescPool;
    dsai.descriptorSetCount = 16;
    dsai.pSetLayouts = layouts;
    PV_TRY(vkAllocateDescriptorSets(p->device, &dsai, p->fgSets));

    // -- pipelines from the embedded SPIR-V --
    const struct { const uint32_t* code; uint32_t words; const char* what; } blobs[8] = {
        { of3_luma_spv,        of3_luma_spv_word_count,        "of3_luma" },
        { of3_downsample_spv,  of3_downsample_spv_word_count,  "of3_downsample" },
        { of3_gm_reduce_spv,   of3_gm_reduce_spv_word_count,   "of3_gm_reduce" },
        { of3_gm_prewarp_spv,  of3_gm_prewarp_spv_word_count,  "of3_gm_prewarp" },
        { of3_flow_spv,        of3_flow_spv_word_count,        "of3_flow" },
        { of3_expand_spv,      of3_expand_spv_word_count,      "of3_expand" },
        { wfg_synth_spv,       wfg_synth_spv_word_count,       "wfg_synth" },
        { fg_sel_spv,          fg_sel_spv_word_count,          "fg_sel" },
    };
    for(int i = 0; i < 8; i++) {
        VkShaderModule m = moduleFromSpv(p->device, blobs[i].code, blobs[i].words, blobs[i].what);
        if(!m) return -1;
        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = m;
        cpci.stage.pName = "main";
        cpci.layout = p->fgPipeLayout;
        VkResult r = vkCreateComputePipelines(p->device, VK_NULL_HANDLE, 1, &cpci, nullptr, &p->fgPipes[i]);
        vkDestroyShaderModule(p->device, m, nullptr);
        if(r != VK_SUCCESS) { PV_LOGE("fg pipeline %s: %s", blobs[i].what, vkstr(r)); return -1; }
    }

    // -- planes-blit variant bound to the UNORM fgRenderPass (same shader and layout) --
    {
        VkShaderModule vs = moduleFromSpv(p->device, pv_blit_vert_spv, pv_blit_vert_spv_word_count, "blit.vert");
        VkShaderModule fsp = moduleFromSpv(p->device, pv_blit_planes_frag_spv,
                                          pv_blit_planes_frag_spv_word_count, "blit_planes.frag");
        if(!vs || !fsp) return -1;
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vs;
        stages[0].pName = "main";
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = fsp;
        stages[1].pName = "main";
        VkPipelineVertexInputStateCreateInfo vi{};
        vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        VkPipelineInputAssemblyStateCreateInfo ia{};
        ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkPipelineViewportStateCreateInfo vps{};
        vps.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        vps.viewportCount = 1;
        vps.scissorCount = 1;
        VkPipelineRasterizationStateCreateInfo rs{};
        rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms{};
        ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineColorBlendAttachmentState cba{};
        cba.colorWriteMask = 0xf;
        VkPipelineColorBlendStateCreateInfo cb{};
        cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cb.attachmentCount = 1;
        cb.pAttachments = &cba;
        VkDynamicState dyn[2] = { VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR };
        VkPipelineDynamicStateCreateInfo ds{};
        ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        ds.dynamicStateCount = 2;
        ds.pDynamicStates = dyn;
        VkGraphicsPipelineCreateInfo gp{};
        gp.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gp.renderPass = p->fgRenderPass;
        gp.stageCount = 2;
        gp.pStages = stages;
        gp.pVertexInputState = &vi;
        gp.pInputAssemblyState = &ia;
        gp.pViewportState = &vps;
        gp.pRasterizationState = &rs;
        gp.pMultisampleState = &ms;
        gp.pColorBlendState = &cb;
        gp.pDynamicState = &ds;
        gp.layout = p->pipeLayoutPlanes;
        VkResult r = vkCreateGraphicsPipelines(p->device, VK_NULL_HANDLE, 1, &gp, nullptr, &p->fgBlitPlanes);
        vkDestroyShaderModule(p->device, vs, nullptr);
        vkDestroyShaderModule(p->device, fsp, nullptr);
        if(r != VK_SUCCESS) { PV_LOGE("fg planes pipeline: %s", vkstr(r)); return -1; }
    }

    // -- host-visible UBO (256B) and partials SSBO (512 * 32 floats) --
    {
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = 256;
        bci.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
        PV_TRY(vkCreateBuffer(p->device, &bci, nullptr, &p->fgUbo));
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(p->device, p->fgUbo, &req);
        uint32_t type = memType(p->phys, req.memoryTypeBits,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if(type == UINT32_MAX) { PV_LOGE("fg: no host-visible UBO memory"); return -1; }
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = type;
        PV_TRY(vkAllocateMemory(p->device, &mai, nullptr, &p->fgUboMem));
        vkBindBufferMemory(p->device, p->fgUbo, p->fgUboMem, 0);
        PV_TRY(vkMapMemory(p->device, p->fgUboMem, 0, VK_WHOLE_SIZE, 0, (void**)&p->fgUboMap));
        memset(p->fgUboMap, 0, 256);
        // The flow shader converts its winning displacement with exp2(level) and converts its
        // predictor with exp2(-level). The L3 solve pass must therefore see level=3 and the L2
        // pass level=2. These slots were NEVER written: both passes read the memset zeros as
        // level=0, so every stored flow vector came out 8x (L3) / 4x (L2) too small - measured
        // ~1 px mean flow during heavy pans, where the true motion is ~8-15 px. GM carried the
        // global pan, but all local/parallax motion warped almost not at all: the generator read
        // as 30 fps on everything with scene-relative motion.
        {
            const float fsUnused = 0.0f;   // of3_flow's flowScale is layout parity only
            uint32_t lvl;
            lvl = 3;
            memcpy(p->fgUboMap + 0, &fsUnused, 4);
            memcpy(p->fgUboMap + 4, &lvl, 4);         // set 11 (L3 solve), UBO range [0,16)
            lvl = 2;
            memcpy(p->fgUboMap + 16, &fsUnused, 4);
            memcpy(p->fgUboMap + 20, &lvl, 4);        // set 12 (L2 solve), UBO range [16,32)
        }
    }
    {
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = 512ull * 32 * sizeof(float);
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        PV_TRY(vkCreateBuffer(p->device, &bci, nullptr, &p->fgPartials));
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(p->device, p->fgPartials, &req);
        uint32_t type = memType(p->phys, req.memoryTypeBits,
                                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        if(type == UINT32_MAX) { PV_LOGE("fg: no host-visible SSBO memory"); return -1; }
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = type;
        PV_TRY(vkAllocateMemory(p->device, &mai, nullptr, &p->fgPartMem));
        vkBindBufferMemory(p->device, p->fgPartials, p->fgPartMem, 0);
        PV_TRY(vkMapMemory(p->device, p->fgPartMem, 0, VK_WHOLE_SIZE, 0, (void**)&p->fgPartMap));
    }

    // -- per-stage descriptor sets --
    // UBO region offsets: 0 SimpleU(level3), 16 SimpleU(level2), 32 SimpleU(expand), 48 SynthU,
    // 96 GmBlock. All sets get binding 0; only reduce/prewarp/expand also use binding 1.
    // fgColor roles are rebound per pair by the worker (fgRunPair); the initial bindings only
    // need to be valid, not current.
    fgWriteUbo(p, p->fgSets[0], 0, 32, 16);
    fgWriteUbo(p, p->fgSets[1], 0, 32, 16);
    fgWriteImg(p, p->fgSets[0], 32, p->fgColor[2].view, false);
    fgWriteImg(p, p->fgSets[0], 48, p->fgLumaP[0].view, true);
    fgWriteImg(p, p->fgSets[1], 32, p->fgColor[0].view, false);
    fgWriteImg(p, p->fgSets[1], 48, p->fgLumaC[0].view, true);
    for(int lvl = 0; lvl < 3; lvl++) {
        fgWriteUbo(p, p->fgSets[2 + lvl], 0, 32, 16);
        fgWriteImg(p, p->fgSets[2 + lvl], 32, p->fgLumaP[lvl].view, false);
        fgWriteImg(p, p->fgSets[2 + lvl], 48, p->fgLumaP[lvl + 1].view, true);
        fgWriteUbo(p, p->fgSets[5 + lvl], 0, 32, 16);
        fgWriteImg(p, p->fgSets[5 + lvl], 32, p->fgLumaC[lvl].view, false);
        fgWriteImg(p, p->fgSets[5 + lvl], 48, p->fgLumaC[lvl + 1].view, true);
    }
    fgWriteUbo(p, p->fgSets[8], 0, 0, 16);
    fgWriteUbo(p, p->fgSets[8], 1, 96, 64);
    {
        VkDescriptorBufferInfo bi{ p->fgPartials, 0, VK_WHOLE_SIZE };
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = p->fgSets[8];
        w.dstBinding = 16;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w.pBufferInfo = &bi;
        vkUpdateDescriptorSets(p->device, 1, &w, 0, nullptr);
    }
    fgWriteImg(p, p->fgSets[8], 32, p->fgLumaP[3].view, false);
    fgWriteImg(p, p->fgSets[8], 33, p->fgLumaC[3].view, false);
    for(int i = 0; i < 2; i++) {   // prewarp L3, L2: fgCStab[1]=L3, fgCStab[0]=L2
        fgWriteUbo(p, p->fgSets[9 + i], 1, 96, 64);
        fgWriteImg(p, p->fgSets[9 + i], 32, p->fgLumaC[3 - i].view, false);
        fgWriteImg(p, p->fgSets[9 + i], 48, p->fgCStab[1 - i].view, true);
    }
    // flow L3 (predictor = zero field), flow L2 (predictor = solved L3 flow).
    fgWriteUbo(p, p->fgSets[11], 0, 0, 16);
    fgWriteImg(p, p->fgSets[11], 32, p->fgLumaP[3].view, false);
    fgWriteImg(p, p->fgSets[11], 33, p->fgCStab[1].view, false);
    fgWriteImg(p, p->fgSets[11], 34, p->fgFlowZero.view, false);
    fgWriteImg(p, p->fgSets[11], 48, p->fgFlowLv[0].view, true);
    fgWriteUbo(p, p->fgSets[12], 0, 16, 16);
    fgWriteImg(p, p->fgSets[12], 32, p->fgLumaP[2].view, false);
    fgWriteImg(p, p->fgSets[12], 33, p->fgCStab[0].view, false);
    fgWriteImg(p, p->fgSets[12], 34, p->fgFlowLv[0].view, false);
    fgWriteImg(p, p->fgSets[12], 48, p->fgFlowLv[1].view, true);
    fgWriteUbo(p, p->fgSets[13], 0, 32, 16);
    fgWriteUbo(p, p->fgSets[13], 1, 96, 64);
    fgWriteImg(p, p->fgSets[13], 32, p->fgFlowLv[1].view, false);
    fgWriteImg(p, p->fgSets[13], 48, p->fgFwd.view, true);
    fgWriteImg(p, p->fgSets[13], 49, p->fgBwd.view, true);
    fgWriteUbo(p, p->fgSets[14], 0, 48, 48);
    fgWriteImg(p, p->fgSets[14], 32, p->fgColor[2].view, false);
    fgWriteImg(p, p->fgSets[14], 33, p->fgColor[0].view, false);
    // wfg_synth (rewritten compose): binding 34 = the select map; 35 unused but kept bound.
    fgWriteImg(p, p->fgSets[14], 34, p->fgSel.view, false);
    fgWriteImg(p, p->fgSets[14], 35, p->fgFwd.view, false);
    // fg_sel: raw half-res luma pair + the expanded flow pair; out = fgSel.
    fgWriteUbo(p, p->fgSets[15], 0, 160, 16);
    fgWriteImg(p, p->fgSets[15], 32, p->fgLumaP[1].view, false);
    fgWriteImg(p, p->fgSets[15], 33, p->fgLumaC[1].view, false);
    fgWriteImg(p, p->fgSets[15], 34, p->fgFwd.view, false);
    fgWriteImg(p, p->fgSets[15], 35, p->fgBwd.view, false);
    fgWriteImg(p, p->fgSets[15], 48, p->fgSel.view, true);
    fgWriteImg(p, p->fgSets[14], 48, p->fgOut.view, true);

    // -- present-side blit set for fgOut (p->setLayout: binding 0 = curr) --
    {
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = p->descPool;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &p->setLayout;
        PV_TRY(vkAllocateDescriptorSets(p->device, &ai, &p->fgPresentDesc));
        VkDescriptorImageInfo ii{ p->plainSampler, p->fgOut.view, VK_IMAGE_LAYOUT_GENERAL };
        VkWriteDescriptorSet w{};
        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w.dstSet = p->fgPresentDesc;
        w.dstBinding = 0;
        w.descriptorCount = 1;
        w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w.pImageInfo = &ii;
        vkUpdateDescriptorSets(p->device, 1, &w, 0, nullptr);
    }

    // -- copy sets: one per ring slot, bound once. The worker's offscreen copy uses these
    // instead of the ring's own descP, whose prev-bindings the render loop rebinds in flight.
    // Bindings 2/3 (prev) self-bind to the same slot so nothing is left unbound.
    for(int s = 0; s < 3; s++) {
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = p->descPoolPlanes;
        ai.descriptorSetCount = 1;
        ai.pSetLayouts = &p->setLayoutPlanes;
        PV_TRY(vkAllocateDescriptorSets(p->device, &ai, &p->fgCopySets[s]));
        VkDescriptorImageInfo ii[4]{};
        for(int b = 0; b < 4; b++) {
            ii[b].sampler = p->plainSampler;
            ii[b].imageView = (b % 2 == 0) ? p->yuvRing[s].viewY : p->yuvRing[s].viewUV;
            ii[b].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        }
        VkWriteDescriptorSet w[4]{};
        for(int b = 0; b < 4; b++) {
            w[b].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[b].dstSet = p->fgCopySets[s];
            w[b].dstBinding = (uint32_t)b;
            w[b].descriptorCount = 1;
            w[b].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            w[b].pImageInfo = &ii[b];
        }
        vkUpdateDescriptorSets(p->device, 4, w, 0, nullptr);
    }

    // -- FG command buffer --
    VkCommandPoolCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = p->qfam;
    PV_TRY(vkCreateCommandPool(p->device, &pci, nullptr, &p->fgCmdPool));
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = p->fgCmdPool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    PV_TRY(vkAllocateCommandBuffers(p->device, &cbai, &p->fgCmd));
    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    PV_TRY(vkCreateFence(p->device, &fci, nullptr, &p->fgFence));

    // -- one-time setup: everything to GENERAL, clear the flat predictor --
    vkWaitForFences(p->device, 1, &p->fgFence, VK_TRUE, UINT64_MAX);
    vkResetCommandBuffer(p->fgCmd, 0);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(p->fgCmd, &bi);
    VkImageMemoryBarrier b[32];
    int nb = 0;
    auto toGeneral = [&](VkImage img) {
        VkImageMemoryBarrier ib{};
        ib.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        ib.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        ib.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        ib.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        ib.image = img;
        ib.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        b[nb++] = ib;
    };
    for(int i = 0; i < 3; i++) toGeneral(p->fgColor[i].image);
    toGeneral(p->fgOut.image);
    for(int i = 0; i < 4; i++) { toGeneral(p->fgLumaP[i].image); toGeneral(p->fgLumaC[i].image); }
    for(int i = 0; i < 2; i++) toGeneral(p->fgCStab[i].image);
    toGeneral(p->fgFlowZero.image);
    for(int i = 0; i < 2; i++) toGeneral(p->fgFlowLv[i].image);
    toGeneral(p->fgSel.image);
    toGeneral(p->fgFwd.image);
    toGeneral(p->fgBwd.image);
    vkCmdPipelineBarrier(p->fgCmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         0, 0, nullptr, 0, nullptr, nb, b);
    VkClearColorValue z{};
    vkCmdClearColorImage(p->fgCmd, p->fgFlowZero.image, VK_IMAGE_LAYOUT_GENERAL, &z, 1,
                         &b[0].subresourceRange);
    vkEndCommandBuffer(p->fgCmd);
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &p->fgCmd;
    {
        std::lock_guard<std::mutex> lk(p->queueMtx);
        if(vkQueueSubmit(p->queue, 1, &si, p->fgFence) != VK_SUCCESS) return -1;
    }
    vkWaitForFences(p->device, 1, &p->fgFence, VK_TRUE, UINT64_MAX);

    p->fgReady = true;
    PV_LOGI("fg ready: luma=%d flow=%d color=%d", (int)lumaFmt, (int)flowFmt, (int)colorFmt);
    p->fgThread = std::thread(fgThreadFunc, p);
    return 0;
}

void fgDestroy(Presenter* p)
{
    if(!p->fgReady && !p->fgCmdPool) return;
    {
        std::lock_guard<std::mutex> lk(p->fgMtx);
        p->fgQuit = true;
    }
    p->fgCv.notify_all();
    if(p->fgThread.joinable()) p->fgThread.join();
    if(p->fgDumpBuf) vkDestroyBuffer(p->device, p->fgDumpBuf, nullptr);
    if(p->fgDumpMem) {
        if(p->fgDumpMap) vkUnmapMemory(p->device, p->fgDumpMem);
        vkFreeMemory(p->device, p->fgDumpMem, nullptr);
    }
    if(p->fgCmdPool) {
        vkWaitForFences(p->device, 1, &p->fgFence, VK_TRUE, UINT64_MAX);
        vkDestroyCommandPool(p->device, p->fgCmdPool, nullptr);
        p->fgCmdPool = VK_NULL_HANDLE;
    }
    if(p->fgFence) { vkDestroyFence(p->device, p->fgFence, nullptr); p->fgFence = VK_NULL_HANDLE; }
    for(int i = 0; i < 8; i++)
        if(p->fgPipes[i]) vkDestroyPipeline(p->device, p->fgPipes[i], nullptr);
    if(p->fgBlitPlanes) { vkDestroyPipeline(p->device, p->fgBlitPlanes, nullptr); p->fgBlitPlanes = VK_NULL_HANDLE; }
    if(p->fgPipeLayout) vkDestroyPipelineLayout(p->device, p->fgPipeLayout, nullptr);
    if(p->fgDescPool) vkDestroyDescriptorPool(p->device, p->fgDescPool, nullptr);
    if(p->fgSetLayout) vkDestroyDescriptorSetLayout(p->device, p->fgSetLayout, nullptr);
    for(int i = 0; i < 3; i++) {
        if(p->fgFB[i]) vkDestroyFramebuffer(p->device, p->fgFB[i], nullptr);
        fgDestroyImage(p, &p->fgColor[i]);
    }
    fgDestroyImage(p, &p->fgOut);
    for(int i = 0; i < 4; i++) { fgDestroyImage(p, &p->fgLumaP[i]); fgDestroyImage(p, &p->fgLumaC[i]); }
    for(int i = 0; i < 2; i++) fgDestroyImage(p, &p->fgCStab[i]);
    fgDestroyImage(p, &p->fgFlowZero);
    for(int i = 0; i < 2; i++) fgDestroyImage(p, &p->fgFlowLv[i]);
    fgDestroyImage(p, &p->fgSel);
    fgDestroyImage(p, &p->fgFwd);
    fgDestroyImage(p, &p->fgBwd);
    if(p->fgRenderPass) { vkDestroyRenderPass(p->device, p->fgRenderPass, nullptr); p->fgRenderPass = VK_NULL_HANDLE; }
    if(p->fgUboMap) { vkUnmapMemory(p->device, p->fgUboMem); p->fgUboMap = nullptr; }
    if(p->fgUbo) vkDestroyBuffer(p->device, p->fgUbo, nullptr);
    if(p->fgUboMem) vkFreeMemory(p->device, p->fgUboMem, nullptr);
    if(p->fgPartMap) { vkUnmapMemory(p->device, p->fgPartMem); p->fgPartMap = nullptr; }
    if(p->fgPartials) vkDestroyBuffer(p->device, p->fgPartials, nullptr);
    if(p->fgPartMem) vkFreeMemory(p->device, p->fgPartMem, nullptr);
    p->fgReady = false;
    p->fgOutReady.store(0, std::memory_order_release);
    p->fgSeq = 0;
    p->fgThreadPairs = 0;
    for(int i = 0; i < 6; i++) p->fgGm[i] = 0.0f;
}

// Solve the 6x6 normal equations accumulated by of3_gm_reduce and compose the result onto the
// running affine. Inverse-compositional affine: W(x) = A(q) + 0.5 + t, q = x - 0.5,
// A = I + P. Update: A_new = A_old * A_delta^-1, t_new = t_old - A_new * t_delta.
void fgSolveGm(Presenter* p, float covMin)
{
    // Sum the 512 partials (each: 21 H upper-tri, 6 b, coverage, resid, 5 pad).
    double H[6][6] = {}, b[6] = {};
    double cov = 0.0, resid = 0.0;
    for(uint32_t t = 0; t < 512; t++) {
        const float* a = p->fgPartMap + t * 32;
        for(uint32_t k = 0; k < 21; k++) {
            uint32_t row = 0, col = 0, idx = k;
            while(idx > row) { idx -= row + 1; row++; }
            col = k - row * (row + 1) / 2;
            H[row][col] += (double)a[k];
            H[col][row] = H[row][col];
        }
        for(uint32_t i = 0; i < 6; i++) b[i] += (double)a[21 + i];
        cov += (double)a[27];
        resid += (double)a[28];
    }
    if(cov < (double)covMin) {
        // Scene cut or no usable data: reset to identity rather than fitting garbage.
        for(int i = 0; i < 6; i++) p->fgGm[i] = 0.0f;
        memset(p->fgGmPrev, 0, sizeof(p->fgGmPrev));
        memset(p->fgGmPrev2, 0, sizeof(p->fgGmPrev2));
        p->fgGmHave = 0;
        return;
    }
    // LM damping + Gaussian elimination on (H + lambda I) x = b.
    double lam = 1e-4;
    for(int i = 0; i < 6; i++) H[i][i] += lam * (H[i][i] > 0 ? H[i][i] : 1.0);
    double x[6];
    for(int i = 0; i < 6; i++) x[i] = b[i];
    for(int col = 0; col < 6; col++) {
        int piv = col;
        for(int r = col + 1; r < 6; r++)
            if(std::abs(H[r][col]) > std::abs(H[piv][col])) piv = r;
        if(std::abs(H[piv][col]) < 1e-12) { x[col] = 0; continue; }
        if(piv != col) {
            for(int c = 0; c < 6; c++) std::swap(H[col][c], H[piv][c]);
            std::swap(x[col], x[piv]);
        }
        for(int r = col + 1; r < 6; r++) {
            double f = H[r][col] / H[col][col];
            if(f == 0) continue;
            for(int c = col; c < 6; c++) H[r][c] -= f * H[col][c];
            x[r] -= f * x[col];
        }
    }
    double dp[6];
    for(int r = 5; r >= 0; r--) {
        double s = x[r];
        for(int c = r + 1; c < 6; c++) s -= H[r][c] * dp[c];
        dp[r] = (std::abs(H[r][r]) > 1e-12) ? s / H[r][r] : 0.0;
    }
    // A_old, A_delta from parameter vectors.
    float a11 = 1.0f + p->fgGm[0], a12 = p->fgGm[2];
    float a21 = p->fgGm[1],         a22 = 1.0f + p->fgGm[3];
    float d11 = 1.0f + (float)dp[0], d12 = (float)dp[2];
    float d21 = (float)dp[1],        d22 = 1.0f + (float)dp[3];
    float det = d11 * d22 - d12 * d21;
    if(std::abs(det) < 1e-9f) return;   // degenerate update: keep the previous estimate
    float i11 = d22 / det, i12 = -d12 / det, i21 = -d21 / det, i22 = d11 / det;
    // A_new = A_old * A_delta^-1
    float n11 = a11 * i11 + a12 * i21, n12 = a11 * i12 + a12 * i22;
    float n21 = a21 * i11 + a22 * i21, n22 = a21 * i12 + a22 * i22;
    float tdx = (float)dp[4], tdy = (float)dp[5];
    float tx = p->fgGm[4] - (n11 * tdx + n12 * tdy);
    float ty = p->fgGm[5] - (n21 * tdx + n22 * tdy);
    p->fgGm[0] = n11 - 1.0f; p->fgGm[1] = n21; p->fgGm[2] = n12; p->fgGm[3] = n22 - 1.0f;
    p->fgGm[4] = tx; p->fgGm[5] = ty;
    if(p->fgPairsDone < 4)
        PV_LOGI("fg gm: d=[%.4f %.4f %.4f %.4f %.5f %.5f] cov=%.0f resid=%.5f",
                dp[0], dp[1], dp[2], dp[3], dp[4], dp[5], cov, resid / (cov + 1.0));
    p->fgPairsDone++;
}

void fgDispatch(Presenter* p, VkCommandBuffer cb, int pipeIdx, VkDescriptorSet set, uint32_t gx, uint32_t gy)
{
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->fgPipes[pipeIdx]);
    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p->fgPipeLayout, 0, 1, &set, 0, nullptr);
    vkCmdDispatch(cb, gx, gy, 1);
}

void fgSubmitWait(Presenter* p)
{
    vkEndCommandBuffer(p->fgCmd);
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &p->fgCmd;
    {
        std::lock_guard<std::mutex> lk(p->queueMtx);
        if(vkQueueSubmit(p->queue, 1, &si, p->fgFence) != VK_SUCCESS) { PV_LOGE("fg submit failed"); return; }
    }
    vkWaitForFences(p->device, 1, &p->fgFence, VK_TRUE, UINT64_MAX);
}

// Submit the synth segment WITHOUT blocking the worker. Every FG command buffer and the
// present blit share one queue, so the GPU executes them in submission order: the blit that
// samples fgOut always runs after the synth that wrote it, and the compute->fragment barrier
// in the render loop orders the memory. The fence is waited at the NEXT pair's entry, which
// happens ~33 ms later with the GPU long idle - the wait leaves the 16.7 ms slot budget.
void fgSubmitAsync(Presenter* p)
{
    vkEndCommandBuffer(p->fgCmd);
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &p->fgCmd;
    vkResetFences(p->device, 1, &p->fgFence);
    std::lock_guard<std::mutex> lk(p->queueMtx);
    if(vkQueueSubmit(p->queue, 1, &si, p->fgFence) != VK_SUCCESS) PV_LOGE("fg submit failed");
}

// Process one consumed pair on the WORKER thread: copy the newest ring slot into
// fgColor[seq % 3] (unrotated — rotation is a present-side concern), and when a previous copy
// exists run the flow chain for (prev, curr) and synthesize the in-between frame at `alpha`.
// All Vulkan work is submitted from this thread; the present loop only ever reads fgOut AFTER
// fgOutSeq was bumped, which happens only once this thread's fence confirmed GPU completion.
void fgRunPair(Presenter* p, uint64_t seq, int ringSlot, int model, int range, double ptsDms)
{
    const uint64_t wT0Ns = pvNowNs();
    // Wait the PREVIOUS pair's async synth fence here: ~33 ms after that submit, the GPU is
    // long idle, so the tail wait costs nothing while keeping single-fence reuse valid.
    if(seq > 1) vkWaitForFences(p->device, 1, &p->fgFence, VK_TRUE, UINT64_MAX);
    const int curr = (int)(seq % 3);
    const int prevSlot = (int)((seq + 2) % 3);   // (seq - 1) mod 3
    const bool havePrev = seq > 1;
    const bool gmOn = propInt("debug.pv.gm", 1) != 0;
    float alpha = (float)propInt("debug.pv.fgalpha", 0) / 1000.0f;
    // Mode 1 = forward extrapolation (alpha 1.5, zero added latency). Mode 2 = held-midpoint
    // (PxPlay-style): with the newest real reserved for the next R-slot, even spacing demands
    // the EXACT midpoint 0.5 - the early-midpoint 0.35 existed to shave latency that the
    // one-interval hold already pays for.
    if(alpha <= 0.0f) {
        if(propInt("debug.pv.fg", 2) == 1) {
            // EXTRAP: predict one half-interval AHEAD of the newest real, with the
            // horizon paced to the same console-clock EMA as INTERP. At the nominal
            // 33.34 ms cadence this is exactly the old 1.5; when the console runs
            // long (measured encoder stalls to 65 ms), predict less far ahead instead
            // of overshooting into a late real.
            double dms = (ptsDms > 10.0 && ptsDms < 200.0) ? ptsDms : 33.34;
            double ema = p->fgPaceEmaMs > 1.0 ? p->fgPaceEmaMs : 33.34;
            ema += 0.15 * (dms - ema);
            p->fgPaceEmaMs = ema;
            alpha = (float)(1.0 + 16.67 / ema);
            if(alpha > 1.8f) alpha = 1.8f;
        } else {
            // Held-midpoint, CONSOLE-CLOCK paced (PushFPS-style frame pacing repair).
            // The display grid is an even 33.34 ms, but the console encodes unevenly
            // (measured on device: ptsD std 2-5 ms, skipped beats to 65 ms under aim
            // load). A fixed 0.5 lets displayed motion speed wobble by the same per-pair
            // error; pacing the synth against an EMA of the console clock keeps motion
            // even in console time: alpha = 16.67 * ema / (33.34 * ptsD), clamped so an
            // outlier can only step, never jump. Raw ptsD alone is not used - a raw
            // 65 ms pair would make one frame visibly crawl.
            double dms = (ptsDms > 10.0 && ptsDms < 200.0) ? ptsDms : 33.34;
            double ema = p->fgPaceEmaMs > 1.0 ? p->fgPaceEmaMs : 33.34;
            ema += 0.15 * (dms - ema);
            p->fgPaceEmaMs = ema;
            alpha = (float)(16.67 * ema / (33.34 * dms));
            if(alpha < 0.20f) alpha = 0.20f;
            if(alpha > 0.80f) alpha = 0.80f;
        }
    }
    p->fgLastAlpha = alpha;
    p->fgLastEmaMs = (p->fgPaceEmaMs > 1.0 ? p->fgPaceEmaMs : 33.34);

    // Pair roles rotate: refresh the descriptors that name the fgColor slots.
    fgWriteImg(p, p->fgSets[0], 32, p->fgColor[prevSlot].view, false);
    fgWriteImg(p, p->fgSets[1], 32, p->fgColor[curr].view, false);
    fgWriteImg(p, p->fgSets[14], 32, p->fgColor[prevSlot].view, false);
    fgWriteImg(p, p->fgSets[14], 33, p->fgColor[curr].view, false);

    vkResetCommandBuffer(p->fgCmd, 0);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(p->fgCmd, &bi);

    // 1. Offscreen RGBA copy of the newest real frame, via this slot's dedicated copy set.
    VkClearValue clear{};
    clear.color = { { 0.f, 0.f, 0.f, 1.f } };
    VkRenderPassBeginInfo rbi{};
    rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    rbi.renderPass = p->fgRenderPass;
    rbi.framebuffer = p->fgFB[curr];
    rbi.renderArea.extent = { p->fgColor[curr].w, p->fgColor[curr].h };
    rbi.clearValueCount = 1;
    rbi.pClearValues = &clear;
    vkCmdBeginRenderPass(p->fgCmd, &rbi, VK_SUBPASS_CONTENTS_INLINE);
    VkViewport vp{ 0.f, 0.f, (float)p->fgColor[curr].w, (float)p->fgColor[curr].h, 0.f, 1.f };
    VkRect2D sc{ {0, 0}, rbi.renderArea.extent };
    vkCmdSetViewport(p->fgCmd, 0, 1, &vp);
    vkCmdSetScissor(p->fgCmd, 0, 1, &sc);
    struct { int v[5]; float sharpK; } pc = { { 0, 0, 0, model, range }, 0.0f };
    vkCmdBindPipeline(p->fgCmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p->fgBlitPlanes);
    vkCmdBindDescriptorSets(p->fgCmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p->pipeLayoutPlanes,
                            0, 1, &p->fgCopySets[ringSlot], 0, nullptr);
    vkCmdPushConstants(p->fgCmd, p->pipeLayoutPlanes, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(pc), &pc);
    vkCmdDraw(p->fgCmd, 3, 1, 0, 0);
    vkCmdEndRenderPass(p->fgCmd);

    if(!havePrev) {
        fgSubmitWait(p);
        return;
    }

    // Graphics write -> compute read.
    {
        VkImageMemoryBarrier ib{};
        ib.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        ib.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
        ib.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        ib.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        ib.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        ib.image = p->fgColor[curr].image;
        ib.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        ib.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        ib.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(p->fgCmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &ib);
    }

    // 2. Luma pair at full res, then the downsample pyramids.
    fgDispatch(p, p->fgCmd, 0, p->fgSets[0],
               (p->fgLumaP[0].w + 15) / 16, (p->fgLumaP[0].h + 15) / 16);
    fgMemBarrier(p->fgCmd);
    fgDispatch(p, p->fgCmd, 0, p->fgSets[1],
               (p->fgLumaC[0].w + 15) / 16, (p->fgLumaC[0].h + 15) / 16);
    fgMemBarrier(p->fgCmd);
    for(int lvl = 0; lvl < 3; lvl++) {
        fgDispatch(p, p->fgCmd, 1, p->fgSets[2 + lvl],
                   (p->fgLumaP[lvl + 1].w + 15) / 16, (p->fgLumaP[lvl + 1].h + 15) / 16);
        fgMemBarrier(p->fgCmd);
        fgDispatch(p, p->fgCmd, 1, p->fgSets[5 + lvl],
                   (p->fgLumaC[lvl + 1].w + 15) / 16, (p->fgLumaC[lvl + 1].h + 15) / 16);
        fgMemBarrier(p->fgCmd);
    }

    // 3. Global-motion reduce (single warm-started iteration; CPU solves after this submit).
    if(gmOn) {
        float gm[16] = {};
        for(int i = 0; i < 6; i++) gm[i] = p->fgGm[i];
        memcpy(p->fgUboMap + 96, gm, sizeof(gm));
        fgDispatch(p, p->fgCmd, 2, p->fgSets[8], 8, 1);
    }
    fgSubmitWait(p);

    if(gmOn) {
        const uint64_t g0Ns = pvNowNs();
        if(p->fgGmHave >= 2) {
            // Velocity-seeded warm-start (translation only): gm = prev + 0.5*(prev - prev2).
            for(int i = 4; i < 6; i++)
                p->fgGm[i] = p->fgGmPrev[i] + 0.5f * (p->fgGmPrev[i] - p->fgGmPrev2[i]);
        }
        fgSolveGm(p, 200.0f);
        p->fgGmNs.fetch_add(pvNowNs() - g0Ns, std::memory_order_relaxed);
        p->fgGmN.fetch_add(1, std::memory_order_relaxed);
        memcpy(p->fgGmPrev2, p->fgGmPrev, sizeof(p->fgGmPrev2));
        memcpy(p->fgGmPrev, p->fgGm, sizeof(p->fgGmPrev));
        if(p->fgGmHave < 2) p->fgGmHave++;
        {
            const double mag = sqrt((double)p->fgGm[0] * p->fgGm[0]
                                  + (double)p->fgGm[1] * p->fgGm[1]);
            p->fgGmMagSum.store(p->fgGmMagSum.load(std::memory_order_relaxed) + mag,
                                 std::memory_order_relaxed);   // single writer: the worker
            double m0 = p->fgGmMagMax.load(std::memory_order_relaxed);
            while(mag > m0 && !p->fgGmMagMax.compare_exchange_weak(m0, mag)) {}
        }
    }
    else for(int i = 0; i < 6; i++) p->fgGm[i] = 0.0f;

    // 4. Stabilise curr, solve flow coarse->fine, expand + GM add-back, synthesize.
    vkResetCommandBuffer(p->fgCmd, 0);
    vkBeginCommandBuffer(p->fgCmd, &bi);
    if(gmOn) {
        float gm[16] = {};
        for(int i = 0; i < 6; i++) gm[i] = p->fgGm[i];
        memcpy(p->fgUboMap + 96, gm, sizeof(gm));
        fgDispatch(p, p->fgCmd, 3, p->fgSets[9], (p->fgCStab[1].w + 15) / 16, (p->fgCStab[1].h + 15) / 16);
        fgMemBarrier(p->fgCmd);
        fgDispatch(p, p->fgCmd, 3, p->fgSets[10], (p->fgCStab[0].w + 15) / 16, (p->fgCStab[0].h + 15) / 16);
        fgMemBarrier(p->fgCmd);
    }
    fgDispatch(p, p->fgCmd, 4, p->fgSets[11], (p->fgFlowLv[0].w + 15) / 16, (p->fgFlowLv[0].h + 15) / 16);
    fgMemBarrier(p->fgCmd);
    fgDispatch(p, p->fgCmd, 4, p->fgSets[12], (p->fgFlowLv[1].w + 15) / 16, (p->fgFlowLv[1].h + 15) / 16);
    fgMemBarrier(p->fgCmd);
    fgDispatch(p, p->fgCmd, 5, p->fgSets[13],
               (p->fgFwd.w + 15) / 16, (p->fgFwd.h + 15) / 16);
    fgMemBarrier(p->fgCmd);
    // Vector selection (RP6 scheme): winning candidate per half-res texel before compose.
    fgDispatch(p, p->fgCmd, 7, p->fgSets[15],
               (p->fgSel.w + 7) / 8, (p->fgSel.h + 7) / 8);
    fgMemBarrier(p->fgCmd);
    // SelU (bytes 160..176): flowScale + t. t rides the SAME paced alpha as the compose
    // (console-clock EMA), so the candidate projection and the final sample agree.
    {
        float fs = (float)propInt("debug.pv.fgfs", 100) / 100.0f;
        float selT = alpha > 1.0f ? 1.0f : (alpha < 0.0f ? 0.0f : alpha);
        // Sub-pixel refinement is OFF by default: it costs ~2.8 ms of worker wall time
        // (7.6 -> 10.4 ms, 24 late frames/5 s) and its quality benefit cannot be measured
        // without real gameplay motion. A/B it during play: debug.pv.subpx 1
        float subpx = (float)(propInt("debug.pv.subpx", 0) != 0 ? 1 : 0);
        float sel[4] = { fs, selT, subpx, 0.f };
        memcpy(p->fgUboMap + 160, sel, sizeof(sel));
    }
    // SynthU: flowScale, alpha, beta, lambda, epsilon, photoScale, 2 pads, hudRect(disabled).
    {
        float fs = (float)propInt("debug.pv.fgfs", 100) / 100.0f;
        float su[12] = { fs, alpha, 6.0f, 0.35f, 0.05f, 1.0f, 0.f, 0.f, 1e6f, 0.f, -1.f, 0.f };
        memcpy(p->fgUboMap + 48, su, sizeof(su));
    }
    fgDispatch(p, p->fgCmd, 6, p->fgSets[14],
               (p->fgOut.w + 15) / 16, (p->fgOut.h + 15) / 16);
    // Synchronous only when a dump is armed (the readback needs the flow images settled);
    // otherwise submit-and-return: queue order + the blit's barrier make the wait redundant on
    // the critical path, and the fence is reaped at the next pair's entry.
    if(propInt("debug.pv.fgdump", 0) != 0) fgSubmitWait(p);
    else fgSubmitAsync(p);

    // Edge-triggered dump (debug.pv.fgdump): each NEW prop value dumps the CURRENT pair, so
    // dumps can be taken mid-motion from adb while the stream keeps running.
    int fgToken = propInt("debug.pv.fgdump", 0);
    if(fgToken != 0 && fgToken != p->fgDumpToken) {
        p->fgDumpToken = fgToken;
        if(!p->fgDumpMap) {
            VkBufferCreateInfo bci{};
            bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
            // 2 MiB: the 4x4 patch grid needs ~1.18 MiB at 1080p (luma+flow+48 patches),
            // which overflowed the original 1 MiB buffer.
            bci.size = 1 << 21;
            bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            if(vkCreateBuffer(p->device, &bci, nullptr, &p->fgDumpBuf) == VK_SUCCESS) {
                VkMemoryRequirements mr{};
                vkGetBufferMemoryRequirements(p->device, p->fgDumpBuf, &mr);
                uint32_t type = memType(p->phys, mr.memoryTypeBits,
                                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
                VkMemoryAllocateInfo mai{};
                mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
                mai.allocationSize = mr.size;
                mai.memoryTypeIndex = type;
                if(type != UINT32_MAX && vkAllocateMemory(p->device, &mai, nullptr, &p->fgDumpMem) == VK_SUCCESS &&
                   vkBindBufferMemory(p->device, p->fgDumpBuf, p->fgDumpMem, 0) == VK_SUCCESS)
                    vkMapMemory(p->device, p->fgDumpMem, 0, VK_WHOLE_SIZE, 0, (void**)&p->fgDumpMap);
            }
        }
        if(p->fgDumpMap) {
            const uint32_t lw = p->fgLumaC[3].w, lh = p->fgLumaC[3].h;
            const uint32_t fw = p->fgFlowLv[0].w, fh = p->fgFlowLv[0].h;
            const size_t lumaBytes = (size_t)lw * lh * 4;
            const size_t flowBytes = (size_t)fw * fh * 8;
            const size_t patchOff = (lumaBytes + flowBytes + 255) & ~(size_t)255;
            vkResetCommandBuffer(p->fgCmd, 0);
            vkBeginCommandBuffer(p->fgCmd, &bi);
            VkBufferImageCopy c{};
            c.imageSubresource = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1 };
            c.imageExtent = { lw, lh, 1 };
            c.bufferRowLength = lw;
            c.bufferImageHeight = lh;
            vkCmdCopyImageToBuffer(p->fgCmd, p->fgLumaC[3].image, VK_IMAGE_LAYOUT_GENERAL, p->fgDumpBuf, 1, &c);
            c.imageExtent = { fw, fh, 1 };
            c.bufferOffset = lumaBytes;
            c.bufferRowLength = fw;
            c.bufferImageHeight = fh;
            vkCmdCopyImageToBuffer(p->fgCmd, p->fgFlowLv[0].image, VK_IMAGE_LAYOUT_GENERAL, p->fgDumpBuf, 1, &c);
            struct Src { Presenter::FgImage* img; size_t off; };
            // 4x4 grid of 64x64 patches per image: the centre patch alone can look healthy while
            // edges or HUD-masked regions fail to warp. 48 patches * 16384 B fits the 1 MiB buffer.
            Src srcs[48];
            int nSrc = 0;
            for(int gy = 0; gy < 4; gy++) {
                for(int gx = 0; gx < 4; gx++) {
                    const int cell = gy * 4 + gx;
                    const size_t base = patchOff + (size_t)cell * 16384 * 3;
                    Src tri[3] = {
                        { &p->fgColor[curr], base },
                        { &p->fgColor[prevSlot], base + 16384 },
                        { &p->fgOut, base + 32768 },
                    };
                    for(auto& s : tri) {
                        c.imageExtent = { 64, 64, 1 };
                        c.imageOffset = { (int32_t)(s.img->w * (2 * gx + 1) / 8 - 32),
                                          (int32_t)(s.img->h * (2 * gy + 1) / 8 - 32), 0 };
                        c.bufferOffset = s.off;
                        c.bufferRowLength = 64;
                        c.bufferImageHeight = 64;
                        vkCmdCopyImageToBuffer(p->fgCmd, s.img->image, VK_IMAGE_LAYOUT_GENERAL,
                                               p->fgDumpBuf, 1, &c);
                        srcs[nSrc++] = { s.img, s.off };
                    }
                }
            }
            fgSubmitWait(p);

            const float* luma = (const float*)p->fgDumpMap;
            double lumaSum = 0;
            for(uint32_t i = 0; i < lw * lh; i++) lumaSum += fabsf(luma[i]);
            lumaSum /= (double)lw * lh;
            const uint16_t* fl = (const uint16_t*)(p->fgDumpMap + lumaBytes);
            double fx = 0, fy = 0;
            for(uint32_t i = 0; i < fw * fh; i++) {
                fx += fabsf(halfToFloat(fl[i * 4 + 0]));
                fy += fabsf(halfToFloat(fl[i * 4 + 1]));
            }
            fx /= (double)fw * fh;
            fy /= (double)fw * fh;
            // Per-cell SADs over the 4x4 grid. The old centre-patch metric can look healthy while
            // edges or masked regions fail to warp; the oc/cp ratio per cell (alpha 1.5 ideal:
            // ~0.5 everywhere) exposes any region that is not displacing.
            uint32_t sad_oc = 0, sad_op = 0, sad_cp = 0;
            char grid[192];
            int go = 0;
            for(int cell = 0; cell < 16; cell++) {
                const uint8_t* pc = p->fgDumpMap + patchOff + (size_t)cell * 16384 * 3;
                const uint8_t* pp = pc + 16384;
                const uint8_t* po = pp + 16384;
                uint32_t soc = 0, sop = 0, scp = 0;
                for(int i = 0; i < 64 * 64 * 4; i += 4) {
                    for(int ch = 0; ch < 3; ch++) {
                        int dc = pc[i + ch] - po[i + ch], dp = pp[i + ch] - po[i + ch], cp = pc[i + ch] - pp[i + ch];
                        soc += (uint32_t)(dc < 0 ? -dc : dc);
                        sop += (uint32_t)(dp < 0 ? -dp : dp);
                        scp += (uint32_t)(cp < 0 ? -cp : cp);
                    }
                }
                sad_oc += soc; sad_op += sop; sad_cp += scp;
                const double r = scp ? (double)soc / (double)scp : -1.0;
                go += snprintf(grid + go, sizeof(grid) - go, "%.2f ", r);
            }
            grid[go > 0 ? go - 1 : 0] = 0;
            PV_LOGI("fgdump: tok=%d pair=%llu currFB=%d ringSlot=%d prevRingSlot=%d dt=%llums "
                    "luma=%.4f flow=(%.3f,%.3f)px sad_oc=%u sad_op=%u sad_cp=%u",
                    fgToken, (unsigned long long)seq, curr, ringSlot, p->fgPrevRingSlot,
                    p->fgPrevPairNs ? (unsigned long long)((pvNowNs() - p->fgPrevPairNs) / 1000000ull) : 0ull,
                    lumaSum, fx, fy, sad_oc, sad_op, sad_cp);
            PV_LOGI("fggrid oc/cp (4x4, L->R T->B): %s", grid);
            p->fgPrevRingSlot = ringSlot;
            p->fgPrevPairNs = pvNowNs();
        }
    }

    {
        const uint64_t wNs = pvNowNs() - wT0Ns;
        p->fgWLatNs.fetch_add(wNs, std::memory_order_relaxed);
        p->fgWN.fetch_add(1, std::memory_order_relaxed);
        uint64_t m = p->fgWMaxNs.load(std::memory_order_relaxed);
        while(wNs > m && !p->fgWMaxNs.compare_exchange_weak(m, wNs)) {}
        if(wNs > 15000000ull) p->fgWLate.fetch_add(1, std::memory_order_relaxed);
    }
    // GPU completion of the synth is fence-confirmed: safe for the present loop to blit fgOut.
    p->fgOutReady.store(seq, std::memory_order_release);
}

// Chase (rubber-instead-of-drop): re-run ONLY the compose from the last consumed pair's
// images, flow and select map, one further display interval ahead. The pair submit is
// fence-confirmed by the time the present loop shows its synth, so waiting fgFence here is
// instant; the request arrives with a full display interval of lead time, and the compose
// alone is ~2 ms GPU. A starved slot then presents fresh (warped) content instead of a
// repeat - the panel never falls back to a 30 Hz beat while a real frame is late.
void fgRunChase(Presenter* p, int k)
{
    vkWaitForFences(p->device, 1, &p->fgFence, VK_TRUE, UINT64_MAX);
    const double step = 16.67 / p->fgLastEmaMs;
    float alpha = (float)(p->fgLastAlpha + step * (double)k);
    if(alpha > 3.0f) alpha = 3.0f;
    // SynthU (bytes 48..): flowScale, alpha, then the pair block's remaining fields.
    {
        float fs = (float)propInt("debug.pv.fgfs", 100) / 100.0f;
        float su[12] = { fs, alpha, 6.0f, 0.35f, 0.05f, 1.0f, 0.f, 0.f, 1e6f, 0.f, -1.f, 0.f };
        memcpy(p->fgUboMap + 48, su, sizeof(su));
    }
    vkResetCommandBuffer(p->fgCmd, 0);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    if(vkBeginCommandBuffer(p->fgCmd, &bi) != VK_SUCCESS) return;
    fgDispatch(p, p->fgCmd, 6, p->fgSets[14],
               (p->fgOut.w + 15) / 16, (p->fgOut.h + 15) / 16);
    fgSubmitAsync(p);
    p->fgOutReady.store(p->fgOutReady.load(std::memory_order_acquire) + 1,
                        std::memory_order_release);
}

// Worker: consumes the newest pending pair (stale ones are skipped — the chain always runs on
// adjacent consumed frames, so a skipped decode costs one synth opportunity, nothing more).
void fgThreadFunc(Presenter* p)
{
    uint64_t consumed = 0;    // pairs this thread has taken (drives fgColor triple-buffer roles)
    uint64_t lastSeq = 0;     // pending seq already consumed (chase-only wakes repeat it)
    while(true) {
        Presenter::FgPair pair{};
        {
            std::unique_lock<std::mutex> lk(p->fgMtx);
            p->fgCv.wait(lk, [p] { return p->fgQuit || p->fgWake; });
            if(p->fgQuit) return;
            pair = p->fgPending;
            p->fgWake = false;
        }
        if(p->fgBroken || !p->fgReady) { p->fgChaseReq.store(0); continue; }
        if(pair.seq != lastSeq) {
            lastSeq = pair.seq;
            consumed++;
            p->fgThreadPairs++;
            if(p->fgThreadPairs < 3)
                PV_LOGI("fg pair: seq=%llu slot=%d model=%d range=%d",
                        (unsigned long long)pair.seq, pair.ringSlot, pair.model, pair.range);
            fgRunPair(p, consumed, pair.ringSlot, pair.model, pair.range, pair.ptsDms);
        }
        // Rubber instead of drop: drain starved-slot requests (bounded; a long console
        // stall would otherwise pile requests faster than slots exist).
        int chase = p->fgChaseReq.exchange(0, std::memory_order_acq_rel);
        for(int k = 0; k < chase && k < 4; k++)
            fgRunChase(p, k + 1);
    }
}

} // namespace

namespace {

// ---------------------------------------------------------------------------------------------
// Render loop. Runs on its own thread and never touches the decoder directly: it only reads the
// published AHardwareBuffer handles. Timing is driven by the swapchain's own pacing, so a frame
// that arrives late simply gets presented when it arrives — nothing queues up behind it.
// ---------------------------------------------------------------------------------------------
void destroySwapchain(Presenter* p)
{
    if(!p->device) return;
    for(auto f : p->framebuffers) if(f) vkDestroyFramebuffer(p->device, f, nullptr);
    p->framebuffers.clear();
    if(p->renderPass) { vkDestroyRenderPass(p->device, p->renderPass, nullptr); p->renderPass = VK_NULL_HANDLE; }
    for(auto v : p->swapViews) if(v) vkDestroyImageView(p->device, v, nullptr);
    p->swapViews.clear();
    p->swapImages.clear();
    if(p->swapchain) { vkDestroySwapchainKHR(p->device, p->swapchain, nullptr); p->swapchain = VK_NULL_HANDLE; }
}

void renderLoop(Presenter* p)
{
    bool recreatePending = false;
    uint64_t lastPresentNs = 0;
    const uint64_t frameNs = (uint64_t)(1e9 / TARGET_HZ);
    int fgLastSlot = -2;      // yuvNewest PRESENTED at a real slot (grid-lock aware)
    uint64_t gridSlotN = 0;   // present-slot parity: reals own the even phase
    uint64_t rateMarkNs = 0;
    uint64_t ratePrevPresented = 0, ratePrevSynth = 0, ratePrevDecode = 0;
    // Absolute 60 Hz grid the presents are anchored to (fgActive only). Zero = re-anchor on the
    // next successful present.
    uint64_t gridNextNs = 0;
    // HUD 1-second window counters.
    uint64_t hudMarkNs = 0;
    int hudR = 0, hudS = 0, hudD = 0;
    double hudGpuAcc = 0.0;

    // Present-rhythm diagnostics: per-present kind and spacing (0.1 ms units) plus
    // decode-arrival jitter, logged every 3 s. This is the objective record of what the
    // eye receives: an even R/S alternation at 16.7 ms reads as smooth 60.
    char seqK[192];
    unsigned seqDt[192];
    int seqI = 0;
    uint64_t seqPrevNs = 0;
    uint64_t seqMarkNs = 0;
    uint64_t lastRealNs = 0;
    double jitAccMs = 0.0;
    uint64_t jitN = 0;

    while(p->running.load(std::memory_order_relaxed)) {
        if(recreatePending) {
            recreatePending = false;
            vkDeviceWaitIdle(p->device);
            destroySwapchain(p);
            if(createSwapchain(p) != 0) break;
            continue;
        }
        // Frame generation: the app setting is the source of truth; debug.pv.fg (unset here in
        // normal use) only overrides during bring-up.
        int fgMode = propInt("debug.pv.fg", p->fgAppMode.load(std::memory_order_relaxed));
        // Frame generation fills the swapchain slots BETWEEN decodes, so the loop must wake on
        // the 60 Hz clock, not only on new frames. Everything else stays decode-driven.
        const bool fgActive = fgMode != 0 && p->srcMode != 0 && p->fgOutReady.load() > 0;
        uint64_t nowNs = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        // Grid-anchored pacing. Spacing measured from the last present DRIFTS: any late present
        // (worker stall, queue wait) shifts every following slot and the eye reads the beats as
        // judder. Anchoring to a fixed 16.67 ms grid keeps every frame on its vblank; the
        // resync clause handles a stall that jumped the grid by a whole slot.
        // A decode that is already waiting must NEVER be held for the grid: the grid exists
        // to time SYNTH slots between reals, not to delay reals. Holding reals to the grid
        // and then letting FIFO wait for vblank was two queueing waits per frame - the
        // 'tons of latency' regression. Peek for a pending decode first.
        bool pendingDecode = false;
        if(p->srcMode != 0) {
            std::lock_guard<std::mutex> lk(p->pubMutex);
            pendingDecode = p->yuvNewest >= 0 && p->yuvNewest != fgLastSlot;
        } else {
            AHardwareBuffer* nw = nullptr;
            { std::lock_guard<std::mutex> lk(p->pubMutex); nw = p->newest; }
            pendingDecode = nw != nullptr;   // AHB path: any fresh buffer counts as pending
        }
        // SCHEDULED PRESENT pacing on an ABSOLUTE refresh grid. Relative pacing
        // ("last present + refresh") accumulated every sleep overshoot as drift and lost a
        // whole slot whenever the overshoot crossed a refresh boundary - that was present at
        // 57/s instead of 60. An absolute grid advances by exactly one refresh per present,
        // so overshoot corrects itself on the next slot instead of compounding.
        if(p->schedOn && p->refreshNs) {
            if(!p->schedGridNs) p->schedGridNs = nowNs;
            if(nowNs + 300000ull < p->schedGridNs) {   // early for this slot: wait it out
                std::this_thread::sleep_for(std::chrono::microseconds(200));
                continue;
            }
            // Do NOT advance here: the grid must advance only when a frame is actually
            // presented (see the post-present block). Advancing on gate passage let the grid
            // run ahead of reality and starve the synth slots.
            if(nowNs > p->schedGridNs + 2 * p->refreshNs) {
                p->schedGridNs = nowNs;               // long stall: resync, never burst
            }
        }
        if(fgActive && lastPresentNs && !pendingDecode) {
            if(!gridNextNs) gridNextNs = lastPresentNs + frameNs;
            if(nowNs < gridNextNs - 200000) {
                std::this_thread::sleep_for(std::chrono::microseconds(300));
                continue;
            }
            gridNextNs = nowNs + frameNs;
        } else if(!fgActive || pendingDecode) {
            gridNextNs = 0;
        }
        // Wait until there is something to present.
        if(!p->dirty.exchange(false)) {
            if(!fgActive) {
                std::this_thread::sleep_for(std::chrono::microseconds(500));
                continue;
            }
            // fgActive: fall through — the synthetic frame is due even without a decode.
        }

        bool haveNew = false;
        bool evenSlot = true;   // set below when grid-lock decides the phase
        ImportedFrame* fCur = nullptr;
        ImportedFrame* fPrev = nullptr;
        if(p->srcMode != 0) {
            // Decoder buffer-source: newest/previous are ring indices.
            std::lock_guard<std::mutex> lk(p->pubMutex);
            if(p->yuvNewest < 0) continue;
            // GRID-LOCK (PxPlay's measured behaviour: 88% of reals held at an EXACT 33 ms
            // grid, FG-ON 99% at 16 ms): reals present only on their own 33.34 ms phase of
            // the 60 Hz clock, absorbing the console's arrival jitter (ptsD std 2-5 ms
            // under load). On-arrival presents made the real cadence wobble 33.3+-5 ms,
            // which reads as a constant 40-50 Hz feel even with synth filling 60. The
            // frame a real arrived just after an even slot waits <= one slot for its
            // phase - the same one-slot budget PxPlay spends for its dead-locked feel.
            // debug.pv.gridlock 0 restores present-on-arrival.
            // OFF by default: the mode-2 anchoring swap already pays the one-slot hold
            // interpolation requires; a phase wait on top of it doubled latency.
            const bool gridlock = propInt("debug.pv.gridlock", p->tuneGridlock.load()) != 0;
            evenSlot = ((gridSlotN & 1ull) == 0ull);
            gridSlotN++;
            if(!gridlock || evenSlot) {
                haveNew = p->yuvNewest != fgLastSlot;
                if(haveNew) fgLastSlot = p->yuvNewest;
            }
            // Odd phase under grid-lock: the newest frame WAITS (<= one slot); the synth
            // or a chase frame presents now, and the chase request below extrapolates
            // the old pair through the hold.
            fCur = &p->yuvRing[p->yuvNewest];
            fPrev = &p->yuvRing[p->yuvPrev >= 0 ? p->yuvPrev : p->yuvNewest];
            // HELD-MIDPOINT schedule (PxPlay-style, mode 2): the newest decoded frame is
            // RESERVED for the next R-slot, so every generated frame is anchored BETWEEN two
            // received frames - the only 30->60 layout with mathematically even steps:
            //   N@+1 interval, mid(N,N+1), N+1@+1 interval, mid(N+1,N+2), N+2@+1 interval
            // all 16.7 ms apart, positions 0, 0.5d, d, 1.5d, 2d. This R-slot therefore shows
            // the frame that arrived one interval ago (fPrev). The worker still consumes the
            // NEWEST pair - only the presented image changes. Mode 1 (extrapolate) presents
            // the newest immediately as before.
            // Mode-2 ANCHORING swap (must stay ON under grid-lock too): the even slot
            // displays N-1 so the mid(N-1,N) synth lands between its true displayed
            // neighbours. Disabling this under grid-lock made every mid one pair stale:
            // k ~ 3 (early), 44.6% of triples outside the band, duplicates 50% - the
            // anchoring, not latency, is what this swap buys. PxPlay's FG-ON holds its
            // reals the same way.
            if(fgMode == 2 && p->fgReady && p->yuvPrev >= 0) {
                ImportedFrame* held = fCur;
                fCur = fPrev;
                fPrev = held;
            }
        } else {
            AHardwareBuffer* cur = nullptr;
            AHardwareBuffer* prev = nullptr;
            {
                std::lock_guard<std::mutex> lk(p->pubMutex);
                cur = p->newest;
                prev = p->previous;
            }
            if(!cur) continue;
            fCur = getOrImport(p, cur);
            if(!fCur) continue;
            fPrev = prev ? getOrImport(p, prev) : fCur;
            if(!fPrev) fPrev = fCur;
        }

        // Pace: if a second present is due within this interval, present the blend now.
        uint64_t now2Ns = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        bool blend = p->blendNext.exchange(false);

        uint32_t slot = p->frameIdx % RING;
        vkWaitForFences(p->device, 1, &p->fence[slot], VK_TRUE, UINT64_MAX);
        vkResetFences(p->device, 1, &p->fence[slot]);

        uint32_t imgIndex = 0;
        VkResult acq = vkAcquireNextImageKHR(p->device, p->swapchain, UINT64_MAX,
                                             p->semAcquire[slot], VK_NULL_HANDLE, &imgIndex);
        // SUBOPTIMAL only means "this still presents but the ideal size changed". Recreating on
        // it caused a swapchain rebuild per frame, so we only rebuild on OUT_OF_DATE.
        if(acq == VK_ERROR_OUT_OF_DATE_KHR) {
            recreatePending = true;
            break;
        }
        if(acq != VK_SUCCESS && acq != VK_SUBOPTIMAL_KHR) {
            PV_LOGW("vkAcquireNextImageKHR: %s", vkstr(acq));
            continue;
        }

        vkResetCommandBuffer(p->cmds[slot], 0);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vkBeginCommandBuffer(p->cmds[slot], &bi);

        if(p->queryPool && p->haveTimestamps) {
            vkCmdResetQueryPool(p->cmds[slot], p->queryPool, slot * 2, 2);
            vkCmdWriteTimestamp(p->cmds[slot], VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                p->queryPool, slot * 2);
        }

        // The codec rewrites the AHB contents behind Vulkan's back (the Image is closed right
        // after publish, so the decoder reuses each buffer), so never trust the cached layout:
        // transition from UNDEFINED every frame to pick up the external writes. The producer is
        // not a Vulkan queue; HOST|TRANSFER is the best available proxy for its write stages.
        VkImageMemoryBarrier b{};
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = fCur->image;
        b.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        b.srcAccessMask = VK_ACCESS_HOST_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(p->cmds[slot],
                             VK_PIPELINE_STAGE_HOST_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b);
        fCur->layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

        // Stage-2 frame generation: hand the new pair to the worker thread. The chain (offscreen
        // copy, luma, flow, synth) never blocks the present path; a synthetic frame becomes
        // presentable only after the worker fence-confirmed its GPU completion (fgOutReady).
        const uint64_t fgOutSeq = p->fgOutReady.load(std::memory_order_acquire);
        // debug.pv.fgonly: present NOTHING but synthesized frames while a fresh one exists.
        // The discriminating test for "is the flow chain alive": with the camera panning,
        // continuing smooth motion = real warps; a frozen slideshow = zero-flow copies.
        const bool fgOnly = propInt("debug.pv.fgonly", 0) != 0;
        const bool synthPresent = fgMode != 0 && p->fgReady && (fgOnly || !haveNew)
                                 && fgOutSeq > p->fgLastShown;
        if(fgMode != 0 && haveNew && p->srcMode != 0 && !p->fgBroken && p->vidW) {
            if(!p->fgReady && fgInit(p, p->vidW, p->vidH) != 0) {
                PV_LOGE("fgInit failed; frame generation disabled");
                p->fgBroken = 1;
            }
            if(p->fgReady) {
                int model = propInt("debug.pv.model", 2);
                int range = propInt("debug.pv.range", 0) != 0 ? 1 : 0;
                // The ring slot this frame lives in: yuvNewest captured under the pubMutex
                // above == the slot the worker must copy from.
                int ringSlot = -1;
                uint64_t ptCur = 0, ptPrev = 0;
                {
                    std::lock_guard<std::mutex> lk(p->pubMutex);
                    ringSlot = p->yuvNewest;
                    int rs2 = p->yuvPrev;
                    if(ringSlot >= 0) ptCur = p->yuvPts[ringSlot];
                    if(rs2 >= 0 && rs2 != ringSlot) ptPrev = p->yuvPts[rs2];
                }
                // True console pacing for this pair (encode timestamps, network-immune).
                double pairDms = 0.0;
                if(ptCur > 0 && ptPrev > 0 && ptCur > ptPrev && ptCur - ptPrev < 400000ull) {
                    double dms = (double)(ptCur - ptPrev) / 1000.0;   // us -> ms
                    pairDms = dms;
                    p->paceN++;
                    p->paceSum += dms;
                    p->paceSq += dms * dms;
                    if(dms < p->paceMin) p->paceMin = dms;
                    if(dms > p->paceMax) p->paceMax = dms;
                    int bkt = dms < 25.0 ? 0 : dms < 30.0 ? 1 : dms < 33.0 ? 2 :
                              dms < 35.0 ? 3 : dms < 38.0 ? 4 : dms < 43.0 ? 5 :
                              dms < 50.0 ? 6 : 7;
                    p->paceHist[bkt]++;
                } else if(ptCur == 0 || ptPrev == 0) {
                    p->paceBad++;
                }
                if(ringSlot >= 0) {
                    std::lock_guard<std::mutex> lk(p->fgMtx);
                    p->fgPending.ptsDms = pairDms;
                    p->fgPending.seq = ++p->fgSeq;
                    p->fgPending.ringSlot = ringSlot;
                    p->fgPending.model = model;
                    p->fgPending.range = range;
                    p->fgWake = true;
                    p->fgCv.notify_one();
                }
            }
        }
        if(synthPresent) {
            // fgOut was written by the FG compute submit; make it visible to this blit.
            VkImageMemoryBarrier fgb{};
            fgb.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            fgb.oldLayout = VK_IMAGE_LAYOUT_GENERAL;
            fgb.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            fgb.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            fgb.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            fgb.image = p->fgOut.image;
            fgb.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
            fgb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            fgb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            vkCmdPipelineBarrier(p->cmds[slot], VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1, &fgb);
        }

        VkClearValue clear{};
        clear.color = {{ 0.f, 0.f, 0.f, 1.f }};
        VkRenderPassBeginInfo rbi{};
        rbi.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
        rbi.renderPass = p->renderPass;
        rbi.framebuffer = p->framebuffers[imgIndex];
        rbi.renderArea.extent = p->extent;
        rbi.clearValueCount = 1;
        rbi.pClearValues = &clear;
        vkCmdBeginRenderPass(p->cmds[slot], &rbi, VK_SUBPASS_CONTENTS_INLINE);

        VkViewport vp{ 0.f, 0.f, (float)p->extent.width, (float)p->extent.height, 0.f, 1.f };
        VkRect2D sc{ {0, 0}, p->extent };
        vkCmdSetViewport(p->cmds[slot], 0, 1, &vp);
        vkCmdSetScissor(p->cmds[slot], 0, 1, &sc);
        int rot = propInt("debug.pv.rotation", p->rotation);
        int fy = propInt("debug.pv.flipy", p->flipY);
        int m = propInt("debug.pv.mode", blend ? 1 : 0);
        const bool viaPlanes = fCur->planes && propInt("debug.pv.planes", 1) != 0;
        if(synthPresent) {
            // Synthetic slot: blit the FG output (already RGBA) with the plain blit pipeline.
            // fgOut is stored bottom-up (the offscreen copy pipeline carries pv_blit.vert's
            // implicit 1-y flip), i.e. vertically mirrored relative to the ring NV12 the flipY
            // knob compensates for — so the synth present needs the OPPOSITE flipY.
            vkCmdBindPipeline(p->cmds[slot], VK_PIPELINE_BIND_POINT_GRAPHICS, p->blit);
            vkCmdBindDescriptorSets(p->cmds[slot], VK_PIPELINE_BIND_POINT_GRAPHICS,
                                    p->pipeLayout, 0, 1, &p->fgPresentDesc, 0, nullptr);
            struct { int v[3]; float sharpK; } pcvals = { { 0, rot, fy ? 0 : 1 },
                (float)propInt("debug.pv.sharp", p->tuneSharp.load()) / 100.0f };
            vkCmdPushConstants(p->cmds[slot], p->pipeLayout, VK_SHADER_STAGE_FRAGMENT_BIT,
                               0, sizeof(pcvals), &pcvals);
        } else
        // Manual YUV path wins for concrete 2-plane imports unless switched off at runtime:
        //   adb shell setprop debug.pv.planes 0    (use the driver's YCbCr sampler instead)
        if(viaPlanes) {
            // Refresh the previous-frame plane bindings only when the previous AHB changed.
            if(fPrev->planes && fCur->descPrevKey != (const void*)fPrev) {
                VkDescriptorImageInfo pdii[2]{};
                pdii[0].sampler = p->plainSampler;
                pdii[0].imageView = fPrev->viewY;
                pdii[0].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                pdii[1].sampler = p->plainSampler;
                pdii[1].imageView = fPrev->viewUV;
                pdii[1].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                VkWriteDescriptorSet pw[2]{};
                for(int i = 0; i < 2; i++) {
                    pw[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    pw[i].dstSet = fCur->descP;
                    pw[i].dstBinding = (uint32_t)(2 + i);
                    pw[i].descriptorCount = 1;
                    pw[i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                    pw[i].pImageInfo = &pdii[i];
                }
                vkUpdateDescriptorSets(p->device, 2, pw, 0, nullptr);
                fCur->descPrevKey = (const void*)fPrev;
            }
            int model = propInt("debug.pv.model", 2);                 // 2=BT.709 3=BT.601
            int range = propInt("debug.pv.range", 0) != 0 ? 1 : 0;   // 0=narrow 1=full
            struct { int v[5]; float sharpK; } pcvals = { { m, rot, fy, model, range },
                (float)propInt("debug.pv.sharp", p->tuneSharp.load()) / 100.0f };
            vkCmdBindPipeline(p->cmds[slot], VK_PIPELINE_BIND_POINT_GRAPHICS, p->blitPlanes);
            vkCmdBindDescriptorSets(p->cmds[slot], VK_PIPELINE_BIND_POINT_GRAPHICS,
                                    p->pipeLayoutPlanes, 0, 1, &fCur->descP, 0, nullptr);
            vkCmdPushConstants(p->cmds[slot], p->pipeLayoutPlanes, VK_SHADER_STAGE_FRAGMENT_BIT,
                               0, sizeof(pcvals), &pcvals);
        } else {
            vkCmdBindPipeline(p->cmds[slot], VK_PIPELINE_BIND_POINT_GRAPHICS, p->blit);
            vkCmdBindDescriptorSets(p->cmds[slot], VK_PIPELINE_BIND_POINT_GRAPHICS, p->pipeLayout,
                                    0, 1, &fCur->desc, 0, nullptr);
            struct { int v[3]; float sharpK; } pcvals = { { m, rot, fy },
                (float)propInt("debug.pv.sharp", p->tuneSharp.load()) / 100.0f };
            vkCmdPushConstants(p->cmds[slot], p->pipeLayout, VK_SHADER_STAGE_FRAGMENT_BIT,
                               0, sizeof(pcvals), &pcvals);
        }
        vkCmdDraw(p->cmds[slot], 3, 1, 0, 0);

        // Present-cadence HUD: per-second text update + draw, top-left over the video.
        if(p->hudPipe && p->hudMap) {
            hudR += haveNew ? 1 : 0;
            if(haveNew && p->srcMode != 0) {
                int rs3 = -1;
                uint64_t inNs = 0;
                {
                    std::lock_guard<std::mutex> lk(p->pubMutex);
                    rs3 = p->yuvNewest;
                    if(rs3 >= 0) inNs = p->yuvInNs[rs3];
                }
                if(inNs && lastPresentNs > inNs) {
                    double ms = (double)(lastPresentNs - inNs) / 1e6;
                    if(ms < 500.0) {
                        p->latSumMs += ms;
                        p->latN++;
                        if(ms > p->latMaxMs) p->latMaxMs = ms;
                    }
                }
            }
            hudS += synthPresent ? 1 : 0;
            hudD += (haveNew || synthPresent) ? 0 : 1;
            // Rubber instead of drop: a slot presented without a new real asks the worker
            // to extrapolate the current pair one further interval out, so the NEXT slot
            // gets fresh warped content instead of a repeat. PxPlay's constant-60Hz feel
            // under console stalls is exactly this trade (warp over 30Hz beat).
            if(fgMode == 1 && p->fgReady && !p->fgBroken && p->srcMode != 0
               && propInt("debug.pv.chase", p->tuneChase.load()) != 0
               && ((!haveNew && evenSlot) || !synthPresent)) {
                {
                    std::lock_guard<std::mutex> lk(p->fgMtx);
                    p->fgChaseReq.fetch_add(1);
                    p->fgWake = true;
                }
                p->fgCv.notify_one();
            }
            hudGpuAcc += p->lastGpuUs.load();
            if(lastPresentNs - hudMarkNs >= 1000000000ull) {
                double secs = hudMarkNs ? (double)(lastPresentNs - hudMarkNs) / 1e9 : 1.0;
                int n = hudR + hudS + hudD;
                double msAvg = n ? hudGpuAcc / 1000.0 / n : 0.0;
                char txt[33];
                snprintf(txt, sizeof(txt), "R%2d S%2d D%2d G%d.%d",
                         (int)(hudR / secs), (int)(hudS / secs), (int)(hudD / secs),
                         (int)msAvg, (int)(msAvg * 10.0) % 10);
                uint32_t packed[8] = {};
                for(int i = 0; i < 32 && txt[i]; i++)
                    packed[i >> 2] |= (uint32_t)(uint8_t)txt[i] << ((i & 3) * 8);
                memcpy(p->hudMap, packed, sizeof(packed));
                hudMarkNs = lastPresentNs;
                hudR = hudS = hudD = 0;
                hudGpuAcc = 0.0;
            }
            vkCmdBindPipeline(p->cmds[slot], VK_PIPELINE_BIND_POINT_GRAPHICS, p->hudPipe);
            vkCmdBindDescriptorSets(p->cmds[slot], VK_PIPELINE_BIND_POINT_GRAPHICS,
                                    p->hudPipeLayout, 0, 1, &p->hudSet, 0, nullptr);
            vkCmdDraw(p->cmds[slot], 3, 1, 0, 0);
        }
        vkCmdEndRenderPass(p->cmds[slot]);

        if(p->queryPool && p->haveTimestamps) {
            vkCmdWriteTimestamp(p->cmds[slot], VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                p->queryPool, slot * 2 + 1);
        }

        vkEndCommandBuffer(p->cmds[slot]);

        VkPipelineStageFlags waitStage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.waitSemaphoreCount = 1;
        si.pWaitSemaphores = &p->semAcquire[slot];
        si.pWaitDstStageMask = &waitStage;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &p->cmds[slot];
        si.signalSemaphoreCount = 1;
        si.pSignalSemaphores = &p->semRender[slot];
        // Submit + present under one lock: the FG worker shares this queue.
        std::lock_guard<std::mutex> qLK(p->queueMtx);
        VkResult sr = vkQueueSubmit(p->queue, 1, &si, p->fence[slot]);
        if(sr != VK_SUCCESS) {
            PV_LOGW("vkQueueSubmit: %s", vkstr(sr));
            continue;
        }

        VkPresentInfoKHR pi{};
        pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
        pi.waitSemaphoreCount = 1;
        pi.pWaitSemaphores = &p->semRender[slot];
        pi.swapchainCount = 1;
        pi.pSwapchains = &p->swapchain;
        pi.pImageIndices = &imgIndex;
        // Ask the compositor to report when this frame really reached the glass.
        VkPresentTimeGOOGLE ptime{};
        VkPresentTimesInfoGOOGLE ptinfo{};
        if(p->displayTiming) {
            const uint64_t pid = p->nPresented.load() + 1;
            ptime.presentID = pid;
            // Stamp THIS present, not the previous one: lastPresentNs is only refreshed
            // after the submit, so using it here reported the prior frame's time and
            // inflated the measured glass latency by one full frame.
            p->dispSubmitNs[pid % Presenter::kDispRing] = nowNs;
            // Target the next refresh. actualPresentTime comes back on the same
            // CLOCK_MONOTONIC, so timingCompMs is a directly measured skew between our
            // clock and scanout; subtracting it removes the constant offset that would
            // otherwise make every scheduled target land a refresh late.
            if(p->schedOn && p->refreshNs) {
                const uint64_t target = nowNs + p->refreshNs;
                ptime.desiredPresentTime = (uint64_t)((int64_t)target - (int64_t)(p->timingCompMs * 1e6));
            } else {
                ptime.desiredPresentTime = 0;   // 0 = ASAP
            }
            ptinfo.sType = VK_STRUCTURE_TYPE_PRESENT_TIMES_INFO_GOOGLE;
            ptinfo.swapchainCount = 1;
            ptinfo.pTimes = &ptime;
            pi.pNext = &ptinfo;
        }
        VkResult pr = vkQueuePresentKHR(p->queue, &pi);
        if(pr == VK_ERROR_OUT_OF_DATE_KHR) {
            recreatePending = true;
            break;
        }

        // Collect the GPU time from two frames ago (the fence has already passed for it).
        if(p->queryPool && p->haveTimestamps) {
            uint64_t ts[2] = {};
            if(vkGetQueryPoolResults(p->device, p->queryPool, slot * 2, 2,
                                    sizeof(ts), ts, sizeof(uint64_t),
                                    VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
                if(ts[1] > ts[0]) {
                    VkPhysicalDeviceProperties props{};
                    vkGetPhysicalDeviceProperties(p->phys, &props);
                    double nsPerTick = props.limits.timestampPeriod;
                    p->lastGpuUs.store((double)(ts[1] - ts[0]) * nsPerTick / 1000.0);
                }
            }
        }

        p->nPresented++;
        if(p->schedOn && p->refreshNs) {
            if(!p->schedGridNs) p->schedGridNs = lastPresentNs;
            p->schedGridNs += p->refreshNs;     // one slot per PRESENTED frame
        }
        if(blend) p->nBlend++;
        if(synthPresent) {
            p->nSynth++;
            p->fgLastShown = fgOutSeq;
        }
        // Fresh timestamp: FG generation may have taken several milliseconds.
        lastPresentNs = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
        // Rate report every 5 s: the ground truth for "is it really 60".
        if(lastPresentNs - rateMarkNs > 5000000000ull) {
            double dt = (double)(lastPresentNs - rateMarkNs) / 1e9;
            uint64_t pr = p->nPresented.load(), sy = p->nSynth.load(), de = p->nDecode.load();
            // Console pacing report (same cadence): the per-pair pts deltas measured above.
            if(p->paceN >= 8 || p->paceBad > 0) {
                if(p->paceN >= 8) {
                    double avg = p->paceSum / p->paceN;
                    double var = p->paceSq / p->paceN - avg * avg;
                    if(var < 0.0) var = 0.0;
                    PV_LOGI("pacing: ptsD avg=%.2fms std=%.2f min=%.1f max=%.1f n=%u | "
                            "hist <25:%u 25-30:%u 30-33:%u 33-35:%u 35-38:%u 38-43:%u 43-50:%u 50+:%u",
                            avg, sqrt(var), p->paceMin, p->paceMax, p->paceN,
                            p->paceHist[0], p->paceHist[1], p->paceHist[2], p->paceHist[3],
                            p->paceHist[4], p->paceHist[5], p->paceHist[6], p->paceHist[7]);
                } else {
                    PV_LOGI("pacing: pts unavailable (n=%u bad=%u)", p->paceN, p->paceBad);
                }
            }
            p->paceN = 0; p->paceBad = 0; p->paceSum = 0.0; p->paceSq = 0.0;
            p->paceMin = 1e9; p->paceMax = 0.0;
            memset(p->paceHist, 0, sizeof(p->paceHist));
            // MEASURED display latency. The compositor reports, per presentID, the time the
            // frame actually reached the glass. Both that timestamp and our submit stamp are
            // CLOCK_MONOTONIC, so the difference IS the eye's latency - no inference.
            if(p->displayTiming && p->fnGetCycle && !p->refreshKnown) {
        VkRefreshCycleDurationGOOGLE rcd{};
        if(p->fnGetCycle(p->device, p->swapchain, &rcd) == VK_SUCCESS && rcd.refreshDuration > 0) {
            p->refreshNs = rcd.refreshDuration;
            p->refreshKnown = true;
            PV_LOGI("refresh cycle: %.3f ms", (double)rcd.refreshDuration / 1e6);
        }
    }
    if(p->displayTiming && p->fnGetPast) {
                uint32_t cnt = 16;
                VkPastPresentationTimingGOOGLE past[16]{};
                if(p->fnGetPast(p->device, p->swapchain, &cnt, past) == VK_SUCCESS) {
                    for(uint32_t i = 0; i < cnt && i < 16; i++) {
                        if(!past[i].actualPresentTime || !past[i].presentID) continue;
                        const uint32_t id = (uint32_t)past[i].presentID;
                        const uint64_t subNs = p->dispSubmitNs[id % Presenter::kDispRing];
                        if(subNs && past[i].actualPresentTime > subNs) {
                            const double ms = (double)(past[i].actualPresentTime - subNs) / 1e6;
                            if(ms < 200.0) {
                                p->dispLatSumMs += ms;
                                p->dispLatN++;
                                if(ms > p->dispLatMaxMs) p->dispLatMaxMs = ms;
                                // Track the clock skew as a slow EMA so a scheduled target can
                                // be expressed in the compositor's own time base.
                                p->timingCompMs += 0.02 * (ms - p->timingCompMs);
                                p->timingHave = true;
                            }
                        }
                    }
                }
            }
            if(p->dispLatN) {
                PV_LOGI("glass latency: submit->on-screen avg=%.1fms max=%.1fms n=%llu",
                        p->dispLatSumMs / (double)p->dispLatN, p->dispLatMaxMs,
                        (unsigned long long)p->dispLatN);
                p->dispLatSumMs = 0.0; p->dispLatMaxMs = 0.0; p->dispLatN = 0;
            }
            if(p->latN) {
                PV_LOGI("latency: decode->present avg=%.1fms max=%.1fms n=%llu (adds the "
                        "display's own <=16.7ms vblank wait)",
                        p->latSumMs / (double)p->latN, p->latMaxMs,
                        (unsigned long long)p->latN);
                p->latSumMs = 0.0; p->latMaxMs = 0.0; p->latN = 0;
            }
            PV_LOGI("rate: present=%.1f/s (synth %.1f/s) decode=%.1f/s",
                    (double)(pr - ratePrevPresented) / dt,
                    (double)(sy - ratePrevSynth) / dt,
                    (double)(de - ratePrevDecode) / dt);
            rateMarkNs = lastPresentNs;
            ratePrevPresented = pr;
            ratePrevSynth = sy;
            ratePrevDecode = de;
        }
        // Present-kind ring: R = real, S = synth, D = duplicate slot, each with the spacing
        // since the previous present in 0.1 ms. Reported every 3 s alongside worker latency.
        {
            const char k = haveNew ? 'R' : (synthPresent ? 'S' : 'D');
            seqK[seqI % 192] = k;
            seqDt[seqI % 192] = seqPrevNs
                    ? (unsigned)((lastPresentNs - seqPrevNs) / 100000ull) : 0;
            seqI++;
            seqPrevNs = lastPresentNs;
            if(haveNew) {
                if(lastRealNs) {
                    double devMs = (double)(lastPresentNs - lastRealNs) / 1e6 - 33.333;
                    if(devMs < 0.0) devMs = -devMs;
                    jitAccMs += devMs;
                    jitN++;
                }
                lastRealNs = lastPresentNs;
            }
            if(seqMarkNs && lastPresentNs - seqMarkNs >= 3000000000ull) {
                const int n = seqI < 192 ? seqI : 192;
                char line[512];
                int o = 0;
                for(int i = 0; i < n && o < 460; i++) {
                    const int idx = (seqI - n + i + 384) % 192;
                    o += snprintf(line + o, sizeof(line) - o, "%c%u ", seqK[idx], seqDt[idx]);
                }
                line[o] = 0;
                double dtAvg = 0.0;
                unsigned dtMax = 0;
                for(int i = 0; i < n; i++) {
                    dtAvg += (double)seqDt[i];
                    if(seqDt[i] > dtMax) dtMax = seqDt[i];
                }
                if(n) dtAvg /= (double)n;
                const uint64_t wN = p->fgWN.load(std::memory_order_relaxed);
                const double wAvg = wN ? (double)p->fgWLatNs.load(std::memory_order_relaxed)
                                       / (double)wN / 1e6 : 0.0;
                const double wMax = (double)p->fgWMaxNs.load(std::memory_order_relaxed) / 1e6;
                const uint64_t gN = p->fgGmN.load(std::memory_order_relaxed);
                const double gAvg = gN ? (double)p->fgGmNs.load(std::memory_order_relaxed)
                                        / (double)gN / 1e6 : 0.0;
                const double gmMagAvg = gN ? p->fgGmMagSum.load(std::memory_order_relaxed)
                                            / (double)gN : 0.0;
                PV_LOGI("fgseq(0.1ms): %s| dtAvg=%.1f dtMax=%.1f | worker avg=%.1f max=%.1f "
                        "late=%llu gm=%.2f gmV=%.1f/%.1fpx | decJit=%.1fms",
                        line, dtAvg / 10.0, dtMax / 10.0, wAvg, wMax,
                        (unsigned long long)p->fgWLate.load(std::memory_order_relaxed), gAvg,
                        gmMagAvg, p->fgGmMagMax.load(std::memory_order_relaxed),
                        jitN ? jitAccMs / (double)jitN : 0.0);
                seqI = 0;
                seqMarkNs = lastPresentNs;
                jitAccMs = 0.0;
                jitN = 0;
                p->fgWLatNs.store(0, std::memory_order_relaxed);
                p->fgWN.store(0, std::memory_order_relaxed);
                p->fgWMaxNs.store(0, std::memory_order_relaxed);
                p->fgWLate.store(0, std::memory_order_relaxed);
                p->fgGmNs.store(0, std::memory_order_relaxed);
                p->fgGmMagSum.store(0.0, std::memory_order_relaxed);
                p->fgGmMagMax.store(0.0, std::memory_order_relaxed);
                p->fgGmN.store(0, std::memory_order_relaxed);
            }
            if(!seqMarkNs) seqMarkNs = lastPresentNs;
        }
        p->frameIdx++;
    }
}

} // namespace

// ---------------------------------------------------------------------------------------------
// JNI
// ---------------------------------------------------------------------------------------------
// Defined in hwme-probe.cpp (GLES, no Vulkan). See that file for why the hardware estimator
// matters: the Adreno 650 exposes it through GLES only, not VK_QCOM_image_processing.
extern "C" int hwmeSelfTest(int knownShiftX, int knownShiftY, int texW, int texH);

extern "C" {

static jboolean pv_supported_impl(void);

JNIEXPORT jboolean JNICALL
Java_com_metallic_chiaki_stream_VkPresenter_00024Companion_nativeSupported(JNIEnv*, jclass)
{
    return pv_supported_impl();
}

JNIEXPORT jboolean JNICALL
Java_com_metallic_chiaki_stream_VkPresenter_nativeSupported(JNIEnv*, jclass)
{
    return pv_supported_impl();
}

// Matches the private @JvmStatic external in VkPresenter's companion object.
static jint pv_source_mode_impl(void)
{
    return propInt("debug.pv.src", 1);
}

JNIEXPORT jint JNICALL
Java_com_metallic_chiaki_stream_VkPresenter_00024Companion_nativeSourceMode(JNIEnv*, jclass)
{
    return pv_source_mode_impl();
}

JNIEXPORT jint JNICALL
Java_com_metallic_chiaki_stream_VkPresenter_nativeSourceMode(JNIEnv*, jclass)
{
    return pv_source_mode_impl();
}

// Called by the decoder's output thread (chiaki-jni.c sessionSetVkPresenter) with the codec's
// linear ByteBuffer frame: copies it into a Vulkan-owned NV12 ring slot.
void pv_publish_yuv(void *user, const uint8_t *data, size_t size,
                    int width, int height, int stride, int slice_height, int color_format,
                    int64_t pts_us)
{
    publishYuvFrame((Presenter *)user, data, size, width, height, stride, slice_height, color_format, pts_us);
}

static jboolean pv_supported_impl(void)
{
    // Report true only if the driver actually exposes the extensions the present path needs.
    // Cheap check: create an instance and enumerate device extensions once.
    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.apiVersion = VK_API_VERSION_1_1;
    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    VkInstance inst = VK_NULL_HANDLE;
    if(vkCreateInstance(&ici, nullptr, &inst) != VK_SUCCESS) return JNI_FALSE;

    uint32_t n = 0;
    vkEnumeratePhysicalDevices(inst, &n, nullptr);
    bool ok = false;
    if(n > 0) {
        std::vector<VkPhysicalDevice> devs(n);
        vkEnumeratePhysicalDevices(inst, &n, devs.data());
        uint32_t dn = 0;
        vkEnumerateDeviceExtensionProperties(devs[0], nullptr, &dn, nullptr);
        std::vector<VkExtensionProperties> exts(dn);
        vkEnumerateDeviceExtensionProperties(devs[0], nullptr, &dn, exts.data());
        bool ahb = false, ycbcr = false;
        for(auto& e : exts) {
            if(std::strcmp(e.extensionName,
                VK_ANDROID_EXTERNAL_MEMORY_ANDROID_HARDWARE_BUFFER_EXTENSION_NAME) == 0) ahb = true;
            if(std::strcmp(e.extensionName, VK_KHR_SAMPLER_YCBCR_CONVERSION_EXTENSION_NAME) == 0) ycbcr = true;
        }
        ok = ahb && ycbcr;
    }
    vkDestroyInstance(inst, nullptr);
    return ok ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT jlong JNICALL
Java_com_metallic_chiaki_stream_VkPresenter_nativeCreate(JNIEnv* env, jobject, jobject jsurface)
{
    ANativeWindow* win = ANativeWindow_fromSurface(env, jsurface);
    if(!win) { PV_LOGE("ANativeWindow_fromSurface failed"); return 0; }

    auto* p = new Presenter();
    p->window = win;

    if(createInstanceAndDevice(p) != 0) { PV_LOGE("device bring-up failed"); return 0; }
    if(createSwapchain(p) != 0) { PV_LOGE("swapchain failed"); return 0; }
    if(createCommandResources(p) != 0) { PV_LOGE("command resources failed"); return 0; }
    if(createDescriptorsAndPipeline(p) != 0) { PV_LOGE("pipeline failed"); return 0; }

    // Frame source: 0 = AHB ImageReader (zero-copy), 1 = decoder ByteBuffer copies.
    p->srcMode = propInt("debug.pv.src", 1);
    PV_LOGI("frame source mode: %s", p->srcMode == 0 ? "AHB import" : "decoder buffer");

    // One-shot hardware motion-estimation capability probe. Off unless asked for, because it
    // creates its own GLES context and is a diagnostic, not a per-frame path. This is how we
    // find out whether the Adreno texture unit can replace our 7-8 ms shader flow solve.
    if(propInt("debug.pv.hwme", 0) != 0) {
        PV_LOGI("hwme: running hardware motion-estimation probe");
        int r = hwmeSelfTest(8, 4, 1280, 720);
        PV_LOGI("hwme: RESULT=0x%x (1=ctx 2=ME 4=field 8=vector-ok 16=extrap 32=extrap-img)", r);
        if(r & 8) PV_LOGI("hwme: hardware motion estimation VERIFIED on this GPU");
        else if(r & 4) PV_LOGI("hwme: ME call works but vector did not match the known shift");
        else if(r & 2) PV_LOGI("hwme: ME entry point present but no usable field");
        else PV_LOGI("hwme: no hardware motion estimation available");
    }
    p->ready = true;
    p->running.store(true);
    p->renderThread = std::thread(renderLoop, p);
    PV_LOGI("presenter ready %ux%u", p->extent.width, p->extent.height);
    return (jlong)(uintptr_t)p;
}

// The app's frame-generation setting (0 = off, 1 = extrapolation). Called once at open();
// the render loop re-reads it every iteration, so it also serves any future live toggle.
JNIEXPORT void JNICALL
Java_com_metallic_chiaki_stream_VkPresenter_nativeSetFgMode(JNIEnv*, jobject, jlong handle, jint mode)
{
    auto* p = (Presenter*)(uintptr_t)handle;
    if(!p) return;
    p->fgAppMode.store((int)mode, std::memory_order_relaxed);
    PV_LOGI("frame gen mode from app: %d", (int)mode);
}

// Hardware Adreno motion-estimation probe (defined in hwme-probe.cpp).
// Bitmask: 1=GLES context, 2=glTexEstimateMotionQCOM resolved, 4=motion field read,
// 8=vector matched a known synthetic shift, 16=glExtrapolateTex2DQCOM resolved,
// 32=extrapolation produced a non-black image. Creates and destroys its own surfaceless EGL
// context, so calling it during a stream cannot disturb the present path.
JNIEXPORT jint JNICALL
Java_com_metallic_chiaki_stream_VkPresenter_nativeHwMotionProbe(JNIEnv*, jclass)
{
    return (jint)hwmeSelfTest(8, 4, 1280, 720);
}

// App settings -> presenter tuning (sharpening x100, chase on/off, grid-lock on/off).
// These used to be debug props only; the settings screen now owns them, and the props
// remain as per-session overrides for bring-up.
JNIEXPORT void JNICALL
Java_com_metallic_chiaki_stream_VkPresenter_nativeSetTuning(JNIEnv*, jobject, jlong handle,
                                                           jint sharp, jint chase, jint gridlock)
{
    auto* p = (Presenter*)(uintptr_t)handle;
    if(!p) return;
    p->tuneSharp.store(sharp > 0 ? sharp : 0);
    p->tuneChase.store(chase != 0 ? 1 : 0);
    p->tuneGridlock.store(gridlock != 0 ? 1 : 0);
}

// Called from the decode thread for every decoded frame. Never blocks, never touches pixels.
JNIEXPORT void JNICALL
Java_com_metallic_chiaki_stream_VkPresenter_nativePublish(JNIEnv* env, jobject, jlong handle, jobject jbuffer)
{
    auto* p = (Presenter*)(uintptr_t)handle;
    if(!p || !p->ready) return;

    AHardwareBuffer* ahb = AHardwareBuffer_fromHardwareBuffer(env, jbuffer);
    if(!ahb) return;

    std::lock_guard<std::mutex> lk(p->pubMutex);
    // Rotate: previous <- newest <- incoming. AHardwareBuffer refcount is held by the Java Image
    // for the duration of the callback, so we must acquire our own reference and drop the old one.
    AHardwareBuffer_acquire(ahb);
    if(p->newest) AHardwareBuffer_release(p->newest);
    p->newest = ahb;
    if(p->previous && p->previous != ahb) AHardwareBuffer_release(p->previous);
    p->previous = (p->newest && p->newest != ahb) ? p->newest : p->previous;
    p->dirty.store(true);
}

JNIEXPORT jdouble JNICALL
Java_com_metallic_chiaki_stream_VkPresenter_nativeGpuUs(JNIEnv*, jobject, jlong handle)
{
    auto* p = (Presenter*)(uintptr_t)handle;
    return p ? p->lastGpuUs.load() : 0.0;
}

JNIEXPORT jlongArray JNICALL
Java_com_metallic_chiaki_stream_VkPresenter_nativeStats(JNIEnv* env, jobject, jlong handle)
{
    auto* p = (Presenter*)(uintptr_t)handle;
    jlong vals[4] = { 0, 0, 0, 0 };
    if(p) {
        vals[0] = (jlong)p->nPresented.load();
        vals[1] = (jlong)p->nBlend.load();
        vals[2] = (jlong)p->nImport.load();
        vals[3] = (jlong)(p->lastGpuUs.load() * 1000.0);
    }
    jlongArray arr = env->NewLongArray(4);
    env->SetLongArrayRegion(arr, 0, 4, vals);
    return arr;
}

JNIEXPORT void JNICALL
Java_com_metallic_chiaki_stream_VkPresenter_nativeDestroy(JNIEnv*, jobject, jlong handle)
{
    auto* p = (Presenter*)(uintptr_t)handle;
    if(!p) return;
    p->running.store(false);
    if(p->renderThread.joinable()) p->renderThread.join();
    if(p->device) vkDeviceWaitIdle(p->device);   // teardown only, never in the loop

    for(auto& kv : p->cache) {
        ImportedFrame& f = kv.second;
        if(f.image) vkDestroyImage(p->device, f.image, nullptr);
        if(f.memory) vkFreeMemory(p->device, f.memory, nullptr);
        if(f.view) vkDestroyImageView(p->device, f.view, nullptr);
        if(f.viewY) vkDestroyImageView(p->device, f.viewY, nullptr);
        if(f.viewUV) vkDestroyImageView(p->device, f.viewUV, nullptr);
    }
    p->cache.clear();
    // Buffer-source ring: unmap before freeing.
    for(int s = 0; s < 3; s++) {
        ImportedFrame& f = p->yuvRing[s];
        if(f.viewY) vkDestroyImageView(p->device, f.viewY, nullptr);
        if(f.viewUV) vkDestroyImageView(p->device, f.viewUV, nullptr);
        if(f.image) vkDestroyImage(p->device, f.image, nullptr);
        if(f.memory) {
            if(p->yuvMap[s]) vkUnmapMemory(p->device, f.memory);
            vkFreeMemory(p->device, f.memory, nullptr);
        }
    }
    if(p->newest) AHardwareBuffer_release(p->newest);
    if(p->previous) AHardwareBuffer_release(p->previous);

    fgDestroy(p);   // Stage-2 resources (teardown only, never in the loop)

    if(p->queryPool) vkDestroyQueryPool(p->device, p->queryPool, nullptr);
    if(p->blit) vkDestroyPipeline(p->device, p->blit, nullptr);
    if(p->blitPlanes) vkDestroyPipeline(p->device, p->blitPlanes, nullptr);
    if(p->hudPipe) vkDestroyPipeline(p->device, p->hudPipe, nullptr);
    if(p->hudPipeLayout) vkDestroyPipelineLayout(p->device, p->hudPipeLayout, nullptr);
    if(p->hudPool) vkDestroyDescriptorPool(p->device, p->hudPool, nullptr);
    if(p->hudSetLayout) vkDestroyDescriptorSetLayout(p->device, p->hudSetLayout, nullptr);
    if(p->hudBuf) vkDestroyBuffer(p->device, p->hudBuf, nullptr);
    if(p->hudMem) {
        if(p->hudMap) vkUnmapMemory(p->device, p->hudMem);
        vkFreeMemory(p->device, p->hudMem, nullptr);
    }
    if(p->pipeLayout) vkDestroyPipelineLayout(p->device, p->pipeLayout, nullptr);
    if(p->pipeLayoutPlanes) vkDestroyPipelineLayout(p->device, p->pipeLayoutPlanes, nullptr);
    if(p->descPool) vkDestroyDescriptorPool(p->device, p->descPool, nullptr);
    if(p->descPoolPlanes) vkDestroyDescriptorPool(p->device, p->descPoolPlanes, nullptr);
    if(p->setLayout) vkDestroyDescriptorSetLayout(p->device, p->setLayout, nullptr);
    if(p->setLayoutPlanes) vkDestroyDescriptorSetLayout(p->device, p->setLayoutPlanes, nullptr);
    if(p->plainSampler) vkDestroySampler(p->device, p->plainSampler, nullptr);
    if(p->ycbcrSampler) vkDestroySampler(p->device, p->ycbcrSampler, nullptr);
    if(p->ycbcrConv) vkDestroySamplerYcbcrConversion(p->device, p->ycbcrConv, nullptr);
    for(int i = 0; i < RING; i++) {
        if(p->semAcquire[i]) vkDestroySemaphore(p->device, p->semAcquire[i], nullptr);
        if(p->semRender[i]) vkDestroySemaphore(p->device, p->semRender[i], nullptr);
        if(p->fence[i]) vkDestroyFence(p->device, p->fence[i], nullptr);
    }
    if(p->cmdPool) vkDestroyCommandPool(p->device, p->cmdPool, nullptr);
    destroySwapchain(p);
    if(p->device) vkDestroyDevice(p->device, nullptr);
    if(p->instance) vkDestroyInstance(p->instance, nullptr);
    if(p->window) ANativeWindow_release(p->window);
    delete p;
}

} // extern "C"

#endif // __ANDROID_API__ >= 26
