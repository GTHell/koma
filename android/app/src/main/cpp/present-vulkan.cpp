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
#include <cstdint>
#include <cstdlib>
#include <cstring>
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

    bool ready = false;
};

} // namespace

#include "pv_vert.h"
#include "pv_frag.h"
#include "pv_frag_planes.h"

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
    std::vector<const char*> enable;
    for(const char* w : want) {
        bool ok = false;
        for(auto& a : avail) if(std::strcmp(a.extensionName, w) == 0) { ok = true; break; }
        if(ok) { enable.push_back(w); PV_LOGI("extension: %s", w); }
        else PV_LOGW("extension MISSING: %s", w);
    }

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

    uint32_t imgCount = caps.minImageCount + 1;
    if(caps.maxImageCount && imgCount > caps.maxImageCount) imgCount = caps.maxImageCount;

    // MAILBOX = lowest latency (no vsync queueing). Fall back to FIFO.
    uint32_t pmn = 0;
    vkGetPhysicalDeviceSurfacePresentModesKHR(p->phys, p->surface, &pmn, nullptr);
    std::vector<VkPresentModeKHR> pms(pmn);
    vkGetPhysicalDeviceSurfacePresentModesKHR(p->phys, p->surface, &pmn, pms.data());
    VkPresentModeKHR mode = VK_PRESENT_MODE_FIFO_KHR;
    for(auto m : pms) if(m == VK_PRESENT_MODE_MAILBOX_KHR) mode = m;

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
    pcr.size = sizeof(int) * 3;   // { mode, rotation, flipY }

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
    ppcr.size = sizeof(int) * 5;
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
                     int w, int h, int stride, int slice, int colorFormat)
{
    if(!p->ready || w <= 0 || h <= 0) return;
    if(stride < w) stride = w;      // defensive: some codecs omit these keys
    if(slice < h) slice = h;
    if(!p->ringReady && ensureYuvRing(p, w, h) != 0) return;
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
        p->yuvPrev = cur >= 0 ? cur : slot;
        p->yuvNewest = slot;
        p->dirty.store(true);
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

    while(p->running.load(std::memory_order_relaxed)) {
        if(recreatePending) {
            recreatePending = false;
            vkDeviceWaitIdle(p->device);
            destroySwapchain(p);
            if(createSwapchain(p) != 0) break;
            continue;
        }
        // Wait until there is something to present.
        if(!p->dirty.exchange(false)) {
            std::this_thread::sleep_for(std::chrono::microseconds(500));
            continue;
        }

        ImportedFrame* fCur = nullptr;
        ImportedFrame* fPrev = nullptr;
        if(p->srcMode != 0) {
            // Decoder buffer-source: newest/previous are ring indices.
            std::lock_guard<std::mutex> lk(p->pubMutex);
            if(p->yuvNewest < 0) continue;
            fCur = &p->yuvRing[p->yuvNewest];
            fPrev = &p->yuvRing[p->yuvPrev >= 0 ? p->yuvPrev : p->yuvNewest];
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
        uint64_t nowNs = (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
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
        // Manual YUV path wins for concrete 2-plane imports unless switched off at runtime:
        //   adb shell setprop debug.pv.planes 0    (use the driver's YCbCr sampler instead)
        const bool viaPlanes = fCur->planes && propInt("debug.pv.planes", 1) != 0;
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
            int pcvals[5] = { m, rot, fy, model, range };
            vkCmdBindPipeline(p->cmds[slot], VK_PIPELINE_BIND_POINT_GRAPHICS, p->blitPlanes);
            vkCmdBindDescriptorSets(p->cmds[slot], VK_PIPELINE_BIND_POINT_GRAPHICS,
                                    p->pipeLayoutPlanes, 0, 1, &fCur->descP, 0, nullptr);
            vkCmdPushConstants(p->cmds[slot], p->pipeLayoutPlanes, VK_SHADER_STAGE_FRAGMENT_BIT,
                               0, sizeof(pcvals), pcvals);
        } else {
            vkCmdBindPipeline(p->cmds[slot], VK_PIPELINE_BIND_POINT_GRAPHICS, p->blit);
            vkCmdBindDescriptorSets(p->cmds[slot], VK_PIPELINE_BIND_POINT_GRAPHICS, p->pipeLayout,
                                    0, 1, &fCur->desc, 0, nullptr);
            int pcvals[3] = { m, rot, fy };
            vkCmdPushConstants(p->cmds[slot], p->pipeLayout, VK_SHADER_STAGE_FRAGMENT_BIT,
                               0, sizeof(pcvals), pcvals);
        }
        vkCmdDraw(p->cmds[slot], 3, 1, 0, 0);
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
        if(blend) p->nBlend++;
        lastPresentNs = nowNs;
        p->frameIdx++;
    }
}

} // namespace

// ---------------------------------------------------------------------------------------------
// JNI
// ---------------------------------------------------------------------------------------------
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
                    int width, int height, int stride, int slice_height, int color_format)
{
    publishYuvFrame((Presenter *)user, data, size, width, height, stride, slice_height, color_format);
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

    p->ready = true;
    p->running.store(true);
    p->renderThread = std::thread(renderLoop, p);
    PV_LOGI("presenter ready %ux%u", p->extent.width, p->extent.height);
    return (jlong)(uintptr_t)p;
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

    if(p->queryPool) vkDestroyQueryPool(p->device, p->queryPool, nullptr);
    if(p->blit) vkDestroyPipeline(p->device, p->blit, nullptr);
    if(p->blitPlanes) vkDestroyPipeline(p->device, p->blitPlanes, nullptr);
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
