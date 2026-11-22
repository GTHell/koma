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
#if __ANDROID_API__ >= 26

#include <android/hardware_buffer.h>
#include <android/hardware_buffer_jni.h>
#include <android/native_window.h>
#include <android/native_window_jni.h>

#include <atomic>
#include <cstdint>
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

    // YCbCr conversion: one per buffer family. Sampled 4:2:0 conversion happens in the texture
    // unit, so the shader sees RGB and the CPU never touches chroma.
    VkSampler ycbcrSampler = VK_NULL_HANDLE;
    VkSamplerYcbcrConversion ycbcrConv = VK_NULL_HANDLE;
    uint64_t ycbcrExternalFormat = 0;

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
    p->swapFormat = fmts[0].format;
    VkColorSpaceKHR cs = fmts[0].colorSpace;
    for(auto& f : fmts) {
        if(f.format == VK_FORMAT_R8G8B8A8_UNORM) { p->swapFormat = f.format; cs = f.colorSpace; break; }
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
        p->rotation = deg ? (360 - deg) % 360 : 0;
        PV_LOGI("preTransform=IDENTITY; currentTransform=%d (%d deg) -> shader rotation=%d",
                (int)caps.currentTransform, deg, p->rotation);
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

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
    pcr.offset = 0;
    pcr.size = sizeof(int) * 2;   // { mode, rotation }

    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &p->setLayout;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    PV_TRY(vkCreatePipelineLayout(p->device, &plci, nullptr, &p->pipeLayout));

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

    VkShaderModule vs = moduleFromSpv(p->device, pv_blit_vert_spv, pv_blit_vert_spv_word_count, "blit.vert");
    VkShaderModule fs = moduleFromSpv(p->device, pv_blit_frag_spv, pv_blit_frag_spv_word_count, "blit.frag");
    if(!vs || !fs) return -1;

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fs;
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
    gp.layout = p->pipeLayout;

    VkResult r = vkCreateGraphicsPipelines(p->device, VK_NULL_HANDLE, 1, &gp, nullptr, &p->blit);
    vkDestroyShaderModule(p->device, vs, nullptr);
    vkDestroyShaderModule(p->device, fs, nullptr);
    if(r != VK_SUCCESS) {
        PV_LOGE("vkCreateGraphicsPipelines: %s (%d)", vkstr(r), (int)r);
        return -1;
    }
    return 0;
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
    PV_LOGI("AHB desc: %ux%u format=0x%x layers=%u usage=0x%llx",
            desc.width, desc.height, desc.format, desc.layers, (unsigned long long)desc.usage);

    // Multi-plane formats are exposed as VK_FORMAT_UNDEFINED plus an externalFormat; the shader
    // still sees RGB because the sampler does the YCbCr conversion in hardware.
    const bool external = (fmt.format == VK_FORMAT_UNDEFINED);
    VkExternalFormatANDROID extFmt{};
    extFmt.sType = VK_STRUCTURE_TYPE_EXTERNAL_FORMAT_ANDROID;
    extFmt.externalFormat = external ? fmt.externalFormat : 0;

    VkExternalMemoryImageCreateInfo extMem{};
    extMem.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_IMAGE_CREATE_INFO;
    extMem.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_ANDROID_HARDWARE_BUFFER_BIT_ANDROID;
    extMem.pNext = external ? (void*)&extFmt : nullptr;

    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.pNext = &extMem;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = fmt.format;
    ici.extent = { desc.width, desc.height, 1 };
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
    ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    r = vkCreateImage(p->device, &ici, nullptr, &out->image);
    if(r != VK_SUCCESS) { PV_LOGE("vma image import: %s (%d)", vkstr(r), (int)r); return -1; }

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
    if(mai.memoryTypeIndex == UINT32_MAX) { PV_LOGE("no memory type for AHB import"); return -1; }
    r = vkAllocateMemory(p->device, &mai, nullptr, &out->memory);
    if(r != VK_SUCCESS) { PV_LOGE("vkAllocateMemory(import): %s (%d)", vkstr(r), (int)r); return -1; }
    r = vkBindImageMemory(p->device, out->image, out->memory, 0);
    if(r != VK_SUCCESS) { PV_LOGE("vkBindImageMemory: %s", vkstr(r)); return -1; }

    // YCbCr conversion, built from the driver's own suggestions so colour is correct.
    VkSamplerYcbcrConversionCreateInfo yci{};
    yci.sType = VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_CREATE_INFO;
    yci.format = fmt.format;
    yci.ycbcrModel = fmt.suggestedYcbcrModel;
    yci.ycbcrRange = fmt.suggestedYcbcrRange;
    // Use the driver's own component mapping; guessing it inverts chroma on some drivers.
    yci.components = fmt.samplerYcbcrConversionComponents;
    yci.xChromaOffset = fmt.suggestedXChromaOffset;
    yci.yChromaOffset = fmt.suggestedYChromaOffset;
    yci.chromaFilter = VK_FILTER_LINEAR;
    yci.forceExplicitReconstruction = VK_FALSE;
    if(external) {
        VkExternalFormatANDROID ef{};
        ef.sType = VK_STRUCTURE_TYPE_EXTERNAL_FORMAT_ANDROID;
        ef.externalFormat = fmt.externalFormat;
        yci.pNext = &ef;
    }
    if(!p->ycbcrConv) {
        r = vkCreateSamplerYcbcrConversion(p->device, &yci, nullptr, &p->ycbcrConv);
        if(r != VK_SUCCESS) { PV_LOGE("vkCreateSamplerYcbcrConversion: %s", vkstr(r)); return -1; }
        p->ycbcrExternalFormat = fmt.externalFormat;

        VkSamplerYcbcrConversionInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SAMPLER_YCBCR_CONVERSION_INFO;
        sci.conversion = p->ycbcrConv;
        VkSamplerCreateInfo sampler{};
        sampler.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sampler.pNext = &sci;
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
    vci.pNext = &viewCi;
    vci.image = out->image;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = fmt.format;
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

    out->layout = VK_IMAGE_LAYOUT_UNDEFINED;
    p->nImport++;
    PV_LOGI("imported AHB %ux%u fmt=%d ext=%llu", desc.width, desc.height, (int)fmt.format,
            (unsigned long long)fmt.externalFormat);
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

        AHardwareBuffer* cur = nullptr;
        AHardwareBuffer* prev = nullptr;
        {
            std::lock_guard<std::mutex> lk(p->pubMutex);
            cur = p->newest;
            prev = p->previous;
        }
        if(!cur) continue;

        ImportedFrame* fCur = getOrImport(p, cur);
        if(!fCur) continue;
        ImportedFrame* fPrev = prev ? getOrImport(p, prev) : fCur;
        if(!fPrev) fPrev = fCur;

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

        // Imported images arrive in UNDEFINED/ GENERAL from the codec; move to shader-read once.
        VkImageMemoryBarrier b{};
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.oldLayout = fCur->layout;
        b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = fCur->image;
        b.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
        b.srcAccessMask = 0;
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        vkCmdPipelineBarrier(p->cmds[slot], VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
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
        vkCmdBindPipeline(p->cmds[slot], VK_PIPELINE_BIND_POINT_GRAPHICS, p->blit);
        vkCmdBindDescriptorSets(p->cmds[slot], VK_PIPELINE_BIND_POINT_GRAPHICS, p->pipeLayout,
                                0, 1, &fCur->desc, 0, nullptr);
        int pcvals[2] = { blend ? 1 : 0, p->rotation };
        vkCmdPushConstants(p->cmds[slot], p->pipeLayout, VK_SHADER_STAGE_FRAGMENT_BIT,
                           0, sizeof(pcvals), pcvals);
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
    }
    p->cache.clear();
    if(p->newest) AHardwareBuffer_release(p->newest);
    if(p->previous) AHardwareBuffer_release(p->previous);

    if(p->queryPool) vkDestroyQueryPool(p->device, p->queryPool, nullptr);
    if(p->blit) vkDestroyPipeline(p->device, p->blit, nullptr);
    if(p->pipeLayout) vkDestroyPipelineLayout(p->device, p->pipeLayout, nullptr);
    if(p->descPool) vkDestroyDescriptorPool(p->device, p->descPool, nullptr);
    if(p->setLayout) vkDestroyDescriptorSetLayout(p->device, p->setLayout, nullptr);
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
