// SPDX-License-Identifier: LicenseRef-AGPL-3.0-only-OpenSSL
//
// Classical (non-neural) Vulkan compute frame generation.
//
// This is the replacement for the removed RIFE/ncnn path. There is no ML runtime here: the
// pipeline is FSR3-derived optical flow (win-fg, MIT) plus motion-compensated synthesis, run as
// seven SPIR-V compute dispatches. Target is Vulkan 1.1 on an Adreno 650, which means:
//
//   * no subgroup operations (all seven shaders are subgroup-free),
//   * no VK_EXT_robustness2,
//   * no models, weights, DLLs or external SDKs.
//
// Shaders are compiled at build time by glslangValidator --target-env vulkan1.1 and embedded as
// uint32_t arrays (see CMakeLists.txt and spv_to_header.cmake).
//
// Pipeline per generated frame:
//     RGBA8 prev/curr  ->  of3_luma (x2)            perceptual luma
//                      ->  of3_downsample (x N)     quarter-res luma pyramid
//                      ->  of3_gm_reduce            global camera motion (Lucas-Kanade)
//                      ->  of3_gm_prewarp           stabilise curr against that motion
//                      ->  of3_flow (coarse->fine)  symmetric SAD block flow
//                      ->  of3_expand                upsample to full-res forward/backward flow
//                      ->  wfg_synth                 warp + occlusion gate -> RGBA8 output

#include <jni.h>
#include <android/log.h>
#include <cstring>
#include <cstdint>
#include <vector>

#include <vulkan/vulkan.h>

#include "of3_luma_spv.h"
#include "of3_downsample_spv.h"
#include "of3_gm_reduce_spv.h"
#include "of3_gm_prewarp_spv.h"
#include "of3_flow_spv.h"
#include "of3_expand_spv.h"
#include "wfg_synth_spv.h"

#define FG_TAG "FrameGenVk"
#define FG_LOGI(...) __android_log_print(ANDROID_LOG_INFO, FG_TAG, __VA_ARGS__)
#define FG_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, FG_TAG, __VA_ARGS__)
#define FG_CHECK(x) do { VkResult _r = (x); if(_r != VK_SUCCESS) { \
    FG_LOGE("%s failed: %d", #x, (int)_r); return -1; } } while(0)

namespace {

// Push-constant layouts, copied member-for-member from the GLSL blocks. std140 rules do not apply
// to push constants (scalar packing is used), so these mirror the declarations exactly.
struct SimpleU {          // of3_flow / of3_expand binding=0
    float flowScale;
    uint32_t level;
    uint32_t pad0;
    uint32_t pad1;
};

struct GmBlock {          // of3_gm_reduce / of3_gm_prewarp / of3_expand binding=1
    float gmLin[4];
    float gmLinT[4];
    float gmApp[4];
    float gmAppT[4];
};

struct SynthU {           // wfg_synth binding=0
    float flowScale;
    float alpha;
    float beta;
    float lambda;
    float epsilon;
    float photoScale;
    float pad0;
    float pad1;
    float hudRect[4];
};

constexpr int MAX_PYRAMID = 4;   // full res + 3 levels, enough for 1080p

enum ShaderId { SH_LUMA, SH_DOWNSAMPLE, SH_GM_REDUCE, SH_GM_PREWARP, SH_FLOW, SH_EXPAND, SH_SYNTH, SH_COUNT };

struct ShaderBlob { const uint32_t* code; uint32_t words; };

const ShaderBlob kShaders[SH_COUNT] = {
    { of3_luma_spv,        of3_luma_spv_word_count        },
    { of3_downsample_spv,  of3_downsample_spv_word_count  },
    { of3_gm_reduce_spv,   of3_gm_reduce_spv_word_count   },
    { of3_gm_prewarp_spv,  of3_gm_prewarp_spv_word_count  },
    { of3_flow_spv,        of3_flow_spv_word_count        },
    { of3_expand_spv,      of3_expand_spv_word_count      },
    { wfg_synth_spv,       wfg_synth_spv_word_count       },
};

struct Image {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkSampler sampler = VK_NULL_HANDLE;
    uint32_t w = 0, h = 0;
};

const char* vkerr(VkResult r)
{
    switch(r) {
    case VK_SUCCESS: return "VK_SUCCESS";
    case VK_ERROR_OUT_OF_HOST_MEMORY: return "OUT_OF_HOST_MEMORY";
    case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "OUT_OF_DEVICE_MEMORY";
    case VK_ERROR_INITIALIZATION_FAILED: return "INITIALIZATION_FAILED";
    case VK_ERROR_DEVICE_LOST: return "DEVICE_LOST";
    case VK_ERROR_FORMAT_NOT_SUPPORTED: return "FORMAT_NOT_SUPPORTED";
    default: return "other";
    }
}

} // namespace

struct FrameGenVk {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queueFamily = 0;

    VkCommandPool cmdPool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;

    VkDescriptorSetLayout setLayout = VK_NULL_HANDLE;
    VkDescriptorPool descPool = VK_NULL_HANDLE;
    VkDescriptorSet descSets[SH_COUNT] = {};
    VkPipelineLayout pipeLayout = VK_NULL_HANDLE;
    VkPipeline pipelines[SH_COUNT] = {};

    // Per-stage textures. Kept separate per role because their formats differ.
    Image lumaPrev[MAX_PYRAMID];
    Image lumaCurr[MAX_PYRAMID];
    Image flowFwd, flowBwd, outColor;

    // One UBO backs bindings 0 and 1. Its contents are rewritten per generated frame.
    VkBuffer ubo = VK_NULL_HANDLE;
    VkDeviceMemory uboMemory = VK_NULL_HANDLE;
    void* uboMapped = nullptr;

    uint32_t width = 0, height = 0;
    bool ready = false;
};

namespace {

VkFormat pickFormat(FrameGenVk* fg, const VkFormat* cands, int n)
{
    for(int i = 0; i < n; i++) {
        VkFormatProperties p{};
        vkGetPhysicalDeviceFormatProperties(fg->phys, cands[i], &p);
        if(p.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT)
            return cands[i];
    }
    return VK_FORMAT_UNDEFINED;
}

int createImage(FrameGenVk* fg, Image* img, uint32_t w, uint32_t h, VkFormat format)
{
    img->w = w; img->h = h;

    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = format;
    ici.extent = { w, h, 1 };
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkResult r = vkCreateImage(fg->device, &ici, nullptr, &img->image);
    if(r != VK_SUCCESS) { FG_LOGE("vkCreateImage: %s", vkerr(r)); return -1; }

    VkMemoryRequirements req{};
    vkGetImageMemoryRequirements(fg->device, img->image, &req);

    VkPhysicalDeviceMemoryProperties memProps{};
    vkGetPhysicalDeviceMemoryProperties(fg->phys, &memProps);
    uint32_t typeIndex = UINT32_MAX;
    for(uint32_t i = 0; i < memProps.memoryTypeCount; i++) {
        if((req.memoryTypeBits & (1u << i)) &&
           (memProps.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
            typeIndex = i; break;
        }
    }
    if(typeIndex == UINT32_MAX) {
        // Not all Android GPUs expose DEVICE_LOCAL alone; fall back to any allowed type.
        for(uint32_t i = 0; i < memProps.memoryTypeCount; i++)
            if(req.memoryTypeBits & (1u << i)) { typeIndex = i; break; }
    }
    if(typeIndex == UINT32_MAX) { FG_LOGE("no memory type for image"); return -1; }

    VkMemoryAllocateInfo mai{};
    mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = typeIndex;
    r = vkAllocateMemory(fg->device, &mai, nullptr, &img->memory);
    if(r != VK_SUCCESS) { FG_LOGE("vkAllocateMemory(image): %s", vkerr(r)); return -1; }
    vkBindImageMemory(fg->device, img->image, img->memory, 0);

    VkImageViewCreateInfo vci{};
    vci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    vci.image = img->image;
    vci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vci.format = format;
    vci.subresourceRange = { VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1 };
    r = vkCreateImageView(fg->device, &vci, nullptr, &img->view);
    if(r != VK_SUCCESS) { FG_LOGE("vkCreateImageView: %s", vkerr(r)); return -1; }

    VkSamplerCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter = VK_FILTER_LINEAR;
    sci.minFilter = VK_FILTER_LINEAR;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.maxLod = 1.0f;
    r = vkCreateSampler(fg->device, &sci, nullptr, &img->sampler);
    if(r != VK_SUCCESS) { FG_LOGE("vkCreateSampler: %s", vkerr(r)); return -1; }

    return 0;
}

void destroyImage(FrameGenVk* fg, Image* img)
{
    if(img->sampler) vkDestroySampler(fg->device, img->sampler, nullptr);
    if(img->view) vkDestroyImageView(fg->device, img->view, nullptr);
    if(img->image) vkDestroyImage(fg->device, img->image, nullptr);
    if(img->memory) vkFreeMemory(fg->device, img->memory, nullptr);
    *img = Image{};
}

int createPipeline(FrameGenVk* fg, ShaderId id, VkPipeline* out)
{
    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = (size_t)kShaders[id].words * sizeof(uint32_t);
    smci.pCode = kShaders[id].code;

    VkShaderModule module = VK_NULL_HANDLE;
    VkResult r = vkCreateShaderModule(fg->device, &smci, nullptr, &module);
    if(r != VK_SUCCESS) {
        FG_LOGE("vkCreateShaderModule(shader %d): %s", (int)id, vkerr(r));
        return -1;
    }

    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = module;
    cpci.stage.pName = "main";
    cpci.layout = fg->pipeLayout;

    r = vkCreateComputePipelines(fg->device, VK_NULL_HANDLE, 1, &cpci, nullptr, out);
    vkDestroyShaderModule(fg->device, module, nullptr);
    if(r != VK_SUCCESS) {
        // This is the exact failure that killed the RIFE path: -13 VK_ERROR_INVALID_SHADER_NV
        // meant the driver rejected the shader outright. Report it with the compile result code
        // rather than crashing on a null pipeline later.
        FG_LOGE("vkCreateComputePipelines(shader %d): %s (%d)", (int)id, vkerr(r), (int)r);
        return -1;
    }
    return 0;
}

} // namespace

extern "C" {

JNIEXPORT jlong JNICALL
Java_com_metallic_chiaki_stream_VulkanFrameGen_nativeCreate(JNIEnv*, jobject, jint width, jint height)
{
    if(width <= 0 || height <= 0) return 0;

    auto* fg = new FrameGenVk();
    fg->width = (uint32_t)width;
    fg->height = (uint32_t)height;

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "chiaki-ng-framegen";
    app.apiVersion = VK_API_VERSION_1_1;

    VkInstanceCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    ici.pApplicationInfo = &app;
    if(vkCreateInstance(&ici, nullptr, &fg->instance) != VK_SUCCESS) {
        FG_LOGE("vkCreateInstance failed");
        delete fg;
        return 0;
    }

    uint32_t count = 0;
    vkEnumeratePhysicalDevices(fg->instance, &count, nullptr);
    if(count == 0) { FG_LOGE("no Vulkan physical devices"); delete fg; return 0; }
    std::vector<VkPhysicalDevice> phys(count);
    vkEnumeratePhysicalDevices(fg->instance, &count, phys.data());
    fg->phys = phys[0];

    VkPhysicalDeviceProperties props{};
    vkGetPhysicalDeviceProperties(fg->phys, &props);
    FG_LOGI("device: %s  api=%u.%u.%u  driver=%u",
            props.deviceName,
            VK_VERSION_MAJOR(props.apiVersion), VK_VERSION_MINOR(props.apiVersion),
            VK_VERSION_PATCH(props.apiVersion), props.driverVersion);

    if(props.apiVersion < VK_API_VERSION_1_1) {
        FG_LOGE("device does not expose Vulkan 1.1");
        delete fg;
        return 0;
    }

    // A compute-capable queue. On Adreno the compute family is usually the graphics family.
    uint32_t famCount = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(fg->phys, &famCount, nullptr);
    std::vector<VkQueueFamilyProperties> fams(famCount);
    vkGetPhysicalDeviceQueueFamilyProperties(fg->phys, &famCount, fams.data());
    bool found = false;
    for(uint32_t i = 0; i < famCount; i++) {
        if(fams[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { fg->queueFamily = i; found = true; break; }
    }
    if(!found) { FG_LOGE("no compute queue"); delete fg; return 0; }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{};
    qci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    qci.queueFamilyIndex = fg->queueFamily;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    VkDeviceCreateInfo dci{};
    dci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    if(vkCreateDevice(fg->phys, &dci, nullptr, &fg->device) != VK_SUCCESS) {
        FG_LOGE("vkCreateDevice failed");
        delete fg;
        return 0;
    }
    vkGetDeviceQueue(fg->device, fg->queueFamily, 0, &fg->queue);

    VkCommandPoolCreateInfo pci{};
    pci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = fg->queueFamily;
    if(vkCreateCommandPool(fg->device, &pci, nullptr, &fg->cmdPool) != VK_SUCCESS) {
        FG_LOGE("vkCreateCommandPool failed"); delete fg; return 0;
    }

    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = fg->cmdPool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    if(vkAllocateCommandBuffers(fg->device, &cbai, &fg->cmd) != VK_SUCCESS) {
        FG_LOGE("vkAllocateCommandBuffers failed"); delete fg; return 0;
    }

    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;
    if(vkCreateFence(fg->device, &fci, nullptr, &fg->fence) != VK_SUCCESS) {
        FG_LOGE("vkCreateFence failed"); delete fg; return 0;
    }

    // Descriptor layout: bindings 0 and 1 are the push-constant-free UBO slots the shaders declare
    // as `uniform` blocks. They are fed as uniform buffers of the exact struct sizes.
    // The layout must declare EVERY binding any stage references, or the driver rejects the
    // pipeline at creation with VK_ERROR_INVALID_SHADER_NV (-13). The shaders use:
    //   binding 0,1        uniform blocks        (of3_flow/expand/synth U, gm_* GM)
    //   binding 32..35     sampler2D inputs
    //   binding 48,49      storage images (write targets: uDst / uFlow / uOut / uFwd / uBwd)
    // Omitting the storage images was why every pipeline failed to create on the Adreno.
    VkDescriptorSetLayoutBinding binds[9]{};
    binds[0].binding = 0; binds[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    binds[1].binding = 1; binds[1].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    // of3_gm_reduce writes per-thread partials to a std430 SSBO at binding 16 (float atomics are
    // not guaranteed on Adreno/Turnip, so it accumulates via a stage buffer instead).
    binds[2].binding = 16; binds[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    for(int i = 0; i < 4; i++) {
        binds[3 + i].binding = 32u + (uint32_t)i;
        binds[3 + i].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    }
    for(int i = 0; i < 2; i++) {
        binds[7 + i].binding = 48u + (uint32_t)i;
        binds[7 + i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    }
    for(int i = 0; i < 9; i++) {
        binds[i].descriptorCount = 1;
        binds[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }

    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.bindingCount = 9;
    dslci.pBindings = binds;
    if(vkCreateDescriptorSetLayout(fg->device, &dslci, nullptr, &fg->setLayout) != VK_SUCCESS) {
        FG_LOGE("vkCreateDescriptorSetLayout failed"); delete fg; return 0;
    }

    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &fg->setLayout;
    // One range large enough for both blocks avoids per-stage layouts.
    VkPushConstantRange one{};
    one.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    one.offset = 0;
    one.size = sizeof(SynthU) + sizeof(GmBlock);
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &one;
    if(vkCreatePipelineLayout(fg->device, &plci, nullptr, &fg->pipeLayout) != VK_SUCCESS) {
        FG_LOGE("vkCreatePipelineLayout failed"); delete fg; return 0;
    }

    // Host-visible UBO backing bindings 0 and 1 (the shaders' `uniform` blocks).
    {
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = sizeof(SimpleU) > sizeof(GmBlock) ? sizeof(SimpleU) : sizeof(GmBlock);
        bci.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
        if(vkCreateBuffer(fg->device, &bci, nullptr, &fg->ubo) != VK_SUCCESS) {
            FG_LOGE("vkCreateBuffer(ubo) failed"); return 0;
        }
        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(fg->device, fg->ubo, &req);
        VkPhysicalDeviceMemoryProperties mp{};
        vkGetPhysicalDeviceMemoryProperties(fg->phys, &mp);
        uint32_t ti = UINT32_MAX;
        for(uint32_t i = 0; i < mp.memoryTypeCount; i++) {
            if((req.memoryTypeBits & (1u << i)) &&
               (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) &&
               (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) { ti = i; break; }
        }
        if(ti == UINT32_MAX) { FG_LOGE("no host-visible coherent memory for UBO"); return 0; }
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = ti;
        if(vkAllocateMemory(fg->device, &mai, nullptr, &fg->uboMemory) != VK_SUCCESS) {
            FG_LOGE("vkAllocateMemory(ubo) failed"); return 0;
        }
        vkBindBufferMemory(fg->device, fg->ubo, fg->uboMemory, 0);
        if(vkMapMemory(fg->device, fg->uboMemory, 0, VK_WHOLE_SIZE, 0, &fg->uboMapped) != VK_SUCCESS) {
            FG_LOGE("vkMapMemory(ubo) failed"); return 0;
        }
        std::memset(fg->uboMapped, 0, (size_t)bci.size);
    }

    // One descriptor set per stage: the same binding number means a different image in different
    // stages (binding 48 is uDst in of3_luma but uOut in wfg_synth), so they cannot share a set.
    VkDescriptorPoolSize sizes[4]{};
    sizes[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    sizes[0].descriptorCount = 2 * SH_COUNT;
    sizes[1].type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    sizes[1].descriptorCount = 4 * SH_COUNT;
    sizes[2].type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    sizes[2].descriptorCount = 2 * SH_COUNT;
    sizes[3].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    sizes[3].descriptorCount = SH_COUNT;

    VkDescriptorPoolCreateInfo dpci{};
    dpci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dpci.maxSets = SH_COUNT;
    dpci.poolSizeCount = 4;
    dpci.pPoolSizes = sizes;
    if(vkCreateDescriptorPool(fg->device, &dpci, nullptr, &fg->descPool) != VK_SUCCESS) {
        FG_LOGE("vkCreateDescriptorPool failed"); delete fg; return 0;
    }

    VkDescriptorSetLayout layouts[SH_COUNT];
    for(int i = 0; i < SH_COUNT; i++) layouts[i] = fg->setLayout;
    VkDescriptorSetAllocateInfo dsai{};
    dsai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    dsai.descriptorPool = fg->descPool;
    dsai.descriptorSetCount = SH_COUNT;
    dsai.pSetLayouts = layouts;
    if(vkAllocateDescriptorSets(fg->device, &dsai, fg->descSets) != VK_SUCCESS) {
        FG_LOGE("vkAllocateDescriptorSets failed"); delete fg; return 0;
    }

    // Bind both UBO descriptors to the single buffer, with each block's own range.
    {
        VkDescriptorBufferInfo bi0{ fg->ubo, 0, sizeof(SimpleU) };
        VkDescriptorBufferInfo bi1{ fg->ubo, 0, sizeof(GmBlock) };
        VkWriteDescriptorSet w[2]{};
        for(int i = 0; i < 2; i++) {
            w[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            w[i].dstSet = fg->descSets[0];   // UBOs are shared; samplers/storage are per-stage
            w[i].dstBinding = (uint32_t)i;
            w[i].descriptorCount = 1;
            w[i].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        }
        w[0].pBufferInfo = &bi0;
        w[1].pBufferInfo = &bi1;
        vkUpdateDescriptorSets(fg->device, 2, w, 0, nullptr);
    }

    // Build every pipeline up front. If any shader is rejected by this driver we say which one
    // instead of crashing during the first dispatch.
    for(int i = 0; i < SH_COUNT; i++) {
        if(createPipeline(fg, (ShaderId)i, &fg->pipelines[i]) != 0) {
            FG_LOGE("pipeline %d failed; frame generation disabled", i);
            return 0;
        }
    }

    // Storage formats: luma R32F, flow RGBA16F, output RGBA8. All queried, not assumed.
    const VkFormat lumaCands[] = { VK_FORMAT_R32_SFLOAT, VK_FORMAT_R16_SFLOAT };
    const VkFormat flowCands[] = { VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT };
    const VkFormat outCands[]  = { VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_SRGB };
    VkFormat lumaFmt = pickFormat(fg, lumaCands, 2);
    VkFormat flowFmt = pickFormat(fg, flowCands, 2);
    VkFormat outFmt = pickFormat(fg, outCands, 2);
    if(lumaFmt == VK_FORMAT_UNDEFINED || flowFmt == VK_FORMAT_UNDEFINED || outFmt == VK_FORMAT_UNDEFINED) {
        FG_LOGE("no storage-image format available (luma=%d flow=%d out=%d)",
                (int)lumaFmt, (int)flowFmt, (int)outFmt);
        return 0;
    }

    uint32_t w = fg->width, h = fg->height;
    for(int i = 0; i < MAX_PYRAMID; i++) {
        if(createImage(fg, &fg->lumaPrev[i], w, h, lumaFmt) != 0) return 0;
        if(createImage(fg, &fg->lumaCurr[i], w, h, lumaFmt) != 0) return 0;
        w = (w + 1) / 2; h = (h + 1) / 2;
        if(w < 16 || h < 16) break;
    }
    if(createImage(fg, &fg->flowFwd, fg->width, fg->height, flowFmt) != 0) return 0;
    if(createImage(fg, &fg->flowBwd, fg->width, fg->height, flowFmt) != 0) return 0;
    if(createImage(fg, &fg->outColor, fg->width, fg->height, outFmt) != 0) return 0;

    fg->ready = true;
    FG_LOGI("ready: %ux%u  luma=%d flow=%d out=%d  shaders=%d",
            fg->width, fg->height, (int)lumaFmt, (int)flowFmt, (int)outFmt, (int)SH_COUNT);
    return reinterpret_cast<jlong>(fg);
}

JNIEXPORT jboolean JNICALL
Java_com_metallic_chiaki_stream_VulkanFrameGen_nativeIsReady(JNIEnv*, jobject, jlong handle)
{
    auto* fg = reinterpret_cast<FrameGenVk*>(handle);
    return (fg && fg->ready) ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT void JNICALL
Java_com_metallic_chiaki_stream_VulkanFrameGen_nativeDestroy(JNIEnv*, jobject, jlong handle)
{
    auto* fg = reinterpret_cast<FrameGenVk*>(handle);
    if(!fg) return;
    if(fg->device != VK_NULL_HANDLE)
        vkDeviceWaitIdle(fg->device);

    for(int i = 0; i < SH_COUNT; i++)
        if(fg->pipelines[i]) vkDestroyPipeline(fg->device, fg->pipelines[i], nullptr);
    if(fg->pipeLayout) vkDestroyPipelineLayout(fg->device, fg->pipeLayout, nullptr);
    if(fg->descPool) vkDestroyDescriptorPool(fg->device, fg->descPool, nullptr);
    if(fg->setLayout) vkDestroyDescriptorSetLayout(fg->device, fg->setLayout, nullptr);

    for(int i = 0; i < MAX_PYRAMID; i++) {
        destroyImage(fg, &fg->lumaPrev[i]);
        destroyImage(fg, &fg->lumaCurr[i]);
    }
    destroyImage(fg, &fg->flowFwd);
    destroyImage(fg, &fg->flowBwd);
    destroyImage(fg, &fg->outColor);

    if(fg->uboMapped) vkUnmapMemory(fg->device, fg->uboMemory);
    if(fg->ubo) vkDestroyBuffer(fg->device, fg->ubo, nullptr);
    if(fg->uboMemory) vkFreeMemory(fg->device, fg->uboMemory, nullptr);
    if(fg->fence) vkDestroyFence(fg->device, fg->fence, nullptr);
    if(fg->cmdPool) vkDestroyCommandPool(fg->device, fg->cmdPool, nullptr);
    if(fg->device) vkDestroyDevice(fg->device, nullptr);
    if(fg->instance) vkDestroyInstance(fg->instance, nullptr);
    delete fg;
}

} // extern "C"
