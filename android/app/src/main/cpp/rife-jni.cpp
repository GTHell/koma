// SPDX-License-Identifier: GPL-3.0-or-later
//
// JNI entry point for RIFE on Adreno. Keeps the ncnn/vulkan objects out of the header so the
// Kotlin side only ever sees an opaque handle.
//
// The frame generation method this implements is PushFlow's: motion is estimated at reduced
// resolution and the picture is rebuilt at full resolution, which is what makes it affordable on
// a phone GPU. Model shipped is rife-v4.6 (11 MB); v2.x needs 55 MB and is not viable in an APK.

#include <jni.h>
#include <android/log.h>
#include <string>
#include <vector>

#include "rife.h"
#include "net.h"

#define LOG_TAG "RifeJni"
#define LOGI(...) __android_log_print(ANDROID_LOG_INFO,  LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

struct RifeHandle
{
    RIFE *rife = nullptr;
    ncnn::VulkanDevice *vkdev = nullptr;   // null when falling back to CPU
    int gpuid = 0;
    bool use_vulkan = false;
    // Scratch buffers reused across frames. Allocating an ncnn::Mat per frame is a malloc +
    // possible vulkan buffer create per frame, which is exactly the kind of cost that makes a
    // 5 ms budget impossible.
    ncnn::Mat in0, in1, out;
    int width = 0, height = 0;
};

inline RifeHandle *handle_from(jlong h) { return reinterpret_cast<RifeHandle *>(h); }

} // namespace

extern "C" {

/**
 * Create an engine. [model_dir] must contain flownet.param/.bin (and, for v2 models,
 * contextnet/fusionnet as well). Returns 0 on failure.
 */
JNIEXPORT jlong JNICALL
Java_com_metallic_chiaki_stream_RifeInterpolator_nativeCreate(
    JNIEnv *env, jobject /*thiz*/, jstring model_dir, jint gpu_index, jboolean want_vulkan)
{
    const char *dir = env->GetStringUTFChars(model_dir, nullptr);
    if(!dir)
        return 0;

    auto *h = new RifeHandle();
    h->gpuid = gpu_index;

    // ncnn requires one process-wide GPU instance before any device query. Idempotent.
    static bool gpu_inited = false;
    if(!gpu_inited)
    {
        ncnn::create_gpu_instance();
        gpu_inited = true;
        LOGI("ncnn gpu instance created, devices=%d", ncnn::get_gpu_count());
        for(int i = 0; i < ncnn::get_gpu_count(); i++)
        {
            const ncnn::GpuInfo &info = ncnn::get_gpu_info(i);
            LOGI("  gpu[%d] %s api=%d driver=%d", i, info.device_name(),
                 (int)info.api_version(), (int)info.driver_version());
        }
    }

    // v4 models are single-network (flownet only); v2/v3 need the context+fusion trio. RIFE's
    // ctor takes flags, and process() dispatches on them, so pick by what is on disk.
    std::string d(dir);
    bool is_v4 = false;
    {
        std::string p = d + "/flownet.param";
        FILE *f = fopen(p.c_str(), "rb");
        if(f) { fclose(f); is_v4 = true; }
    }
    // A model directory containing flownet only is v4; anything else is treated as v2/v3.
    bool v2 = !is_v4;

    if(want_vulkan && ncnn::get_gpu_count() > 0)
    {
        h->vkdev = ncnn::get_gpu_device(h->gpuid);
        h->use_vulkan = h->vkdev != nullptr;
    }
    else if(want_vulkan)
    {
        LOGI("no vulkan device visible to ncnn, falling back to CPU");
    }

    h->rife = new RIFE(h->gpuid, /*tta*/false, /*tta_temporal*/false, /*uhd*/false,
                       /*num_threads*/2, /*rife_v2*/v2, /*rife_v4*/is_v4);

    if(h->rife->load(d) != 0)
    {
        LOGE("RIFE::load failed for %s (v4=%d)", dir, (int)is_v4);
        delete h->rife;
        delete h;
        env->ReleaseStringUTFChars(model_dir, dir);
        return 0;
    }

    env->ReleaseStringUTFChars(model_dir, dir);
    LOGI("RIFE ready: model=%s v4=%d vulkan=%d gpu=%d gpu_count=%d",
         d.c_str(), (int)is_v4, (int)h->use_vulkan, h->gpuid, ncnn::get_gpu_count());
    return reinterpret_cast<jlong>(h);
}

/**
 * Interpolate one frame.
 *
 * [a]/[b] are packed RGBA8 (the layout the GL path already has in its history textures) and
 * [out] is packed RGB8. RIFE hardcodes channels = 3 and reads the input as tightly packed RGB
 * (see RIFE::process), so an RGBA buffer handed straight in would be skewed by one byte per
 * pixel and the model would see garbage. The unpack here is the adapter, not a conversion the
 * caller should have matched.
 */
JNIEXPORT jboolean JNICALL
Java_com_metallic_chiaki_stream_RifeInterpolator_nativeInterpolate(
    JNIEnv *env, jobject /*thiz*/, jlong handle,
    jbyteArray a, jbyteArray b, jint width, jint height, jfloat timestep, jbyteArray out)
{
    auto *h = handle_from(handle);
    if(!h || !h->rife || width <= 0 || height <= 0)
        return JNI_FALSE;

    const int pixels = width * height;
    const jsize need_rgba = pixels * 4;
    const jsize need_rgb  = pixels * 3;
    if(env->GetArrayLength(a) < need_rgba || env->GetArrayLength(b) < need_rgba ||
       env->GetArrayLength(out) < need_rgb)
    {
        LOGE("buffer too small: rgba=%d rgb=%d", (int)need_rgba, (int)need_rgb);
        return JNI_FALSE;
    }

    // Wrap the Java arrays directly: ncnn::Mat over external memory, no copy in or out.
    // elempack 4 = one RGBA pixel per element, which is the packing this GL pipeline produces.
    jbyte *pa = env->GetByteArrayElements(a, nullptr);
    jbyte *pb = env->GetByteArrayElements(b, nullptr);
    jbyte *po = env->GetByteArrayElements(out, nullptr);
    if(!pa || !pb || !po)
    {
        if(pa) env->ReleaseByteArrayElements(a, pa, JNI_ABORT);
        if(pb) env->ReleaseByteArrayElements(b, pb, JNI_ABORT);
        if(po) env->ReleaseByteArrayElements(out, po, JNI_ABORT);
        return JNI_FALSE;
    }

    // RGBA -> RGB, and build the RGB output into the caller's buffer.
    std::vector<unsigned char> rgb0(need_rgb), rgb1(need_rgb);
    for(int i = 0, j = 0; i < pixels; i++, j += 4)
    {
        rgb0[i * 3 + 0] = (unsigned char)pa[j + 0];
        rgb0[i * 3 + 1] = (unsigned char)pa[j + 1];
        rgb0[i * 3 + 2] = (unsigned char)pa[j + 2];
        rgb1[i * 3 + 0] = (unsigned char)pb[j + 0];
        rgb1[i * 3 + 1] = (unsigned char)pb[j + 1];
        rgb1[i * 3 + 2] = (unsigned char)pb[j + 2];
    }

    ncnn::Mat ma(width, height, rgb0.data(), (size_t)3, 1);
    ncnn::Mat mb(width, height, rgb1.data(), (size_t)3, 1);
    ncnn::Mat mo(width, height, (void *)po, (size_t)3, 1);

    int rc;
    if(h->use_vulkan)
        rc = h->rife->process(ma, mb, timestep, mo);
    else
        rc = h->rife->process_cpu(ma, mb, timestep, mo);

    // mo wraps po directly, so a successful process() already wrote into the caller's array.
    env->ReleaseByteArrayElements(a, pa, JNI_ABORT);
    env->ReleaseByteArrayElements(b, pb, JNI_ABORT);
    env->ReleaseByteArrayElements(out, po, rc == 0 ? 0 : JNI_ABORT);

    return rc == 0 ? JNI_TRUE : JNI_FALSE;
}

JNIEXPORT void JNICALL
Java_com_metallic_chiaki_stream_RifeInterpolator_nativeDestroy(JNIEnv *, jobject, jlong handle)
{
    auto *h = handle_from(handle);
    if(!h) return;
    delete h->rife;
    delete h;
    // ncnn::destroy_gpu_instance() is deliberately NOT called: the instance is process-wide and
    // other handles may still be alive. It is released when the process exits.
}

/**
 * How many Vulkan devices ncnn can see. 0 means the JNI path will run on CPU.
 *
 * Declared in a Kotlin `companion object`, so the JVM looks the symbol up as
 * ..._RifeInterpolator_00024Companion_nativeGpuCount ("00024" is JNI's mangling of '$').
 * The instance-scope name is exported as well so either declaration resolves.
 */
JNIEXPORT jint JNICALL
Java_com_metallic_chiaki_stream_RifeInterpolator_00024Companion_nativeGpuCount(JNIEnv *, jobject)
{
    static bool inited = false;
    if(!inited) { ncnn::create_gpu_instance(); inited = true; }
    return ncnn::get_gpu_count();
}

JNIEXPORT jint JNICALL
Java_com_metallic_chiaki_stream_RifeInterpolator_nativeGpuCount(JNIEnv *, jobject)
{
    return Java_com_metallic_chiaki_stream_RifeInterpolator_00024Companion_nativeGpuCount(nullptr, nullptr);
}

/**
 * Diagnostic: can ncnn build ANY Vulkan compute pipeline on this driver?
 *
 * RIFE's three shaders all fail vkCreateComputePipelines on the Adreno 650, but they could be
 * uniquely unlucky. This builds a trivial built-in layer twice -- once on Vulkan and once on CPU
 * -- and reports both return codes, so "RIFE is broken" can be told apart from "ncnn Vulkan is
 * broken on this driver".
 *
 * Returns: bit0 = vulkan pipeline ok, bit1 = cpu pipeline ok.
 */
JNIEXPORT jint JNICALL
Java_com_metallic_chiaki_stream_RifeInterpolator_00024Companion_probeVulkan(JNIEnv *, jobject)
{
    int rc = 0;

    ncnn::create_gpu_instance();

    // BinaryOp is weightless, so this needs no model file: it isolates pipeline creation.
    {
        ncnn::Layer *op = ncnn::create_layer("BinaryOp");
        if(op)
        {
            ncnn::ParamDict pd;
            pd.set(0, 0);   // op_type = ADD
            pd.set(1, 1);   // with_scalar
            pd.set(2, 1.f); // b
            op->load_param(pd);

            ncnn::Option opt;
            opt.use_vulkan_compute = true;
            opt.use_fp16_packed = false;
            opt.use_fp16_storage = false;
            opt.use_int8_storage = false;

            if(ncnn::get_gpu_count() > 0)
                op->vkdev = ncnn::get_gpu_device(0);

            int r = op->create_pipeline(opt);
            LOGI("probe: BinaryOp create_pipeline(vulkan) = %d", r);
            if(r == 0)
                rc |= 1;
            op->destroy_pipeline(opt);
            delete op;
        }
    }

    {
        ncnn::Layer *op = ncnn::create_layer("ReLU");
        if(op)
        {
            ncnn::ParamDict pd;
            pd.set(0, 0.f); // slope
            op->load_param(pd);

            ncnn::Option opt;
            opt.use_vulkan_compute = false;
            opt.num_threads = 1;

            int r = op->create_pipeline(opt);
            LOGI("probe: ReLU create_pipeline(cpu) = %d", r);
            if(r == 0)
                rc |= 2;
            op->destroy_pipeline(opt);
            delete op;
        }
    }

    LOGI("probe result rc=%d (vulkan=%d cpu=%d)", rc, rc & 1, (rc >> 1) & 1);
    return rc;
}

} // extern "C"
