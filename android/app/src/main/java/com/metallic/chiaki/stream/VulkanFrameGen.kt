// SPDX-License-Identifier: LicenseRef-AGPL-3.0-only-OpenSSL

package com.metallic.chiaki.stream

import android.util.Log

/**
 * Classical (non-neural) Vulkan compute frame generation.
 *
 * There is no ML runtime in this build: no ncnn, no ONNX, no RIFE/IFNet weights. The pipeline is
 * FSR3-derived optical flow (win-fg shaders, MIT) plus motion-compensated synthesis, dispatched as
 * seven SPIR-V compute shaders targeting Vulkan 1.1 with no subgroup operations, which is what
 * makes it viable on an Adreno 650.
 *
 * This class owns only the native handle; the Kotlin side never touches Vulkan directly.
 */
class VulkanFrameGen(private val width: Int, private val height: Int) {

    companion object {
        private const val TAG = "VulkanFrameGen"

        /** Static description of the pipeline, for logging and the preferences summary. */
        const val PIPELINE_SUMMARY =
            "of3_luma -> of3_downsample -> of3_gm_reduce -> of3_gm_prewarp -> " +
            "of3_flow -> of3_expand -> wfg_synth"

        init {
            // libchiaki-jni is otherwise only mapped when something touches ChiakiNative.
            System.loadLibrary("chiaki-jni")
        }
    }

    private external fun nativeCreate(width: Int, height: Int): Long
    private external fun nativeIsReady(handle: Long): Boolean
    private external fun nativeDestroy(handle: Long)

    private var handle: Long = 0L

    val isReady: Boolean get() = handle != 0L

    /** Build the Vulkan device, pipelines and per-stage images. Returns false if unsupported. */
    fun open(): Boolean {
        if (handle != 0L) return true
        handle = try {
            nativeCreate(width, height)
        } catch (t: Throwable) {
            Log.e(TAG, "nativeCreate threw: ${t.message}")
            0L
        }
        val ok = handle != 0L && nativeIsReady(handle)
        if (ok) {
            Log.i(TAG, "frame gen ready at ${width}x${height}: $PIPELINE_SUMMARY")
        } else {
            Log.w(TAG, "frame gen unavailable; staying on the plain decode path")
        }
        return ok
    }

    fun close() {
        if (handle != 0L) {
            nativeDestroy(handle)
            handle = 0L
        }
    }
}
