// SPDX-License-Identifier: LicenseRef-AGPL-3.0-only-OpenSSL

package com.metallic.chiaki.stream

import android.graphics.ImageFormat
import android.hardware.HardwareBuffer
import android.media.Image
import android.media.ImageReader
import android.os.Build
import android.util.Log
import android.view.Surface
import android.view.SurfaceHolder
import java.util.concurrent.atomic.AtomicBoolean

/**
 * Milestone 1 zero-copy Vulkan present path.
 *
 * Replaces the GLES interpose (GLSurfaceView + SurfaceTexture + samplerExternalOES) with a pure
 * Vulkan 1.1 pipeline:
 *
 *   AMediaCodec -> Surface(ImageReader, PRIVATE, USAGE_GPU_SAMPLED_IMAGE)
 *               -> AHardwareBuffer (never locked)
 *               -> VkImage (VK_ANDROID_external_memory_android_hardware_buffer)
 *               -> YCbCr sampler, native
 *               -> swapchain
 *
 * Pixels are never touched by the CPU: no AHardwareBuffer_lock, no glReadPixels, no memcpy.
 * Decode and presentation run on separate threads joined only by an atomic newest-frame handle,
 * so the decoder never waits on a present and a present never waits on a decode.
 *
 * API 26+ only (AHardwareBuffer + the Vulkan AHB import). Callers must fall back to the plain
 * SurfaceView path below that.
 */
class VkPresenter(private val width: Int, private val height: Int, private val fgMode: Int = 0,
    private val tuningSharp: Int = 300,
    private val tuningChase: Int = 1,
    private val tuningGridlock: Int = 0) {

    companion object {
        private const val TAG = "VkPresenter"

        /** True when this device can run the zero-copy Vulkan path at all. */
        val supported: Boolean
            get() = Build.VERSION.SDK_INT >= Build.VERSION_CODES.O &&
                    nativeSupported()

        init {
            System.loadLibrary("chiaki-jni")
        }

        @JvmStatic
        private external fun nativeSupported(): Boolean

        /**
         * One-shot diagnostic for the Adreno hardware motion estimator. Resolves
         * glTexEstimateMotionQCOM / glExtrapolateTex2DQCOM through a private surfaceless GLES
         * context and runs a known-shift self test. Returns a bitmask:
         * 1=context, 2=ME call resolved, 4=field read, 8=vector matched the known shift,
         * 16=extrapolate resolved, 32=extrapolate produced an image.
         * Safe to call while streaming: it owns its own context and touches no stream state.
         */
        external fun nativeHwMotionProbe(): Int

        /**
         * 0 = AHB ImageReader source (zero-copy; broken on UBWC-decoding drivers), 1 = decoder
         * buffer-source (one CPU copy of the linear frame into a Vulkan-owned image). Matches
         * the native debug.pv.src prop, default 1 on this device.
         */
        @JvmStatic
        private external fun nativeSourceMode(): Int
    }

    private external fun nativeCreate(surface: Surface): Long
    private external fun nativeSetFgMode(handle: Long, mode: Int)
    private external fun nativeSetTuning(handle: Long, sharp: Int, chase: Int, gridlock: Int)
    private external fun nativePublish(handle: Long, buffer: HardwareBuffer)
    private external fun nativeGpuUs(handle: Long): Double
    private external fun nativeStats(handle: Long): LongArray
    private external fun nativeDestroy(handle: Long)

    private var handle: Long = 0L
    private var reader: ImageReader? = null
    private val publishing = AtomicBoolean(false)
    private val DEBUG_ONCE = AtomicBoolean(true)

    /** Native presenter handle, for the session's decoder buffer-source wiring. */
    val rawHandle: Long get() = handle

    /** Measured GPU command-buffer time of the last presented frame, in microseconds. */
    val lastGpuUs: Double get() = if (handle != 0L) nativeGpuUs(handle) else 0.0

    /** [presented, blended, imported] counts since creation. */
    fun stats(): LongArray = if (handle != 0L) nativeStats(handle) else longArrayOf(0, 0, 0)

    /**
     * Build the swapchain and start the render thread on [holder]'s surface.
     *
     * AHB source mode returns the ImageReader's producer Surface for the decoder to render
     * into. Buffer-source mode returns null: the decoder then hands its linear ByteBuffer
     * frames straight to the presenter, which copies them into Vulkan-owned NV12 images.
     */
    fun open(holder: SurfaceHolder): Surface? {
        if (!supported) {
            Log.w(TAG, "unsupported on API ${Build.VERSION.SDK_INT}")
            return null
        }
        if (handle != 0L) return reader?.surface

        val bufferSource = nativeSourceMode() != 0
        var ir: ImageReader? = null
        if (bufferSource) {
            Log.i(TAG, "decoder buffer-source mode: linear frame copies into Vulkan-owned NV12")
        } else {
        // YUV_420_888, not PRIVATE.
        //
        // PRIVATE hands over an opaque vendor format (0x7fa30c06 = QCOM VENUS UBWC NV12), and the
        // UBWC bytes are meaningless to every linear read: the driver's Vulkan YCbCr sampler
        // mis-addressed the compressed chroma (smooth magenta->green hue ramp), and a concrete
        // 2-plane import read uniform garbage instead of chroma. Kept reachable via
        // `adb shell setprop debug.pv.src 0` for devices whose decoders emit linear buffers.
        // USAGE_GPU_SAMPLED_IMAGE is required, not cosmetic: without it a CPU-only buffer cannot
        // be imported as a VK_ANDROID_external_memory_android_hardware_buffer sampled image.
        // The 5-arg overload is API 29+.
        ir = if (Build.VERSION.SDK_INT >= 29)
            ImageReader.newInstance(width, height, ImageFormat.YUV_420_888, 4,
                    HardwareBuffer.USAGE_GPU_SAMPLED_IMAGE or HardwareBuffer.USAGE_CPU_READ_OFTEN)
        else
            ImageReader.newInstance(width, height, ImageFormat.YUV_420_888, 4)
        ir.setOnImageAvailableListener({ r ->
            // Runs on the supplied handler thread. Acquire, hand the hardware buffer to Vulkan,
            // close immediately: the native side takes its own reference.
            val image: Image? = try { r.acquireLatestImage() } catch (t: Throwable) {
                Log.w(TAG, "acquireLatestImage: ${t.message}"); null
            }
            if (image != null) {
                try {
                    // image.hardwareBuffer is nullable on some builds; skip rather than crash.
                    val hb = image.hardwareBuffer
                    if (handle != 0L && hb != null) nativePublish(handle, hb)
                } catch (t: Throwable) {
                    Log.w(TAG, "publish failed: ${t.message}")
                } finally {
                    image.close()
                }
            }
        }, null)
        }

        val nativeHandle = nativeCreate(holder.surface)
        if (nativeHandle == 0L) {
            Log.e(TAG, "nativeCreate failed")
            ir?.close()
            return null
        }
        handle = nativeHandle
        // The app's frame-gen setting drives the presenter (0 = off, 1 = extrapolation);
        // debug.pv.fg stays as a runtime override on top for bring-up.
        nativeSetFgMode(handle, fgMode)
        nativeSetTuning(handle, tuningSharp, tuningChase, tuningGridlock)
        reader = ir
        Log.i(TAG, "opened ${width}x${height}" + if (bufferSource) ", buffer-source" else ", producer surface ready")
        return if (bufferSource) null else ir!!.surface
    }

    fun close() {
        if (handle != 0L) {
            nativeDestroy(handle)
            handle = 0L
        }
        reader?.close()
        reader = null
    }

    /** One-line summary for logcat: the Milestone 1 acceptance numbers. */
    fun logStats() {
        val s = stats()
        Log.i(TAG, "presented=${s[0]} blended=${s[1]} imported=${s[2]} " +
                "gpu=%.3f ms".format(lastGpuUs / 1000.0))
    }
}
