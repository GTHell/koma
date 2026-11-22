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
class VkPresenter(private val width: Int, private val height: Int) {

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
    }

    private external fun nativeCreate(surface: Surface): Long
    private external fun nativePublish(handle: Long, buffer: HardwareBuffer)
    private external fun nativeGpuUs(handle: Long): Double
    private external fun nativeStats(handle: Long): LongArray
    private external fun nativeDestroy(handle: Long)

    private var handle: Long = 0L
    private var reader: ImageReader? = null
    private val publishing = AtomicBoolean(false)

    /** Measured GPU command-buffer time of the last presented frame, in microseconds. */
    val lastGpuUs: Double get() = if (handle != 0L) nativeGpuUs(handle) else 0.0

    /** [presented, blended, imported] counts since creation. */
    fun stats(): LongArray = if (handle != 0L) nativeStats(handle) else longArrayOf(0, 0, 0)

    /**
     * Build the swapchain and start the render thread on [holder]'s surface.
     *
     * The returned Surface is what AMediaCodec must be configured with: it is the producer end of
     * the ImageReader, so decoded frames land in a HardwareBuffer that we import into Vulkan.
     */
    fun open(holder: SurfaceHolder): Surface? {
        if (!supported) {
            Log.w(TAG, "unsupported on API ${Build.VERSION.SDK_INT}")
            return null
        }
        if (handle != 0L) return reader?.surface

        // 4 buffers is enough for the decoder to run ahead by one frame without stalling, while
        // keeping the pool small so a stale frame cannot sit in the queue.
        val ir = ImageReader.newInstance(width, height, ImageFormat.PRIVATE, 4)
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

        val nativeHandle = nativeCreate(holder.surface)
        if (nativeHandle == 0L) {
            Log.e(TAG, "nativeCreate failed")
            ir.close()
            return null
        }
        handle = nativeHandle
        reader = ir
        Log.i(TAG, "opened ${width}x${height}, producer surface ready")
        return ir.surface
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
