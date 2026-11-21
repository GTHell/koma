// SPDX-License-Identifier: LicenseRef-AGPL-3.0-only-OpenSSL

package com.metallic.chiaki.stream

import android.util.Log
import java.io.File

/**
 * RIFE neural frame interpolation (method 3 of 3), via ncnn + Vulkan on the device GPU.
 *
 * This is the same family of approach PushFlow uses in PushFPS: motion is estimated at reduced
 * resolution by a small CNN and the picture is rebuilt at full resolution, so the cost stays
 * affordable on a phone GPU. Unlike the optical-flow method, a trained network can follow fast
 * motion and non-translational motion (rotation, scale, occlusion) that block matching cannot.
 *
 * Two honest caveats:
 *  - RIFE is interpolation, so like every other method here it needs the NEXT real frame and
 *    therefore costs about one frame of latency. Only extrapolation avoids that, and it can be
 *    wrong until the next real frame corrects it.
 *  - A CNN is far more expensive than the 1.5-4.1 ms optical-flow passes measured on this Adreno
 *    650. Whether it fits a 60 fps budget is an open question this class exists to answer on real
 *    hardware; [lastCostMs] reports the measured figure rather than a guess.
 */
class RifeInterpolator(
    private val context: android.content.Context,
    private val modelDir: File,
    private val gpuIndex: Int = 0
) {
    /** Where the extracted model lives; assets cannot be read by ncnn directly. */
    private val modelRoot: File get() = File(context.filesDir, "rife-models")

    companion object {
        private const val TAG = "RifeInterpolator"

        /** True when the native library exposes RIFE and can see a Vulkan device. */
        val nativeAvailable: Boolean by lazy {
            try {
                // libchiaki-jni.so is only mapped when something touches ChiakiNative; this class
                // does not, so load it explicitly or JNI lookup happens against nothing.
                System.loadLibrary("chiaki-jni")
                nativeGpuCount() > 0
            } catch (t: Throwable) {
                Log.w(TAG, "native RIFE unavailable: ${t.message}")
                false
            }
        }

        /** Companion members mangle to `..._RifeInterpolator_00024Companion_...` in JNI. */
        private external fun nativeGpuCount(): Int

        /**
         * Can ncnn build any Vulkan compute pipeline here? bit0 = a trivial Vulkan layer built,
         * bit1 = the CPU path built. Tells "RIFE's shaders are rejected" apart from "ncnn Vulkan
         * is broken on this driver".
         */
        external fun probeVulkan(): Int
    }

    private external fun nativeCreate(modelDir: String, gpuIndex: Int, wantVulkan: Boolean): Long
    private external fun nativeInterpolate(
        handle: Long,
        a: ByteArray,
        b: ByteArray,
        width: Int,
        height: Int,
        timestep: Float,
        out: ByteArray
    ): Boolean
    private external fun nativeDestroy(handle: Long)


    private var handle: Long = 0L

    /** Measured wall time of the last [interpolate] call, in milliseconds. */
    var lastCostMs: Double = 0.0

    /** True when the engine is running on the GPU; false means it fell back to CPU. */
    var usingVulkan: Boolean = false

    fun open(): Boolean {
        if (handle != 0L) return true
        // ncnn loads from real files, not from inside the APK, so the model has to be extracted
        // once. rife-v4.6 is 10.6 MB; copying it is a one-off and it is reused afterwards.
        val dir = try {
            extractModel()
        } catch (t: Throwable) {
            Log.e(TAG, "could not stage model: ${t.message}")
            null
        }
        if (dir == null) return false
        handle = nativeCreate(dir.absolutePath, gpuIndex, true)
        val ok = handle != 0L
        Log.i(TAG, "open(${dir.name}): ok=$ok")
        return ok
    }

    /** Copy the two model files from assets into filesDir once, and return the directory. */
    private fun extractModel(): File {
        val dir = File(modelRoot, modelDir.name)
        val bin = File(dir, "flownet.bin")
        val param = File(dir, "flownet.param")
        if (bin.length() > 0 && param.length() > 0) return dir
        dir.mkdirs()
        // Copy from the APK's assets. The Gradle asset root is src/main/assets, so the two files
        // land at "<model name>/flownet.*" with no extra prefix.
        val assets = modelDir.name
        for (name in arrayOf("flownet.bin", "flownet.param")) {
            context.assets.open("$assets/$name").use { input ->
                File(dir, name).outputStream().use { output -> input.copyTo(output) }
            }
        }
        Log.i(TAG, "staged model in ${dir.absolutePath} (${bin.length()} + ${param.length()} bytes)")
        return dir
    }

    /**
     * Generate the frame between [a] and [b] at [timestep] (0..1).
     *
     * [a]/[b] are packed RGBA8; [out] is packed RGB8, which is what the native layer expects
     * because RIFE hardcodes 3 channels. All three must outlive the call.
     */
    fun interpolate(a: ByteArray, b: ByteArray, width: Int, height: Int, timestep: Float, out: ByteArray): Boolean {
        if (handle == 0L) return false
        val t0 = System.nanoTime()
        val ok = nativeInterpolate(handle, a, b, width, height, timestep, out)
        lastCostMs = (System.nanoTime() - t0) / 1_000_000.0
        return ok
    }

    fun close() {
        if (handle != 0L) {
            nativeDestroy(handle)
            handle = 0L
        }
    }
}
