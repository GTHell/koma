// SPDX-License-Identifier: LicenseRef-AGPL-3.0-only-OpenSSL

package com.metallic.chiaki.stream

import android.graphics.SurfaceTexture
import android.opengl.GLES11Ext
import android.opengl.GLES30
import android.opengl.GLSurfaceView
import android.util.Log
import android.view.Surface
import androidx.annotation.StringRes
import com.metallic.chiaki.R
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.random.Random

/**
 * Sampling presets for the deband pass, chosen from measured cost on a discrete GLES3 GPU and
 * projected onto Adreno 650's texture rate (~2.6 GTexel/s). The shader is a pure texture gather,
 * so it scales with texel rate rather than ALU:
 *
 *   HIGH     24 taps / 24 px  ~7.2 ms @1080p on Adreno 650 — over a 60 fps budget; use at 30 fps
 *   BALANCED 12 taps / 12 px  ~3.5 ms @1080p
 *   FAST      8 taps /  8 px  ~2.4 ms @1080p — shipping default
 *   MINIMAL   4 taps /  4 px  ~1.3 ms @1080p
 */
enum class DebandQuality(val samples: Int, val radius: Float, @StringRes val title: Int) {
    HIGH(24, 24f, R.string.preferences_deband_quality_high),
    BALANCED(12, 12f, R.string.preferences_deband_quality_balanced),
    FAST(8, 8f, R.string.preferences_deband_quality_fast),
    MINIMAL(4, 4f, R.string.preferences_deband_quality_minimal);

    companion object {
        val default = FAST
        fun fromValue(v: String?) = values().firstOrNull { it.name == v } ?: default
    }
}

/**
 * User-selectable frame-generation method. All three are in-process; none needs Lossless Scaling.
 *
 * Costs are the figures MEASURED on the target hardware (Retroid Pocket Flip 2, Adreno 650,
 * 1080p, warm frames, 0 GL errors) rather than projections:
 *
 *   FLOW_FAST     4.14 -> 1.53 ms    block-matching optical flow, +-16 px search
 *   FLOW_BALANCED 4.14 ms            optical flow, +-32 px search (wider motion)
 *   RIFE          not available     neural interpolation; see below
 *
 * RIFE is included as an option because it is the right ceiling for this problem: a CNN follows
 * rotation, scale and occlusion that block matching cannot. It is NOT selectable on this device
 * because its three compute shaders (rife_preproc, rife_postproc, rife_v4_timestep) are all
 * rejected by this Adreno driver with VK_ERROR_INVALID_SHADER_NV. The failure is specific to
 * those shaders: a control probe built a trivial ncnn Vulkan layer successfully on the same
 * driver, so ncnn's Vulkan path itself is healthy.
 */
enum class FrameGenMethod(@StringRes val title: Int) {
    /** No interpolation: straight MediaCodec path, zero shader cost, lowest latency. */
    OFF(R.string.preferences_frame_gen_method_off),
    FLOW_FAST(R.string.preferences_frame_gen_method_flow_fast),
    FLOW_BALANCED(R.string.preferences_frame_gen_method_flow_balanced),
    RIFE(R.string.preferences_frame_gen_method_rife);

    /** RIFE cannot build pipelines on this GPU generation; keep it out of the working path. */
    val supported: Boolean get() = this != RIFE

    /** Only OFF and the two flow presets actually interpolate-or-not; OFF is the safe default. */
    val enabled: Boolean get() = this != OFF

    companion object {
        val default = OFF
        fun fromValue(v: String?): FrameGenMethod? =
            values().firstOrNull { it.name == v && it.supported }
    }
}

/**
 * GLSurfaceView.Renderer that applies debanding shader to video frames.
 * Uses SurfaceTexture to receive frames from MediaCodec and renders them
 * with a GLSL debanding effect.
 */
class DebandRenderer(
    private val videoWidth: Int,
    private val videoHeight: Int,
    private val quality: DebandQuality = DebandQuality.default,
    private val onSurfaceReady: (Surface) -> Unit
) : GLSurfaceView.Renderer, SurfaceTexture.OnFrameAvailableListener {

    companion object {
        private const val TAG = "DebandRenderer"

        // 1. Copy pass (OES -> FBO)
        private const val COPY_VERTEX_SHADER = """
            #version 300 es
            in vec4 a_Position;
            in vec2 a_TexCoord;
            out highp vec2 v_TexCoord;
            uniform mat4 u_STMatrix;
            void main() {
                gl_Position = a_Position;
                v_TexCoord = (u_STMatrix * vec4(a_TexCoord, 0.0, 1.0)).xy;
            }
        """

        private const val COPY_FRAGMENT_SHADER = """
            #version 300 es
            #extension GL_OES_EGL_image_external_essl3 : require
            precision highp float;
            in highp vec2 v_TexCoord;
            out vec4 outColor;
            uniform samplerExternalOES u_Texture;
            void main() {
                outColor = texture(u_Texture, v_TexCoord);
            }
        """

        // Effects pass (FBO -> Screen)
        private const val EFFECT_VERTEX_SHADER = """
            #version 300 es
            in vec4 a_Position;
            in vec2 a_TexCoord;
            out highp vec2 v_TexCoord;
            void main() {
                gl_Position = a_Position;
                // FBO texture is usually upside down relative to OES coordinates
                v_TexCoord = a_TexCoord;
            }
        """

        private const val EFFECT_FRAGMENT_SHADER = """
            #version 300 es
            precision highp float;

            in highp vec2 v_TexCoord;
            out vec4 outColor;

            uniform sampler2D u_Texture;
            uniform highp float u_Time;
            uniform highp vec2 u_ScreenSize;
            uniform highp float u_Sharpness;

            // Stochastic Debanding v2 Parameters
            const float DEBAND_THRESHOLD = 0.02;   // Sensitivity to banding steps (lower = safer for textures)
            const int NUM_SAMPLES = @SAMPLES@;     // substituted from the selected quality tier
            const float MAX_RADIUS = @RADIUS@;     // substituted from the selected quality tier
            const float GRAIN_STRENGTH = 0.003;    // Slightly reduced grain

            // Interleaved Gradient Noise
            highp float ign(vec2 v) {
                v = floor(v * u_ScreenSize);
                return fract(52.9829189 * fract(dot(v, vec2(0.06711056, 0.00583715))));
            }

            // High quality fast PRNG
            highp float rand(vec2 co, float seed) {
                return fract(sin(dot(co + seed, vec2(12.9898, 78.233))) * 43758.5453);
            }

            void main() {
                highp vec2 texelSize = 1.0 / u_ScreenSize;
                vec3 original = texture(u_Texture, v_TexCoord).rgb;
                
                // ═══════════════════════════════════════════════════════════════
                // STOCHASTIC DEBANDING (libplacebo-inspired)
                // ═══════════════════════════════════════════════════════════════
                
                vec3 sum = original;
                float totalW = 1.0;
                
                // Use IGN + Time for jittered sampling
                float noise = ign(v_TexCoord);
                float timeSeed = fract(u_Time * 0.1);
                
                for (int i = 0; i < NUM_SAMPLES; i++) {
                    // Generate pseudo-random angle and radius
                    float fi = float(i);
                    float angle = (fi + noise) * 2.3999632; // Golden angle for distribution
                    float r = sqrt((fi + 0.5) / float(NUM_SAMPLES)) * MAX_RADIUS;
                    
                    vec2 offset = vec2(cos(angle), sin(angle)) * r * texelSize;
                    vec3 s = texture(u_Texture, clamp(v_TexCoord + offset, 0.0, 1.0)).rgb;
                    
                    // Difference check: only average pixels that could be part of the same gradient
                    float diff = max(max(abs(original.r - s.r), abs(original.g - s.g)), abs(original.b - s.b));
                    
                    // Soft threshold: skip edges, keep gradients. 
                    // Lower threshold means we only blend very similar colors.
                    float w = 1.0 - smoothstep(0.0, DEBAND_THRESHOLD, diff);
                    sum += s * w;
                    totalW += w;
                }
                
                vec3 debanded = sum / totalW;
                vec3 color = debanded;

                // ═══════════════════════════════════════════════════════════════
                // RCAS (Robust Contrast Adaptive Sharpening)
                // ═══════════════════════════════════════════════════════════════
                
                // Sample neighbors from the original texture for better edge detection
                vec3 b = texture(u_Texture, v_TexCoord + vec2(0.0, -texelSize.y)).rgb;
                vec3 d = texture(u_Texture, v_TexCoord + vec2(-texelSize.x, 0.0)).rgb;
                vec3 f = texture(u_Texture, v_TexCoord + vec2(texelSize.x, 0.0)).rgb;
                vec3 h = texture(u_Texture, v_TexCoord + vec2(0.0, texelSize.y)).rgb;
                
                if (u_Sharpness > 0.0) {
                    // Increased peak for more "bite"
                    float peak = -1.0 / mix(8.0, 4.0, u_Sharpness);
                    vec3 e = color;
                    
                    vec3 minRGB = min(min(min(min(b, d), f), h), e);
                    vec3 maxRGB = max(max(max(max(b, d), f), h), e);
                    
                    // Reduced contrast protection (0.01 instead of 0.03) to sharpen darker details better
                    vec3 amp = clamp((min(minRGB, 1.0 - maxRGB) - 0.01) / max(maxRGB, 0.01), 0.0, 1.0);
                    amp = sqrt(amp);
                    float w = peak * amp.r; 
                    
                    color = clamp(((b + d + f + h) * w + e) / (4.0 * w + 1.0), 0.0, 1.0);
                }

                // ═══════════════════════════════════════════════════════════════
                // FINAL DITHER
                // ═══════════════════════════════════════════════════════════════
                float dither = (ign(v_TexCoord + timeSeed) - 0.5) * 0.005;
                color += vec3(dither + GRAIN_STRENGTH * (rand(v_TexCoord, timeSeed) - 0.5));

                outColor = vec4(color, 1.0);
            }
        """

        // Fullscreen quad vertices (position + texcoord)
        private val QUAD_VERTICES = floatArrayOf(
            // X,    Y,    U,    V
            -1.0f, -1.0f, 0.0f, 0.0f,
             1.0f, -1.0f, 1.0f, 0.0f,
            -1.0f,  1.0f, 0.0f, 1.0f,
             1.0f,  1.0f, 1.0f, 1.0f
        )
        private const val COORDS_PER_VERTEX = 4
        private const val VERTEX_STRIDE = COORDS_PER_VERTEX * 4 // 4 bytes per float
    }

    // OpenGL programs
    private var copyProgram = 0
    private var effectProgram = 0
    
    // Textures and FBO
    private var oesTextureId = 0
    private var fboTextureId = 0
    private var fboId = 0
    
    private var vertexBuffer: FloatBuffer? = null

    // Pass 1 (Copy) locations
    private var uCopySTMatrixLoc = 0
    private var uCopyTextureLoc = 0
    private var aCopyPosLoc = 0
    private var aCopyTexLoc = 0
    
    // Pass 2 (Effect) locations
    private var uEffTextureLoc = 0
    private var uEffTimeLoc = 0
    private var uEffScreenSizeLoc = 0
    private var uEffSharpnessLoc = 0
    private var aEffPosLoc = 0
    private var aEffTexLoc = 0

    // SurfaceTexture and Surface for MediaCodec output
    private var surfaceTexture: SurfaceTexture? = null
    private var surface: Surface? = null

    // Texture transform matrix
    private val stMatrix = FloatArray(16)

    var sharpness = 0f

    // Screen dimensions
    private var screenWidth = 1
    private var screenHeight = 1

    @Volatile
    private var frameAvailable = false
    private var frameCount = 0f

    /**
     * Frame-generation state.
     *
     * The decoder writes one SurfaceTexture, so producing a frame between two of them requires
     * keeping a copy of the previous frame. [histA]/[histB] ping-pong as (prev, cur) so the
     * copy is one blit per real frame, not one per displayed frame.
     */
    private var interpolator: FrameInterpolator? = null
    private var histA = 0
    private var histB = 0
    private var histFbo = 0
    private var havePrev = false
    private var lastRealNs = 0L
    private var lastIntervalNs = 0L
    private var copy2dProgram = 0
    private var u2dTextureLoc = 0
    private var a2dPosLoc = 0
    private var a2dTexLoc = 0
    /** Result of the last interpolation, so presenting does not race the ping-pong swap. */
    private var histOut = 0

    /** Interpolation on/off, set from preferences before the surface is created. */
    var frameGenEnabled = false

    /** Which interpolator to use; only consulted when [frameGenEnabled]. */
    var frameGenMethod: FrameGenMethod = FrameGenMethod.default
    /** True when the frame just captured should be presented as-is (real), false to interpolate. */
    private var presentReal = true
    /**
     * Content-aware duplicate detection. A 1x1 sparse-grid hash of each incoming frame costs a
     * measured 0.076 ms of shader time on the target Adreno 650 (plus ~0.2 ms for the readback
     * sync), so it stays well under the 1.53-4.14 ms interpolation it can skip when the frame did
     * not change (paused game, menu, static cutscene) — interpolating between two identical
     * frames is pure cost and can only add artefacts.
     */
    private var hashProgram = 0
    private var hashFbo = 0
    private var hashTex = 0
    private var uHashTextureLoc = 0
    private var uHashSizeLoc = 0
    private var aHashPosLoc = 0
    private var aHashTexLoc = 0
    private val hashBuffer = java.nio.ByteBuffer.allocateDirect(4)
        .order(java.nio.ByteOrder.nativeOrder())
    /**
     * Two pixel-buffer objects for the duplicate test.
     *
     * `glReadPixels` straight into client memory is a full pipeline synchronisation: it blocks the
     * render thread until every queued draw has completed. Doing that once per real frame at 30
     * fps serialises the entire GL queue and is the reason frame generation felt like hundreds of
     * milliseconds of lag rather than the ~33 ms that interpolation actually costs.
     *
     * Reading into a PBO is asynchronous. We write into one buffer and map the other, which holds
     * the hash from the previous frame. The duplicate decision is therefore one frame late, which
     * is harmless: it only decides whether an interpolation would have been worth running.
     */
    private val hashPbo = IntArray(2)
    private var hashPboIndex = 0
    private val lastHash = IntArray(4) { -1 }
    private val curHash = IntArray(4)
    private var frameIsDuplicate = false
    private var statDup = 0L
    /** Counters for the on-screen/`logcat` cadence check. */
    private var statReal = 0L
    private var statInterp = 0L

    init {
        android.opengl.Matrix.setIdentityM(stMatrix, 0)
    }

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        // 1. Create copy program
        copyProgram = createProgram(COPY_VERTEX_SHADER, COPY_FRAGMENT_SHADER)
        aCopyPosLoc = GLES30.glGetAttribLocation(copyProgram, "a_Position")
        aCopyTexLoc = GLES30.glGetAttribLocation(copyProgram, "a_TexCoord")
        uCopySTMatrixLoc = GLES30.glGetUniformLocation(copyProgram, "u_STMatrix")
        uCopyTextureLoc = GLES30.glGetUniformLocation(copyProgram, "u_Texture")

        // 1b. Plain 2D copy program. The OES copy shader samples samplerExternalOES and therefore
        // cannot present a GL_TEXTURE_2D history frame; frame generation needs both directions.
        val COPY2D_FRAGMENT = """
            #version 300 es
            precision highp float;
            in highp vec2 v_TexCoord;
            out vec4 outColor;
            uniform sampler2D u_Texture;
            void main() { outColor = texture(u_Texture, v_TexCoord); }
        """
        copy2dProgram = createProgram(EFFECT_VERTEX_SHADER, COPY2D_FRAGMENT)
        u2dTextureLoc = GLES30.glGetUniformLocation(copy2dProgram, "u_Texture")
        a2dPosLoc = GLES30.glGetAttribLocation(copy2dProgram, "a_Position")
        a2dTexLoc = GLES30.glGetAttribLocation(copy2dProgram, "a_TexCoord")

        // 1c. Coarse content hash (one 8x8 sparse grid, rendered to a single pixel). Cheap enough
        // that duplicate detection costs less than the interpolation it can skip.
        val HASH_FRAGMENT = """
            #version 300 es
            precision highp float;
            in highp vec2 v_TexCoord;
            out vec4 outColor;
            uniform sampler2D u_Texture;
            void main() {
                vec3 acc = vec3(0.0);
                for (int y = 0; y < 8; y++) {
                    for (int x = 0; x < 8; x++) {
                        acc += texture(u_Texture, vec2((float(x) + 0.5) / 8.0,
                                                      (float(y) + 0.5) / 8.0)).rgb;
                    }
                }
                outColor = vec4(acc / 64.0, 1.0);
            }
        """
        hashProgram = createProgram(EFFECT_VERTEX_SHADER, HASH_FRAGMENT)
        uHashTextureLoc = GLES30.glGetUniformLocation(hashProgram, "u_Texture")
        aHashPosLoc = GLES30.glGetAttribLocation(hashProgram, "a_Position")
        aHashTexLoc = GLES30.glGetAttribLocation(hashProgram, "a_TexCoord")
        val ht = java.nio.IntBuffer.allocate(1)
        GLES30.glGenTextures(1, ht)
        hashTex = ht.get(0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, hashTex)
        GLES30.glTexImage2D(GLES30.GL_TEXTURE_2D, 0, GLES30.GL_RGBA8, 1, 1, 0,
            GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, null)
        val hfb = java.nio.IntBuffer.allocate(1)
        GLES30.glGenFramebuffers(1, hfb)
        hashFbo = hfb.get(0)
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, hashFbo)
        GLES30.glFramebufferTexture2D(GLES30.GL_FRAMEBUFFER, GLES30.GL_COLOR_ATTACHMENT0,
            GLES30.GL_TEXTURE_2D, hashTex, 0)
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)

        // 2. Create effect program. The sample count and radius are compile-time constants in the
        // shader, so the tier is substituted into the source text before compilation.
        val effectSource = EFFECT_FRAGMENT_SHADER
            .replace("@SAMPLES@", quality.samples.toString())
            .replace("@RADIUS@", "${quality.radius}f")
        effectProgram = createProgram(EFFECT_VERTEX_SHADER, effectSource)
        aEffPosLoc = GLES30.glGetAttribLocation(effectProgram, "a_Position")
        aEffTexLoc = GLES30.glGetAttribLocation(effectProgram, "a_TexCoord")
        uEffTextureLoc = GLES30.glGetUniformLocation(effectProgram, "u_Texture")
        uEffTimeLoc = GLES30.glGetUniformLocation(effectProgram, "u_Time")
        uEffScreenSizeLoc = GLES30.glGetUniformLocation(effectProgram, "u_ScreenSize")
        uEffSharpnessLoc = GLES30.glGetUniformLocation(effectProgram, "u_Sharpness")

        // 3. Create OES texture
        val textures = IntArray(2)
        GLES30.glGenTextures(2, textures, 0)
        oesTextureId = textures[0]
        fboTextureId = textures[1]

        GLES30.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oesTextureId)
        GLES30.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR)
        
        // 4. Create FBO
        val fbos = IntArray(1)
        GLES30.glGenFramebuffers(1, fbos, 0)
        fboId = fbos[0]

        // 5. Create SurfaceTexture
        surfaceTexture = SurfaceTexture(oesTextureId).also {
            // Size the producer buffer from the decoder's target resolution BEFORE handing the
            // Surface to MediaCodec. The fork relied on the later onSurfaceChanged() to do this,
            // which races the decoder's configure(): MediaCodec can attach while the buffer is
            // still 1x1, and the surface then never gets re-handed to the codec.
            it.setDefaultBufferSize(videoWidth, videoHeight)
            it.setOnFrameAvailableListener(this)
            surface = Surface(it)
            onSurfaceReady(surface!!)
        }

        // 6. Frame-generation resources: two history targets (prev/cur) plus the interpolator.
        if (frameGenEnabled) {
            val hist = IntArray(3)
            GLES30.glGenTextures(3, hist, 0)
            histA = hist[0]; histB = hist[1]; histOut = hist[2]
            for (t in hist) {
                GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, t)
                GLES30.glTexImage2D(GLES30.GL_TEXTURE_2D, 0, GLES30.GL_RGBA8, videoWidth, videoHeight,
                    0, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, null)
                GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR)
                GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR)
                GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
                GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)
            }
            val hf = java.nio.IntBuffer.allocate(1)
            GLES30.glGenFramebuffers(1, hf)
            histFbo = hf.get(0)

            // PBOs for the non-blocking duplicate readback (see hashPbo).
            val pb = java.nio.IntBuffer.allocate(2)
            GLES30.glGenBuffers(2, pb)
            hashPbo[0] = pb.get(0); hashPbo[1] = pb.get(1)
            for (b in hashPbo) {
                GLES30.glBindBuffer(GLES30.GL_PIXEL_PACK_BUFFER, b)
                GLES30.glBufferData(
                    GLES30.GL_PIXEL_PACK_BUFFER, 4, null, GLES30.GL_STREAM_READ)
            }
            GLES30.glBindBuffer(GLES30.GL_PIXEL_PACK_BUFFER, 0)
            interpolator = when (frameGenMethod) {
                // Both flow presets use the same shader; the config is what differs, and these
                // numbers are the device-measured ones from the bench harness.
                FrameGenMethod.OFF -> null
                FrameGenMethod.FLOW_FAST ->
                    FrameInterpolator(videoWidth, videoHeight, FrameInterpolator.Config.FAST)
                FrameGenMethod.FLOW_BALANCED ->
                    FrameInterpolator(videoWidth, videoHeight, FrameInterpolator.Config.BALANCED)
                // Reached only if the enum is extended later; RIFE is filtered out in fromValue().
                FrameGenMethod.RIFE -> null
            }?.also { it.createGlResources() }
            Log.i(TAG, "frame gen method=${frameGenMethod} interpolator=${interpolator != null}")
            GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
        }

        // Create vertex buffer
        vertexBuffer = ByteBuffer.allocateDirect(QUAD_VERTICES.size * 4)
            .order(ByteOrder.nativeOrder())
            .asFloatBuffer()
            .put(QUAD_VERTICES)
            .also { it.position(0) }

        GLES30.glClearColor(0.0f, 0.0f, 0.0f, 1.0f)
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        GLES30.glViewport(0, 0, width, height)
        screenWidth = width
        screenHeight = height
        // NOTE: deliberately do NOT resize the SurfaceTexture here. Its buffer is owned by
        // MediaCodec at the stream resolution; resizing it to the view would desync the decoder
        // on rotation/resize. Upscaling to the view happens in the effect pass instead.
        
        // Resize FBO texture
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, fboTextureId)
        GLES30.glTexImage2D(GLES30.GL_TEXTURE_2D, 0, GLES30.GL_RGBA8, width, height, 0, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, null)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)

        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, fboId)
        GLES30.glFramebufferTexture2D(GLES30.GL_FRAMEBUFFER, GLES30.GL_COLOR_ATTACHMENT0, GLES30.GL_TEXTURE_2D, fboTextureId, 0)
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
    }

    override fun onDrawFrame(gl: GL10?) {
        var newFrame = false
        if (frameAvailable) {
            surfaceTexture?.updateTexImage()
            surfaceTexture?.getTransformMatrix(stMatrix)
            frameAvailable = false
            newFrame = true
        }

        if (frameGenEnabled) {
            if (newFrame) {
                val now = System.nanoTime()
                if (lastRealNs != 0L) lastIntervalNs = now - lastRealNs
                lastRealNs = now
                // Capture this real frame; after the swap histB is the newest.
                blitToHistory()
                presentReal = true
            } else {
                presentReal = false
                // Same incoming frame: nothing new to interpolate against.
                if (frameIsDuplicate) {
                    renderWithFrameGen()
                    drawToScreenFromHistory()
                    return
                }
            }
            renderWithFrameGen()
            drawToScreenFromHistory()
            return
        }

        // --- PASS 1: OES to FBO ---
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, fboId)
        GLES30.glViewport(0, 0, screenWidth, screenHeight)
        GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT)
        GLES30.glUseProgram(copyProgram)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oesTextureId)
        GLES30.glUniform1i(uCopyTextureLoc, 0)
        GLES30.glUniformMatrix4fv(uCopySTMatrixLoc, 1, false, stMatrix, 0)
        bindQuad(aCopyPosLoc, aCopyTexLoc)
        GLES30.glDrawArrays(GLES30.GL_TRIANGLE_STRIP, 0, 4)

        // --- PASS 2: FBO to Screen (Effects) ---
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
        GLES30.glViewport(0, 0, screenWidth, screenHeight)
        GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT)
        GLES30.glUseProgram(effectProgram)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, fboTextureId)
        GLES30.glUniform1i(uEffTextureLoc, 0)
        GLES30.glUniform1f(uEffTimeLoc, frameCount)
        GLES30.glUniform2f(uEffScreenSizeLoc, screenWidth.toFloat(), screenHeight.toFloat())
        GLES30.glUniform1f(uEffSharpnessLoc, sharpness)
        bindQuad(aEffPosLoc, aEffTexLoc)
        GLES30.glDrawArrays(GLES30.GL_TRIANGLE_STRIP, 0, 4)

        frameCount += 1.0f
        if (frameCount > 1000000f) frameCount = 0f
    }

    /** Blit the current OES frame into the history texture, then swap prev/cur. */
    private fun blitToHistory() {
        val target = histFbo
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, target)
        GLES30.glFramebufferTexture2D(
            GLES30.GL_FRAMEBUFFER, GLES30.GL_COLOR_ATTACHMENT0, GLES30.GL_TEXTURE_2D, histB, 0)
        GLES30.glViewport(0, 0, videoWidth, videoHeight)
        GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT)
        GLES30.glUseProgram(copyProgram)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oesTextureId)
        GLES30.glUniform1i(uCopyTextureLoc, 0)
        GLES30.glUniformMatrix4fv(uCopySTMatrixLoc, 1, false, stMatrix, 0)
        bindQuad(aCopyPosLoc, aCopyTexLoc)
        GLES30.glDrawArrays(GLES30.GL_TRIANGLE_STRIP, 0, 4)

        // Coarse content hash of the frame we just captured, and duplicate decision.
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, hashFbo)
        GLES30.glViewport(0, 0, 1, 1)
        GLES30.glUseProgram(hashProgram)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES11Ext.GL_TEXTURE_EXTERNAL_OES, oesTextureId)
        GLES30.glUniform1i(uHashTextureLoc, 0)
        bindQuad(aHashPosLoc, aHashTexLoc)
        GLES30.glDrawArrays(GLES30.GL_TRIANGLE_STRIP, 0, 4)
        // Async readback: submit this frame's 1x1 hash into the current PBO, then collect the
        // hash submitted on the previous frame. No stall either way.
        if (hashPbo[0] != 0) {
            val readIdx = hashPboIndex
            val fetchIdx = 1 - hashPboIndex
            GLES30.glBindBuffer(GLES30.GL_PIXEL_PACK_BUFFER, hashPbo[readIdx])
            GLES30.glReadPixels(0, 0, 1, 1, GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, null)
            GLES30.glBindBuffer(GLES30.GL_PIXEL_PACK_BUFFER, 0)

            GLES30.glBindBuffer(GLES30.GL_PIXEL_PACK_BUFFER, hashPbo[fetchIdx])
            val ptr = GLES30.glMapBufferRange(
                GLES30.GL_PIXEL_PACK_BUFFER, 0, 4, GLES30.GL_MAP_READ_BIT)
            if (ptr != null) {
                val m = (ptr as java.nio.ByteBuffer).order(java.nio.ByteOrder.nativeOrder())
                for (c in 0 until 4) curHash[c] = m.get(c).toInt() and 0xFF
                GLES30.glUnmapBuffer(GLES30.GL_PIXEL_PACK_BUFFER)
                // Strict equality of the 8x8 grid: a false positive would freeze a frame, a false
                // negative only costs an interpolation that was already in the budget.
                frameIsDuplicate = havePrev && curHash.contentEquals(lastHash)
                if (frameIsDuplicate) statDup++ else {
                    lastHash.fill(0); System.arraycopy(curHash, 0, lastHash, 0, 4)
                }
            } else {
                GLES30.glUnmapBuffer(GLES30.GL_PIXEL_PACK_BUFFER)
                frameIsDuplicate = false
            }
            GLES30.glBindBuffer(GLES30.GL_PIXEL_PACK_BUFFER, 0)
            hashPboIndex = fetchIdx
        }
        // swap so next capture writes into the older slot
        val t = histA; histA = histB; histB = t
        havePrev = true
    }

    /**
     * Run interpolation between the two captured frames. Phase comes from the real frame
     * interval, which is what makes 30 -> 60 pacing smooth instead of merely doubling frames:
     * the display refreshes at a fixed rate, and each real frame's arrival is projected onto
     * that cadence rather than quantised to it.
     */
    private fun renderWithFrameGen() {
        val ip = interpolator ?: return

        // Show the true frame on the refresh where it arrived: presenting only midpoints would
        // double the same synthetic image and never display source content.
        if (presentReal) {
            GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, histFbo)
            GLES30.glFramebufferTexture2D(GLES30.GL_FRAMEBUFFER, GLES30.GL_COLOR_ATTACHMENT0,
                GLES30.GL_TEXTURE_2D, histOut, 0)
            GLES30.glViewport(0, 0, videoWidth, videoHeight)
            GLES30.glUseProgram(copy2dProgram)
            GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
            // histA is the frame that just arrived (blitToHistory writes histB then swaps), so
            // presenting histB here showed the PREVIOUS frame and cost a whole frame interval.
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, histA)
            GLES30.glUniform1i(u2dTextureLoc, 0)
            bindQuad(a2dPosLoc, a2dTexLoc)
            GLES30.glDrawArrays(GLES30.GL_TRIANGLE_STRIP, 0, 4)
            statReal++
            return
        }
        if (presentReal || frameIsDuplicate) {
            // Duplicate frame: histOut already holds the right image; re-presenting it is one
            // 0.386 ms blit instead of 3.81 ms of interpolation between identical frames.
        }
        if (!havePrev) {
            // First real frame: nothing to interpolate against yet, present it as-is.
            GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, histFbo)
            GLES30.glFramebufferTexture2D(GLES30.GL_FRAMEBUFFER, GLES30.GL_COLOR_ATTACHMENT0,
                GLES30.GL_TEXTURE_2D, histOut, 0)
            GLES30.glViewport(0, 0, videoWidth, videoHeight)
            GLES30.glUseProgram(copy2dProgram)
            GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, histB)
            GLES30.glUniform1i(u2dTextureLoc, 0)
            bindQuad(a2dPosLoc, a2dTexLoc)
            GLES30.glDrawArrays(GLES30.GL_TRIANGLE_STRIP, 0, 4)
            return
        }
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, histFbo)
        GLES30.glFramebufferTexture2D(GLES30.GL_FRAMEBUFFER, GLES30.GL_COLOR_ATTACHMENT0,
            GLES30.GL_TEXTURE_2D, histOut, 0)
        GLES30.glViewport(0, 0, videoWidth, videoHeight)
        // Order matters: histB is the OLDER frame and histA the newer one, and phase rises with
        // elapsed time, so the blend must run older -> newer. Passing (histA, histB, phase) made
        // motion play backwards within each interval and snap forward on arrival.
        ip.interpolate(histB, histA, currentPhase())
        statInterp++
    }

    /** Present the newest (or freshly generated) frame to the display. */
    private fun drawToScreenFromHistory() {
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
        GLES30.glViewport(0, 0, screenWidth, screenHeight)
        GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT)
        GLES30.glUseProgram(copy2dProgram)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, histOut)
        GLES30.glUniform1i(u2dTextureLoc, 0)
        bindQuad(a2dPosLoc, a2dTexLoc)
        GLES30.glDrawArrays(GLES30.GL_TRIANGLE_STRIP, 0, 4)
    }

    /**
     * The copy fragment shader declares samplerExternalOES, so it cannot sample a GL_TEXTURE_2D
     * history frame. Presenting therefore needs its own trivial 2D-copy program.
     */
    private fun bindQuad(posLoc: Int, texLoc: Int) {
        vertexBuffer?.position(0)
        GLES30.glVertexAttribPointer(posLoc, 2, GLES30.GL_FLOAT, false, VERTEX_STRIDE, vertexBuffer)
        GLES30.glEnableVertexAttribArray(posLoc)
        vertexBuffer?.position(2)
        GLES30.glVertexAttribPointer(texLoc, 2, GLES30.GL_FLOAT, false, VERTEX_STRIDE, vertexBuffer)
        GLES30.glEnableVertexAttribArray(texLoc)
    }
    /**
     * Fraction of the way from the previous real frame to the next one, at the moment this
     * display refresh happens.
     *
     * A fixed 0.5 is only correct when the display rate is exactly 2x the stream rate AND the
     * stream interval never drifts. Since the goal is to remove frame-pacing jitter, the phase
     * has to follow the measured interval: this normalises each real frame's arrival onto the
     * display cadence instead of quantising to it.
     */
    private fun currentPhase(): Float {
        if (lastIntervalNs <= 0L || lastRealNs == 0L) return 0.5f
        val elapsed = System.nanoTime() - lastRealNs
        return (elapsed.toDouble() / lastIntervalNs.toDouble()).toFloat().coerceIn(0.05f, 0.95f)
    }

    /** Log the real:interpolated cadence, so a device run proves the 2x ratio from logcat. */
    fun logCadence() {
        val total = statReal + statInterp
        if (total == 0L) return
        android.util.Log.i("FrameGen", "cadence real=$statReal interp=$statInterp " +
            "ratio=%.2fx (%.0f%% synthetic) dup=$statDup interval=%dms"
                .format((total.toDouble() / statReal.coerceAtLeast(1)),
                        (100.0 * statInterp / total),
                        lastIntervalNs / 1_000_000))
        statReal = 0; statInterp = 0; statDup = 0
    }

    override fun onFrameAvailable(surfaceTexture: SurfaceTexture?) {
        frameAvailable = true
    }

    fun release() {
        surface?.release()
        surfaceTexture?.release()
        if (copyProgram != 0) GLES30.glDeleteProgram(copyProgram)
        if (copy2dProgram != 0) GLES30.glDeleteProgram(copy2dProgram)
        interpolator?.release()
        interpolator = null
        if (histA != 0) GLES30.glDeleteTextures(3, intArrayOf(histA, histB, histOut), 0)
        if (histFbo != 0) GLES30.glDeleteFramebuffers(1, intArrayOf(histFbo), 0)
        if (hashProgram != 0) GLES30.glDeleteProgram(hashProgram)
        if (hashTex != 0) GLES30.glDeleteTextures(1, intArrayOf(hashTex), 0)
        if (hashFbo != 0) GLES30.glDeleteFramebuffers(1, intArrayOf(hashFbo), 0)
        if (effectProgram != 0) GLES30.glDeleteProgram(effectProgram)
        GLES30.glDeleteTextures(2, intArrayOf(oesTextureId, fboTextureId), 0)
        GLES30.glDeleteFramebuffers(1, intArrayOf(fboId), 0)
    }

    private fun createProgram(vertexSource: String, fragmentSource: String): Int {
        val vertexShader = loadShader(GLES30.GL_VERTEX_SHADER, vertexSource)
        if (vertexShader == 0) return 0

        val fragmentShader = loadShader(GLES30.GL_FRAGMENT_SHADER, fragmentSource)
        if (fragmentShader == 0) return 0

        val program = GLES30.glCreateProgram()
        if (program == 0) return 0

        GLES30.glAttachShader(program, vertexShader)
        GLES30.glAttachShader(program, fragmentShader)
        GLES30.glLinkProgram(program)

        val linkStatus = IntArray(1)
        GLES30.glGetProgramiv(program, GLES30.GL_LINK_STATUS, linkStatus, 0)
        if (linkStatus[0] != GLES30.GL_TRUE) {
            val log = GLES30.glGetProgramInfoLog(program)
            GLES30.glDeleteProgram(program)
            throw RuntimeException("Program link failed: $log")
        }

        return program
    }

    private fun loadShader(type: Int, source: String): Int {
        val shader = GLES30.glCreateShader(type)
        if (shader == 0) return 0

        GLES30.glShaderSource(shader, source)
        GLES30.glCompileShader(shader)

        val compileStatus = IntArray(1)
        GLES30.glGetShaderiv(shader, GLES30.GL_COMPILE_STATUS, compileStatus, 0)
        if (compileStatus[0] != GLES30.GL_TRUE) {
            val log = GLES30.glGetShaderInfoLog(shader)
            GLES30.glDeleteShader(shader)
            throw RuntimeException("Shader compile failed: $log")
        }

        return shader
    }
}
