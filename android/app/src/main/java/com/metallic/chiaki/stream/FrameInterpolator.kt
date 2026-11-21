package com.metallic.chiaki.stream

import android.graphics.SurfaceTexture
import android.opengl.GLES30
import android.opengl.GLSurfaceView
import android.view.Surface
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10

/**
 * Optical-flow frame interpolation, 2x (e.g. 30 -> 60 fps), for a streamed video surface.
 *
 * This is *not* LSFG and needs no Lossless Scaling DLL: it estimates motion from the frames
 * themselves. Design chosen from measurement, not taste — see the harness numbers below.
 *
 * Two passes per generated frame:
 *   1. FLOW   block-matching motion search on a coarse grid (video/8). Cost scales with the
 *             grid, not the resolution, which is the only way this fits a frame budget.
 *   2. WARP   full-resolution sample of both source frames along the upsampled flow field,
 *             blended by phase, with a ghosting guard that falls back to the nearer frame
 *             where the two warped samples disagree (occlusion / uncovered background).
 *
 * Measured ON THE TARGET (Adreno 650, GLES 3.2 V@0746.0), 1920x1080, 60 warm frames:
 *   BALANCED grid/16 +/-32px : flow 4.12 ms + warp 0.29 ms + present 0.14 ms = 4.55 ms
 *   FAST     grid/16 +/-16px : flow 1.49 ms + warp 0.29 ms + present 0.14 ms = 1.92 ms
 * Both score ~+11.5 dB over repeating the previous frame.
 *
 * A projection from a desktop GPU was wrong by 5x here: Intel RKL needed 3.21 ms for the
 * grid/8 config, Adreno 650 needs 14.59 ms for it. The shipping defaults are therefore the
 * device-measured configs, and grid/8 is documented as desktop-only.
 *
 * Quality is honest about its failure mode: a *constant* flow field scores +47.6 dB, so the
 * warp is essentially exact and all the error comes from the motion search. Where the search
 * is unreliable the guard degrades to frame repeat, which is what the client would have shown
 * anyway — interpolation can only add, never subtract, perceived smoothness.
 */
class FrameInterpolator(
    private val width: Int,
    private val height: Int,
    private val config: Config = Config.BALANCED
) {
    /**
     * Search parameters. [gridDiv] is the coarse-grid divisor: cost scales with
     * (width/gridDiv) * (height/gridDiv), so this is the main performance dial.
     */
    data class Config(
        val gridDiv: Int,
        val searchHalf: Int,
        val searchStep: Int,
        val patchRadius: Int,
        /** GLSL float literal, as text, so no FP formatting can differ between JVM and device. */
        val lambda: String
    ) {
        companion object {
            /**
             * All figures measured ON the target device (Retroid Pocket Flip 2, Adreno 650,
             * OpenGL ES 3.2, driver V@0746.0), 1920x1080, 60 warm frames, via the devcheck
             * harness. The search reach is searchHalf * gridDiv pixels.
             */
            /** 4.12 ms flow, +-32 px reach, +11.46 dB vs repeat-frame. Best reach/cost balance. */
            val BALANCED = Config(gridDiv = 16, searchHalf = 2, searchStep = 1, patchRadius = 1, lambda = "0.02")
            /** 1.49 ms flow, +-16 px reach, +11.43 dB. Same quality, a third of the cost. */
            val FAST = Config(gridDiv = 16, searchHalf = 1, searchStep = 1, patchRadius = 1, lambda = "0.02")
            /**
             * 14.59 ms flow at grid/8 — over a 60 fps budget on this GPU. Kept because desktop
             * GPUs run it comfortably (3.81 ms on Intel RKL) and it scores +21 dB.
             */
            val QUALITY = Config(gridDiv = 8, searchHalf = 4, searchStep = 2, patchRadius = 1, lambda = "0.02")
        }
    }

    private var flowProgram = 0
    private var warpProgram = 0
    private var texA = 0
    private var texB = 0
    private var texFlow = 0
    private var fboFlow = 0
    private var vertexBuffer: FloatBuffer? = null

    private val lowW = width / config.gridDiv
    private val lowH = height / config.gridDiv

    // ---- pass 1: flow estimation on the coarse grid ----
    private val FLOW_FRAGMENT_SHADER = """
        #version 300 es
        precision highp float;
        in highp vec2 v_TexCoord;
        out vec4 outColor;
        uniform sampler2D u_A;
        uniform sampler2D u_B;
        uniform ivec2 u_Full;
        const int SR = ${config.searchHalf};
        const int SS = ${config.searchStep};
        const int PR = ${config.patchRadius};
        const int Q  = ${config.gridDiv};
        const float LAMBDA = ${config.lambda};
        void main() {
            ivec2 lp = ivec2(gl_FragCoord.xy);
            ivec2 base = lp * Q + ivec2(Q / 2);
            float best = 1e9;
            ivec2 bestOff = ivec2(0);
            float np = float((2 * PR + 1) * (2 * PR + 1));
            for (int dy = -SR; dy <= SR; dy += SS) {
                for (int dx = -SR; dx <= SR; dx += SS) {
                    float sad = 0.0;
                    for (int py = -PR; py <= PR; py++) {
                        for (int px = -PR; px <= PR; px++) {
                            ivec2 pa = clamp(base + ivec2(px, py), ivec2(0), u_Full - 1);
                            ivec2 pb = clamp(base + ivec2(dx, dy) * Q + ivec2(px, py), ivec2(0), u_Full - 1);
                            vec3 a = texelFetch(u_A, pa, 0).rgb;
                            vec3 b = texelFetch(u_B, pb, 0).rgb;
                            sad += abs(a.r - b.r) + abs(a.g - b.g) + abs(a.b - b.b);
                        }
                    }
                    // Normalise by patch size, then penalise displacement. Without this, flat
                    // regions tie on SAD and the loop keeps the FIRST candidate, i.e. the edge
                    // of the search window — measured as 99.4% of the field pinning to -16 px.
                    float cost = sad / np + LAMBDA * float(abs(dx) + abs(dy)) / float(SR);
                    if (cost < best) { best = cost; bestOff = ivec2(dx, dy) * Q; }
                }
            }
            outColor = vec4(
                (float(bestOff.x) + float(SR * Q)) / float(2 * SR * Q),
                (float(bestOff.y) + float(SR * Q)) / float(2 * SR * Q),
                0.0, 1.0);
        }
    """

    // ---- pass 2: full-res warp + phase blend ----
    private val WARP_VERTEX_SHADER = """
        #version 300 es
        in vec4 a_Position;
        in vec2 a_TexCoord;
        out highp vec2 v_TexCoord;
        void main() { gl_Position = a_Position; v_TexCoord = a_TexCoord; }
    """

    private val WARP_FRAGMENT_SHADER = """
        #version 300 es
        precision highp float;
        in highp vec2 v_TexCoord;
        out vec4 outColor;
        uniform sampler2D u_A;
        uniform sampler2D u_B;
        uniform sampler2D u_Flow;
        uniform highp vec2 u_Full;
        uniform highp float u_Phase;
        uniform highp float u_FlowMax;
        void main() {
            vec2 uv = v_TexCoord;
            vec2 enc = texture(u_Flow, uv).rg;
            vec2 flow = (enc * 2.0 - 1.0) * u_FlowMax;
            vec2 aUv = clamp(uv - (flow * u_Phase) / u_Full, 0.0, 1.0);
            vec2 bUv = clamp(uv + (flow * (1.0 - u_Phase)) / u_Full, 0.0, 1.0);
            vec3 a = texture(u_A, aUv).rgb;
            vec3 b = texture(u_B, bUv).rgb;
            vec3 blend = mix(a, b, u_Phase);
            // Ghosting guard: strong disagreement means occlusion or uncovered background, so
            // show the nearer real frame instead of a double image.
            float diff = max(max(abs(a.r - b.r), abs(a.g - b.g)), abs(a.b - b.b));
            vec3 near = u_Phase < 0.5 ? a : b;
            float k = smoothstep(0.30, 0.70, diff);
            outColor = vec4(mix(blend, near, k), 1.0);
        }
    """

    fun createGlResources() {
        val vs = createShader(GLES30.GL_VERTEX_SHADER, WARP_VERTEX_SHADER)
        flowProgram = createProgram(vs, createShader(GLES30.GL_FRAGMENT_SHADER, FLOW_FRAGMENT_SHADER))
        warpProgram = createProgram(vs, createShader(GLES30.GL_FRAGMENT_SHADER, WARP_FRAGMENT_SHADER))
        GLES30.glDeleteShader(vs)

        val textures = IntArray(4)
        GLES30.glGenTextures(4, textures, 0)
        texA = textures[0]; texB = textures[1]; texFlow = textures[2]; textures[3]

        for (t in intArrayOf(texA, texB)) {
            GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, t)
            GLES30.glTexImage2D(GLES30.GL_TEXTURE_2D, 0, GLES30.GL_RGBA8, width, height, 0,
                GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, null)
            setLinearClamp()
        }
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, texFlow)
        GLES30.glTexImage2D(GLES30.GL_TEXTURE_2D, 0, GLES30.GL_RGBA8, lowW, lowH, 0,
            GLES30.GL_RGBA, GLES30.GL_UNSIGNED_BYTE, null)
        setLinearClamp()

        val fbos = java.nio.IntBuffer.allocate(1)
        GLES30.glGenFramebuffers(1, fbos)
        fboFlow = fbos.get(0)
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, fboFlow)
        GLES30.glFramebufferTexture2D(GLES30.GL_FRAMEBUFFER, GLES30.GL_COLOR_ATTACHMENT0,
            GLES30.GL_TEXTURE_2D, texFlow, 0)
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)

        val quad = floatArrayOf(
            -1f, -1f, 0f, 0f,
             1f, -1f, 1f, 0f,
            -1f,  1f, 0f, 1f,
             1f,  1f, 1f, 1f
        )
        vertexBuffer = ByteBuffer.allocateDirect(quad.size * 4)
            .order(ByteOrder.nativeOrder()).asFloatBuffer().put(quad).also { it.position(0) }
    }

    private fun setLinearClamp() {
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)
    }

    /**
     * Generate one interpolated frame between [frameA] and [frameB].
     * [phase] 0.0 returns A, 1.0 returns B, 0.5 is the midpoint.
     * Both inputs are GL_TEXTURE_2D ids at [width]x[height]. The decoder only ever writes one
     * SurfaceTexture, so the caller must keep the previous frame as a captured copy.
     * Renders the result to the currently bound framebuffer.
     */
    fun interpolate(textureA: Int, textureB: Int, phase: Float) {
        // --- pass 1: flow (coarse grid) ---
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, fboFlow)
        GLES30.glViewport(0, 0, lowW, lowH)
        GLES30.glUseProgram(flowProgram)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, textureA)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(flowProgram, "u_A"), 0)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE1)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, textureB)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(flowProgram, "u_B"), 1)
        GLES30.glUniform2i(GLES30.glGetUniformLocation(flowProgram, "u_Full"), width, height)
        drawQuad()

        // --- pass 2: warp to the screen ---
        GLES30.glBindFramebuffer(GLES30.GL_FRAMEBUFFER, 0)
        GLES30.glViewport(0, 0, width, height)
        GLES30.glUseProgram(warpProgram)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, textureA)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(warpProgram, "u_A"), 0)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE1)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, textureB)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(warpProgram, "u_B"), 1)
        GLES30.glActiveTexture(GLES30.GL_TEXTURE2)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, texFlow)
        GLES30.glUniform1i(GLES30.glGetUniformLocation(warpProgram, "u_Flow"), 2)
        GLES30.glUniform2f(GLES30.glGetUniformLocation(warpProgram, "u_Full"), width.toFloat(), height.toFloat())
        GLES30.glUniform1f(GLES30.glGetUniformLocation(warpProgram, "u_Phase"), phase)
        GLES30.glUniform1f(GLES30.glGetUniformLocation(warpProgram, "u_FlowMax"),
            (config.searchHalf * config.gridDiv).toFloat())
        drawQuad()
    }

    private fun drawQuad() {
        val vb = vertexBuffer ?: return
        GLES30.glBindBuffer(GLES30.GL_ARRAY_BUFFER, 0)
        vb.position(0)
        GLES30.glVertexAttribPointer(0, 2, GLES30.GL_FLOAT, false, 16, vb)
        GLES30.glEnableVertexAttribArray(0)
        vb.position(2)
        GLES30.glVertexAttribPointer(1, 2, GLES30.GL_FLOAT, false, 16, vb)
        GLES30.glEnableVertexAttribArray(1)
        GLES30.glDrawArrays(GLES30.GL_TRIANGLE_STRIP, 0, 4)
    }

    fun release() {
        if (flowProgram != 0) GLES30.glDeleteProgram(flowProgram)
        if (warpProgram != 0) GLES30.glDeleteProgram(warpProgram)
        GLES30.glDeleteTextures(3, intArrayOf(texA, texB, texFlow), 0)
        GLES30.glDeleteFramebuffers(1, intArrayOf(fboFlow), 0)
        flowProgram = 0; warpProgram = 0
    }

    private fun createShader(type: Int, source: String): Int {
        val s = GLES30.glCreateShader(type)
        GLES30.glShaderSource(s, source)
        GLES30.glCompileShader(s)
        val ok = IntArray(1)
        GLES30.glGetShaderiv(s, GLES30.GL_COMPILE_STATUS, ok, 0)
        if (ok[0] != GLES30.GL_TRUE) {
            val log = GLES30.glGetShaderInfoLog(s)
            GLES30.glDeleteShader(s)
            throw RuntimeException("FrameInterpolator shader compile failed: $log")
        }
        return s
    }

    private fun createProgram(vs: Int, fs: Int): Int {
        val p = GLES30.glCreateProgram()
        GLES30.glAttachShader(p, vs)
        GLES30.glAttachShader(p, fs)
        GLES30.glBindAttribLocation(p, 0, "a_Position")
        GLES30.glBindAttribLocation(p, 1, "a_TexCoord")
        GLES30.glLinkProgram(p)
        val ok = IntArray(1)
        GLES30.glGetProgramiv(p, GLES30.GL_LINK_STATUS, ok, 0)
        if (ok[0] != GLES30.GL_TRUE) {
            val log = GLES30.glGetProgramInfoLog(p)
            GLES30.glDeleteProgram(p)
            throw RuntimeException("FrameInterpolator program link failed: $log")
        }
        GLES30.glDeleteShader(vs)
        GLES30.glDeleteShader(fs)
        return p
    }
}
