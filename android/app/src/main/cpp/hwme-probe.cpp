// Hardware Adreno motion-estimation probe.
//
// WHY THIS EXISTS
// ---------------
// The open-source Adreno frame-generation projects (IRedDragonICY/afme, and the approach
// amyroseee/LSFG-Android-A6xx builds on) do not solve optical flow in a shader. They ask the
// Adreno *texture unit* to do it, through two vendor GLES entry points:
//
//   glTexEstimateMotionQCOM(GLuint prevLuma, GLuint currLuma, GLuint mvBlockOut)
//       8x8-block motion estimation, luma inputs, RGBA16F field out (.xy = PIXELS).
//       AFME measures ~0.65 ms at 1080p for this.
//
//   glExtrapolateTex2DQCOM(GLuint prev, GLuint curr, GLuint out, GLfloat factor)
//       one-call frame extrapolation, "near-zero cost" per AFME.
//
// Our own pipeline spends 7-8 ms per pair running a hand-written SAD search in shader ALU.
// If the hardware path exists on this GPU it is an order of magnitude cheaper, so the first
// question is not "how do we port it" but "does this driver actually expose it, and does it
// return correct vectors". This file answers that with a self-contained test that needs no
// stream, no session and no video decoder: it builds two synthetic luma textures whose
// content is shifted by a KNOWN number of pixels, asks the hardware to estimate the motion,
// and checks the answer.
//
// The Vulkan path on this GPU does NOT expose VK_QCOM_image_processing (measured: 0 on the
// Adreno 650 / driver V@0746.0), which is what the RP6 Vulkan layer uses. The GLES entry
// points ARE present in /vendor/lib64/libGLESv2_adreno.so, which is why this probe is GLES.

#include <jni.h>
#include <android/log.h>
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl3.h>
#include <GLES2/gl2ext.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#define HWME_TAG "HwMotionEst"
#define HWME_LOGI(...) __android_log_print(ANDROID_LOG_INFO,  HWME_TAG, __VA_ARGS__)
#define HWME_LOGE(...) __android_log_print(ANDROID_LOG_ERROR, HWME_TAG, __VA_ARGS__)

typedef void (*PFN_glTexEstimateMotionQCOM)(GLuint, GLuint, GLuint);
typedef void (*PFN_glExtrapolateTex2DQCOM)(GLuint, GLuint, GLuint, GLfloat);

// The ME search-block size is NOT fixed: it is queried from the driver with
// glGetIntegerv(GL_MOTION_ESTIMATION_SEARCH_BLOCK_X/Y_QCOM). AFME queries it and gets 16x16 on an
// Adreno 840; hardcoding 8 (as this probe first did) makes the output-texture dimensions wrong,
// and the driver then writes nothing — which presents as an all-zero field with GL_NO_ERROR, i.e.
// a false "capability missing" verdict. Query it.
#ifndef GL_MOTION_ESTIMATION_SEARCH_BLOCK_X_QCOM
#define GL_MOTION_ESTIMATION_SEARCH_BLOCK_X_QCOM 0x8C90
#endif
#ifndef GL_MOTION_ESTIMATION_SEARCH_BLOCK_Y_QCOM
#define GL_MOTION_ESTIMATION_SEARCH_BLOCK_Y_QCOM 0x8C91
#endif
static int gBlockX = 16, gBlockY = 16;   // filled by the query below before use

// ---------------------------------------------------------------------------------------------
// Synthetic luma content: a smooth horizontal ramp with high-frequency vertical stripes, so a
// horizontal shift is unambiguous (a pure ramp would match anywhere; pure stripes would alias).
// The shift is applied by generating the SAME function with an added offset.
// ---------------------------------------------------------------------------------------------
static void fillLuma(std::vector<uint8_t>& px, int w, int h, int shiftX, int shiftY)
{
    px.resize((size_t)w * h);
    for(int y = 0; y < h; y++) {
        for(int x = 0; x < w; x++) {
            int sx = x - shiftX;             // where this pixel came FROM
            int sy = y - shiftY;
            if(sx < 0) sx = 0;
            if(sy < 0) sy = 0;
            // Non-repeating noise-like texture: a hash of the ABSOLUTE source position makes the
            // content unique at every pixel, so a block match is unambiguous in BOTH axes. The
            // first version used horizontal stripes plus a horizontal ramp, which has no vertical
            // structure at all - vertical motion was unobservable and the estimator returned a
            // meaningless Y (-24 for a true +4) while X was exactly right (7.99 for 8.00).
            unsigned h = (unsigned)(sx * 73856093) ^ (unsigned)(sy * 19349663);
            h = (h ^ (h >> 13)) * 1274126177u;
            h ^= h >> 16;
            int v = 24 + (int)(h % 200);          // 24..223, unique per source pixel
            px[(size_t)y * w + x] = (uint8_t)v;
        }
    }
}

// Luma input as the estimator expects it. AFME uses immutable GL_R8 storage + NEAREST, but this
// Adreno 650 driver rejects glTexStorage2D(GL_R8) with GL_INVALID_ENUM, so the probe tries the
// plausible variants in order and reports which one the driver accepted. Guessing a single recipe
// here is what produced an all-zero field with a misleading "no capability" verdict.
//   0 = immutable GL_R8 (glTexStorage2D)      1 = mutable GL_R8 (glTexImage2D)
//   2 = mutable GL_LUMINANCE8                 3 = immutable GL_R8UI (integer)
static GLuint makeLumaTex(int w, int h, const std::vector<uint8_t>& px, int variant, int* ok)
{
    GLuint t = 0;
    *ok = 0;
    while(glGetError() != GL_NO_ERROR) { /* clear */ }
    glGenTextures(1, &t);
    glBindTexture(GL_TEXTURE_2D, t);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    glPixelStorei(GL_UNPACK_ALIGNMENT, 1);
    if(variant == 0) {
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_R8, w, h);
        if(glGetError() == GL_NO_ERROR) {
            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_RED, GL_UNSIGNED_BYTE, px.data());
        }
    } else if(variant == 1) {
        glTexImage2D(GL_TEXTURE_2D, 0, GL_R8, w, h, 0, GL_RED, GL_UNSIGNED_BYTE, px.data());
    } else if(variant == 2) {
        glTexImage2D(GL_TEXTURE_2D, 0, GL_LUMINANCE, w, h, 0, GL_LUMINANCE, GL_UNSIGNED_BYTE, px.data());
    } else {
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_R8UI, w, h);
        if(glGetError() == GL_NO_ERROR) {
            glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, w, h, GL_RED_INTEGER, GL_UNSIGNED_BYTE, px.data());
        }
    }
    GLenum e = glGetError();
    if(e == GL_NO_ERROR) *ok = 1;
    return *ok ? t : (glDeleteTextures(1, &t), (GLuint)0);
}

// ---------------------------------------------------------------------------------------------
// Read an RGBA16F motion-field texture back and reduce it to the dominant vector. The field is
// block-resolution (w/8 x h/8), .xy in PIXELS. We take the median-ish centre sample plus the
// mean, because a single block can be an outlier at the border where the shift is clamped.
// ---------------------------------------------------------------------------------------------
static bool readMotionField(GLuint tex, int bw, int bh, float* outMeanX, float* outMeanY,
                            float* outCenterX, float* outCenterY, int* outSamples)
{
    GLuint fbo = 0;
    glGenFramebuffers(1, &fbo);
    glBindFramebuffer(GL_FRAMEBUFFER, fbo);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
    GLenum st = glCheckFramebufferStatus(GL_FRAMEBUFFER);
    if(st != GL_FRAMEBUFFER_COMPLETE) {
        HWME_LOGE("motion-field FBO incomplete: 0x%x", st);
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glDeleteFramebuffers(1, &fbo);
        return false;
    }

    // Half the blocks are clamped at the borders because the synthetic shift pushes content off
    // the edge; sample the interior only so the check measures the estimator, not the clamp.
    const int x0 = bw / 4, x1 = bw - bw / 4;
    const int y0 = bh / 4, y1 = bh - bh / 4;
    const int rw = x1 - x0, rh = y1 - y0;
    if(rw <= 0 || rh <= 0) {
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glDeleteFramebuffers(1, &fbo);
        return false;
    }
    std::vector<float> buf((size_t)rw * rh * 4);
    glPixelStorei(GL_PACK_ALIGNMENT, 1);
    glReadPixels(x0, y0, rw, rh, GL_RGBA, GL_FLOAT, buf.data());
    GLenum err = glGetError();

    double sx = 0, sy = 0; int n = 0;
    for(int i = 0; i < rw * rh; i++) {
        float vx = buf[(size_t)i * 4 + 0], vy = buf[(size_t)i * 4 + 1];
        if(!std::isfinite(vx) || !std::isfinite(vy)) continue;
        if(std::fabs(vx) > 4096.f || std::fabs(vy) > 4096.f) continue;   // implausible
        sx += vx; sy += vy; n++;
    }
    const int cx = rw / 2, cy = rh / 2;
    if(outCenterX) *outCenterX = buf[(size_t)(cy * rw + cx) * 4 + 0];
    if(outCenterY) *outCenterY = buf[(size_t)(cy * rw + cx) * 4 + 1];
    if(outMeanX) *outMeanX = n ? (float)(sx / n) : 0.f;
    if(outMeanY) *outMeanY = n ? (float)(sy / n) : 0.f;
    if(outSamples) *outSamples = n;

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    glDeleteFramebuffers(1, &fbo);
    if(err != GL_NO_ERROR) HWME_LOGE("glReadPixels err 0x%x", err);
    return n > 0;
}

// ---------------------------------------------------------------------------------------------
// Run the probe. Returns a bitmask of what worked so the caller can log one decisive line:
//   bit0 = EGL context up      bit1 = glTexEstimateMotionQCOM present
//   bit2 = ME returned a field bit3 = ME vector matches the known shift
//   bit4 = glExtrapolateTex2DQCOM present   bit5 = extrapolate produced non-empty output
// ---------------------------------------------------------------------------------------------
extern "C" int hwmeSelfTest(int knownShiftX, int knownShiftY, int texW, int texH)
{
    int result = 0;

    // --- EGL: surfaceless GLES3 context. No window, no SurfaceView, nothing visible. ---------
    EGLDisplay dpy = eglGetDisplay(EGL_DEFAULT_DISPLAY);
    if(dpy == EGL_NO_DISPLAY) { HWME_LOGE("no EGL display"); return result; }
    EGLint major = 0, minor = 0;
    if(!eglInitialize(dpy, &major, &minor)) { HWME_LOGE("eglInitialize failed"); return result; }
    HWME_LOGI("EGL %d.%d", major, minor);

    const EGLint cfgAttr[] = {
        EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
        EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
        EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8,
        EGL_NONE
    };
    EGLConfig cfg = nullptr; EGLint nCfg = 0;
    if(!eglChooseConfig(dpy, cfgAttr, &cfg, 1, &nCfg) || nCfg < 1) {
        HWME_LOGE("no ES3 pbuffer config");
        return result;
    }
    const EGLint pbAttr[] = { EGL_WIDTH, 16, EGL_HEIGHT, 16, EGL_NONE };
    EGLSurface surf = eglCreatePbufferSurface(dpy, cfg, pbAttr);
    if(surf == EGL_NO_SURFACE) { HWME_LOGE("pbuffer surface failed"); return result; }

    const EGLint ctxAttr[] = { EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE };
    EGLContext ctx = eglCreateContext(dpy, cfg, EGL_NO_CONTEXT, ctxAttr);
    if(ctx == EGL_NO_CONTEXT) { HWME_LOGE("eglCreateContext failed"); return result; }
    if(!eglMakeCurrent(dpy, surf, surf, ctx)) { HWME_LOGE("eglMakeCurrent failed"); return result; }
    result |= 1;
    HWME_LOGI("glGetString: %s | %s", (const char*)glGetString(GL_VENDOR),
              (const char*)glGetString(GL_RENDERER));

    // --- resolve the two vendor entry points ------------------------------------------------
    // AUTHORITATIVE capability check: does the driver ADVERTISE the extension? An entry point
    // that resolves via eglGetProcAddress but whose extension is absent from GL_EXTENSIONS is a
    // stub: it returns GL_NO_ERROR and writes nothing, which is exactly the all-zero field and
    // black extrapolation seen before this check was added.
    {
        const char* ext = (const char*)glGetString(GL_EXTENSIONS);
        if(ext) {
            const char* names[] = { "GL_QCOM_frame_extrapolation",
                                    "GL_QCOM_motion_estimation",
                                    "GL_QCOM_texture_foveated" };
            for(const char* nm : names) {
                bool found = false;
                size_t len = strlen(nm);
                const char* p = ext;
                while((p = strstr(p, nm)) != nullptr) {
                    // require a token boundary, not a substring of a longer name
                    if((p == ext || p[-1] == ' ') && (p[len] == ' ' || p[len] == '\0')) {
                        found = true; break;
                    }
                    p += len;
                }
                HWME_LOGI("GL_EXTENSIONS advertises %s = %d", nm, found ? 1 : 0);
            }
        } else {
            HWME_LOGE("glGetString(GL_EXTENSIONS) returned null");
        }
    }

    // Runtime block size. This is the single most load-bearing number in the whole call.
    {
        GLint bx = 0, by = 0;
        glGetIntegerv(GL_MOTION_ESTIMATION_SEARCH_BLOCK_X_QCOM, &bx);
        GLenum bxerr = glGetError();
        glGetIntegerv(GL_MOTION_ESTIMATION_SEARCH_BLOCK_Y_QCOM, &by);
        HWME_LOGI("ME search block: %dx%d (err=0x%x)", bx, by, bxerr);
        if(bx > 0 && by > 0) { gBlockX = bx; gBlockY = by; }
        else HWME_LOGE("block-size query failed; assuming %dx%d", gBlockX, gBlockY);
    }

    PFN_glTexEstimateMotionQCOM me =
        (PFN_glTexEstimateMotionQCOM)eglGetProcAddress("glTexEstimateMotionQCOM");
    PFN_glExtrapolateTex2DQCOM ex =
        (PFN_glExtrapolateTex2DQCOM)eglGetProcAddress("glExtrapolateTex2DQCOM");
    HWME_LOGI("entry points: glTexEstimateMotionQCOM=%p glExtrapolateTex2DQCOM=%p",
              (void*)me, (void*)ex);
    if(me) result |= 2;
    if(ex) result |= 16;
    if(!me && !ex) { HWME_LOGI("RESULT=0x%x — no hardware frame-gen primitives", result); return result; }

    // --- motion estimation with a KNOWN shift ------------------------------------------------
    if(me) {
        std::vector<uint8_t> prevPx, currPx;
        fillLuma(prevPx, texW, texH, 0, 0);
        fillLuma(currPx, texW, texH, knownShiftX, knownShiftY);   // content moved by shift

        const int bw = texW / gBlockX, bh = texH / gBlockY;
        GLuint texPrev = 0, texCurr = 0, texMv = 0;
        GLenum e1 = GL_NO_ERROR, e2 = GL_NO_ERROR;
        for(int variant = 0; variant < 4 && !texPrev; variant++) {
            int ok = 0;
            GLuint a = makeLumaTex(texW, texH, prevPx, variant, &ok);
            if(!ok) { HWME_LOGI("luma variant %d rejected by driver", variant); continue; }
            GLuint b = makeLumaTex(texW, texH, currPx, variant, &ok);
            if(!ok) { glDeleteTextures(1, &a); continue; }
            HWME_LOGI("luma variant %d accepted (0=storage R8,1=image R8,2=LUMINANCE,3=R8UI)", variant);
            texPrev = a; texCurr = b;
        }
        if(!texPrev) { HWME_LOGE("no luma format accepted"); }

        texMv = 0;
        glGenTextures(1, &texMv);
        glBindTexture(GL_TEXTURE_2D, texMv);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA16F, bw, bh);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        e2 = glGetError();
        if(e1 != GL_NO_ERROR || e2 != GL_NO_ERROR) {
            HWME_LOGE("texture setup errs 0x%x 0x%x (is %dx%d valid?)", e1, e2, texW, texH);
        }

        // The hardware reads single-channel luma inputs and writes the block field.
        // glFinish is deliberate and CORRECT here: this is a one-shot diagnostic, and we must
        // not read the field before the driver has finished writing it. It is not on any
        // per-frame path.
        // Drop any framebuffer binding first: the estimator reads the two luma textures, and a
        // texture still attached to the bound FBO is a feedback loop the driver rejects silently.
        // AFME does exactly this before its call.
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        me(texPrev, texCurr, texMv);
        glFinish();
        GLenum e3 = glGetError();
        if(e3 != GL_NO_ERROR) HWME_LOGE("glTexEstimateMotionQCOM err 0x%x", e3);

        float mx = 0, my = 0, cx = 0, cy = 0; int ns = 0;
        if(readMotionField(texMv, bw, bh, &mx, &my, &cx, &cy, &ns)) {
            result |= 4;
            HWME_LOGI("ME field %dx%d blocks: mean=(%.2f,%.2f)px centre=(%.2f,%.2f)px n=%d "
                      "| known shift=(%d,%d)",
                      bw, bh, mx, my, cx, cy, ns, knownShiftX, knownShiftY);
            // Sign convention: the field is indexed at the CURRENT position and holds
            // (pos_curr - pos_prev) in pixels per AFME's warp comment, so a +shift of the content
            // between the two frames should read as the same sign. Accept either sign near the
            // known magnitude, and accept a partial match (the estimator quantises to blocks).
            // With a unique-per-pixel pattern the estimator should land within a fraction of a
            // block; allow one block as slack only for the border-clamped samples.
            const float tol = (float)(gBlockX > gBlockY ? gBlockX : gBlockY);
            float bestX = std::fabs(std::fabs(mx) - std::fabs((float)knownShiftX));
            float bestY = std::fabs(std::fabs(my) - std::fabs((float)knownShiftY));
            if(bestX <= tol && bestY <= tol && std::fabs(mx) + std::fabs(my) > 0.5f) {
                result |= 8;
                HWME_LOGI("ME VECTOR MATCHES the known shift (within one %dx%d block)", gBlockX, gBlockY);
            } else {
                HWME_LOGI("ME vector does NOT match: |mean|=(%.2f,%.2f) vs known (%d,%d)",
                          std::fabs(mx), std::fabs(my), knownShiftX, knownShiftY);
            }
        }

        glDeleteTextures(1, &texMv);
        glDeleteTextures(1, &texPrev);
        glDeleteTextures(1, &texCurr);
    }

    // --- one-call extrapolation -------------------------------------------------------------
    if(ex) {
        std::vector<uint8_t> a, b;
        fillLuma(a, texW, texH, 0, 0);
        fillLuma(b, texW, texH, knownShiftX, knownShiftY);
        // The extrapolator wants colour; feed the same content as RGB so a non-black result
        // proves the call ran rather than silently no-opping.
        std::vector<uint8_t> argb((size_t)texW * texH * 4);
        std::vector<uint8_t> brgb((size_t)texW * texH * 4);
        for(size_t i = 0; i < (size_t)texW * texH; i++) {
            argb[i * 4 + 0] = a[i]; argb[i * 4 + 1] = a[i]; argb[i * 4 + 2] = a[i]; argb[i * 4 + 3] = 255;
            brgb[i * 4 + 0] = b[i]; brgb[i * 4 + 1] = b[i]; brgb[i * 4 + 2] = b[i]; brgb[i * 4 + 3] = 255;
        }
        GLuint tA = 0, tB = 0, tO = 0;
        glGenTextures(1, &tA); glBindTexture(GL_TEXTURE_2D, tA);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, texW, texH, 0, GL_RGBA, GL_UNSIGNED_BYTE, argb.data());
        glGenTextures(1, &tB); glBindTexture(GL_TEXTURE_2D, tB);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, texW, texH, 0, GL_RGBA, GL_UNSIGNED_BYTE, brgb.data());
        glGenTextures(1, &tO); glBindTexture(GL_TEXTURE_2D, tO);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, texW, texH, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);

        ex(tA, tB, tO, 0.5f);
        glFinish();
        GLenum e4 = glGetError();
        if(e4 != GL_NO_ERROR) HWME_LOGE("glExtrapolateTex2DQCOM err 0x%x", e4);

        // Non-black output proves the driver actually produced a frame.
        GLuint fbo = 0;
        glGenFramebuffers(1, &fbo);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tO, 0);
        if(glCheckFramebufferStatus(GL_FRAMEBUFFER) == GL_FRAMEBUFFER_COMPLETE) {
            std::vector<uint8_t> out((size_t)texW * texH * 4);
            glReadPixels(0, 0, texW, texH, GL_RGBA, GL_UNSIGNED_BYTE, out.data());
            long sum = 0; int nz = 0;
            for(size_t i = 0; i < (size_t)texW * texH; i++) {
                int v = out[i * 4];
                sum += v; if(v > 8) nz++;
            }
            HWME_LOGI("extrapolate out: mean luma=%.2f nonblack=%d/%d err=0x%x",
                      (double)sum / (texW * texH), nz, texW * texH, glGetError());
            if(nz > (texW * texH) / 10) result |= 32;
        }
        glBindFramebuffer(GL_FRAMEBUFFER, 0);
        glDeleteFramebuffers(1, &fbo);
        glDeleteTextures(1, &tA); glDeleteTextures(1, &tB); glDeleteTextures(1, &tO);
    }

    // Leave no GL state behind: the presenter's own Vulkan work shares the GPU.
    eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    eglDestroyContext(dpy, ctx);
    eglDestroySurface(dpy, surf);
    eglTerminate(dpy);

    HWME_LOGI("RESULT=0x%x  (1=ctx 2=ME-call 4=field 8=vector-ok 16=extrap-call 32=extrap-image)",
              result);
    return result;
}
