#version 450
// Deterministic YUV path: the imported NV12 image is sampled through two plane views
// (plane 0 = R8_UNORM luma, plane 1 = R8G8_UNORM interleaved chroma) with plain samplers,
// so no driver VkSamplerYcbcrConversion is involved at all. The AHB measured as NV12 with
// Y 1280x720 tight and interleaved 640x360 UV; the driver suggested BT.709 narrow, and the
// model/range knobs match the combined-path ones (model 2=709 3=601; range 0=narrow 1=full).
layout(location = 0) in vec2 vUv;
layout(location = 0) out vec4 outColor;
layout(set = 0, binding = 0) uniform sampler2D uY;      // current frame luma
layout(set = 0, binding = 1) uniform sampler2D uUV;    // current frame chroma (R=Cb, G=Cr)
layout(set = 0, binding = 2) uniform sampler2D uPrevY;
layout(set = 0, binding = 3) uniform sampler2D uPrevUV;
layout(push_constant) uniform P {
    int mode;       // 0=curr 1=blend 2=luma 3=uv orientation 4=R 5=G 6=B 7=raw chroma probe
    int rotation;   // 0/90/180/270
    int flipY;      // non-zero flips vertically AFTER rotation
    int model;      // 2=BT.709 3=BT.601
    int range;      // 0=narrow 1=full
    float sharpK;   // unsharp strength, 0 = off; same treatment as the synth blit so
                    // sharpening can never create a sharp/soft cadence beat
} pc;

vec3 convert(vec2 uv, sampler2D yS, sampler2D uvS) {
    float y = texture(yS, uv).r;
    vec2 cbcr = texture(uvS, uv).rg;
    if (pc.range == 0) {
        // ITU narrow: Y 16..235, C 16..240 (8-bit)
        y = (y * 255.0 - 16.0) / 219.0;
        cbcr = (cbcr * 255.0 - vec2(128.0)) / 224.0;
    } else {
        // ITU full: C centred at 128, full swing
        cbcr = (cbcr * 255.0 - vec2(128.0)) / 255.0;
    }
    float cb = cbcr.r, cr = cbcr.g;
    float r, g, b;
    if (pc.model == 3) {
        r = y + 1.402 * cr;
        g = y - 0.344136 * cb - 0.714136 * cr;
        b = y + 1.772 * cb;
    } else {
        r = y + 1.5748 * cr;
        g = y - 0.1873 * cb - 0.4681 * cr;
        b = y + 1.8556 * cb;
    }
    return clamp(vec3(r, g, b), 0.0, 1.0);
}

void main() {
    vec2 uv = vUv;
    if (pc.rotation == 90)       uv = vec2(vUv.y, 1.0 - vUv.x);
    else if (pc.rotation == 180) uv = vec2(1.0 - vUv.x, 1.0 - vUv.y);
    else if (pc.rotation == 270) uv = vec2(1.0 - vUv.y, vUv.x);
    if (pc.flipY != 0) uv.y = 1.0 - uv.y;

    vec3 c = convert(uv, uY, uUV);
    if (pc.mode == 1) {
        c = mix(convert(uv, uPrevY, uPrevUV), c, 0.5);
    } else if (pc.mode == 2) {
        c = vec3(texture(uY, uv).r);
    } else if (pc.mode == 3) {
        c = vec3(uv.x, uv.y, 0.0);          // orientation probe
    } else if (pc.mode == 4) {
        c = vec3(c.r, 0.0, 0.0);            // isolate one channel at a time
    } else if (pc.mode == 5) {
        c = vec3(0.0, c.g, 0.0);
    } else if (pc.mode == 6) {
        c = vec3(0.0, 0.0, c.b);
    } else if (pc.mode == 7) {
        // Raw chroma probe: what is actually stored in the UV plane, before any math.
        c = vec3(texture(uUV, uv).rg, 0.0);
    }

    // Light unsharp mask (PxPlay's picture edge is FSR's RCAS sharpening, not bitrate:
    // it streams 3.0-3.8 Mbps). Runs on every displayed frame - real here, synth in
    // pv_blit.frag with the same strength - so the two never differ in sharpness.
    if (pc.sharpK > 0.0) {
        vec2 px = vec2(1.0 / 1920.0, 1.0 / 1080.0);
        vec3 blur = 0.25 * (convert(uv + vec2(px.x, 0.0), uY, uUV)
                          + convert(uv - vec2(px.x, 0.0), uY, uUV)
                          + convert(uv + vec2(0.0, px.y), uY, uUV)
                          + convert(uv - vec2(0.0, px.y), uY, uUV));
        vec3 detail = c - blur;
        c += pc.sharpK * clamp(detail, -0.06, 0.06);
    }
    outColor = vec4(c, 1.0);
}
