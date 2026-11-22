#version 450
layout(location = 0) in vec2 vUv;
layout(location = 0) out vec4 outColor;
layout(set = 0, binding = 0) uniform sampler2D uCurr;
layout(set = 0, binding = 1) uniform sampler2D uPrev;
layout(push_constant) uniform P {
    int mode;       // 0=curr 1=blend 2=luma 3=uv orientation 4=R 5=G 6=B
    int rotation;   // 0/90/180/270
    int flipY;      // non-zero flips vertically AFTER rotation
    float sharpK;   // unsharp strength; 0 = off. Applied to BOTH real and synth frames
                    // in this final blit, so sharpening can never create a sharp/soft beat.
} pc;

void main() {
    vec2 uv = vUv;
    if (pc.rotation == 90)       uv = vec2(vUv.y, 1.0 - vUv.x);
    else if (pc.rotation == 180) uv = vec2(1.0 - vUv.x, 1.0 - vUv.y);
    else if (pc.rotation == 270) uv = vec2(1.0 - vUv.y, vUv.x);
    if (pc.flipY != 0) uv.y = 1.0 - uv.y;

    vec3 c = texture(uCurr, uv).rgb;
    if (pc.mode == 1) {
        c = mix(texture(uPrev, uv).rgb, c, 0.5);
    } else if (pc.mode == 2) {
        // Luma only. If this looks right while colour does not, the fault is in the YCbCr
        // conversion metadata; if this also ramps across the screen, the sampling is wrong.
        c = vec3(dot(c, vec3(0.2126, 0.7152, 0.0722)));
    } else if (pc.mode == 3) {
        c = vec3(uv.x, uv.y, 0.0);          // orientation probe
    } else if (pc.mode == 4) {
        c = vec3(c.r, 0.0, 0.0);            // isolate one channel at a time
    } else if (pc.mode == 5) {
        c = vec3(0.0, c.g, 0.0);
    } else if (pc.mode == 6) {
        c = vec3(0.0, 0.0, c.b);
    }

    // Light unsharp mask (PxPlay's picture advantage is FSR's RCAS sharpening, not bitrate:
    // it streams 3.0-3.8 Mbps). 4-neighbour blur, detail added back clamped so halos stay
    // sub-visible. Runs once per displayed frame in this blit, so real and synth get the
    // identical treatment - no sharp/soft cadence beat.
    if (pc.sharpK > 0.0) {
        vec2 px = vec2(1.0 / 1920.0, 1.0 / 1080.0);   // one-tap neighbours; close enough at any res
        vec3 blur = 0.25 * (texture(uCurr, uv + vec2(px.x, 0.0)).rgb
                          + texture(uCurr, uv - vec2(px.x, 0.0)).rgb
                          + texture(uCurr, uv + vec2(0.0, px.y)).rgb
                          + texture(uCurr, uv - vec2(0.0, px.y)).rgb);
        vec3 detail = c - blur;
        c += pc.sharpK * clamp(detail, -0.06, 0.06);
    }
    outColor = vec4(c, 1.0);
}
