#version 450
layout(location = 0) in vec2 vUv;
layout(location = 0) out vec4 outColor;
layout(set = 0, binding = 0) uniform sampler2D uCurr;
layout(set = 0, binding = 1) uniform sampler2D uPrev;
layout(push_constant) uniform P {
    int mode;
    int rotation;   // 0, 90, 180, 270 — counter-rotation for VkSurfaceTransformFlagBitsKHR
} pc;

void main() {
    // The Android surface reports a preTransform; if it is ROTATE_90 the compositor expects us to
    // pre-rotate the image or the game renders sideways. Undo it here in UV space.
    vec2 uv = vUv;
    if (pc.rotation == 90)       uv = vec2(vUv.y, 1.0 - vUv.x);
    else if (pc.rotation == 180) uv = vec2(1.0 - vUv.x, 1.0 - vUv.y);
    else if (pc.rotation == 270) uv = vec2(1.0 - vUv.y, vUv.x);

    vec3 c = texture(uCurr, uv).rgb;
    if (pc.mode == 1) {
        vec3 p = texture(uPrev, uv).rgb;
        c = mix(p, c, 0.5);
    }
    outColor = vec4(c, 1.0);
}
