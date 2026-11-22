#version 450
layout(location = 0) in vec2 vUv;
layout(location = 0) out vec4 outColor;
layout(set = 0, binding = 0) uniform sampler2D uCurr;
layout(set = 0, binding = 1) uniform sampler2D uPrev;
layout(push_constant) uniform P { int mode; } pc;
void main() {
    vec3 c = texture(uCurr, vUv).rgb;
    if (pc.mode == 1) {
        vec3 p = texture(uPrev, vUv).rgb;
        c = mix(p, c, 0.5);
    }
    outColor = vec4(c, 1.0);
}
