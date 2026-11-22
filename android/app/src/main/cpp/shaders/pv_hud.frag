#version 450
// Present-cadence HUD: numeric overlay, top-left, host-formatted every second:
//   R real frames/s   S synth frames/s   D duplicate (judder) frames/s   G GPU ms/frame
// The host packs the ASCII string (<= 32 chars) into a uint SSBO, 4 chars per element.
// Pixels outside glyphs are discarded so the video below stays untouched.
layout(location = 0) in vec2 vUv;
layout(location = 0) out vec4 outColor;
layout(set = 0, binding = 0, std430) readonly buffer HudText { uint packed[8]; };

// 5x7 font, one row per uint, bit 4 = leftmost pixel. Charset: 0-9, space, :, ., R, S, D, G.
const uint F0[7]  = uint[7](0x0Eu,0x11u,0x13u,0x15u,0x19u,0x11u,0x0Eu);
const uint F1[7]  = uint[7](0x04u,0x0Cu,0x04u,0x04u,0x04u,0x04u,0x0Eu);
const uint F2[7]  = uint[7](0x0Eu,0x11u,0x01u,0x02u,0x04u,0x08u,0x1Fu);
const uint F3[7]  = uint[7](0x1Fu,0x02u,0x04u,0x02u,0x01u,0x11u,0x0Eu);
const uint F4[7]  = uint[7](0x02u,0x06u,0x0Au,0x12u,0x1Fu,0x02u,0x02u);
const uint F5[7]  = uint[7](0x1Fu,0x10u,0x1Eu,0x01u,0x01u,0x11u,0x0Eu);
const uint F6[7]  = uint[7](0x06u,0x08u,0x10u,0x1Eu,0x11u,0x11u,0x0Eu);
const uint F7[7]  = uint[7](0x1Fu,0x01u,0x02u,0x04u,0x08u,0x08u,0x08u);
const uint F8[7]  = uint[7](0x0Eu,0x11u,0x11u,0x0Eu,0x11u,0x11u,0x0Eu);
const uint F9[7]  = uint[7](0x0Eu,0x11u,0x11u,0x0Fu,0x01u,0x02u,0x0Cu);
const uint FSP[7] = uint[7](0u,0u,0u,0u,0u,0u,0u);
const uint FCO[7] = uint[7](0u,0x04u,0u,0u,0u,0x04u,0u);
const uint FDT[7] = uint[7](0u,0u,0u,0u,0u,0x0Cu,0x0Cu);
const uint FR[7]  = uint[7](0x1Eu,0x11u,0x11u,0x1Eu,0x14u,0x12u,0x11u);
const uint FS[7]  = uint[7](0x0Fu,0x10u,0x10u,0x0Eu,0x01u,0x01u,0x1Eu);
const uint FD[7]  = uint[7](0x1Eu,0x11u,0x11u,0x11u,0x11u,0x11u,0x1Eu);
const uint FG[7]  = uint[7](0x0Eu,0x11u,0x10u,0x17u,0x11u,0x11u,0x0Fu);

uint glyphRow(int ci, int r) {
    int ch = int((packed[ci >> 2] >> ((ci & 3) * 8)) & 0xFFu);
    int gi = ch >= 48 && ch <= 57 ? ch - 48       // '0'..'9'
           : ch == 32 ? 10 : ch == 58 ? 11        // ' ' ':'
           : ch == 46 ? 12 : ch == 82 ? 13        // '.' 'R'
           : ch == 83 ? 14 : ch == 68 ? 15        // 'S' 'D'
           : ch == 71 ? 16 : -1;                  // 'G'
    if (gi < 0) return 0u;
    if (gi == 0)  return F0[r];
    if (gi == 1)  return F1[r];
    if (gi == 2)  return F2[r];
    if (gi == 3)  return F3[r];
    if (gi == 4)  return F4[r];
    if (gi == 5)  return F5[r];
    if (gi == 6)  return F6[r];
    if (gi == 7)  return F7[r];
    if (gi == 8)  return F8[r];
    if (gi == 9)  return F9[r];
    if (gi == 10) return FSP[r];
    if (gi == 11) return FCO[r];
    if (gi == 12) return FDT[r];
    if (gi == 13) return FR[r];
    if (gi == 14) return FS[r];
    if (gi == 15) return FD[r];
    return FG[r];
}

void main() {
    int px = int(gl_FragCoord.x);
    int cx = (px - 8) / 12;                  // 2x scale: 5 glyph cols * 2 px + 2 px gap
    if (cx < 0 || cx >= 32) discard;
    int col = (px - 8 - cx * 12) / 2;
    if (col > 4) discard;
    // The present path displays the framebuffer vertically flipped (Adreno 43 passthrough),
    // so framebuffer-bottom is screen-top: measure the display row from the fb bottom.
    int y = 1079 - int(vUv.y * 1080.0);      // display row, 0 at the top of the screen
    if (y < 4 || y > 17) discard;
    int r = (y - 4) / 2;
    uint row = glyphRow(cx, r);
    bool lit = col >= 0 && col < 5 && ((row >> (4 - col)) & 1u) != 0u;
    if (lit) { outColor = vec4(1.0); return; }
    // 1 px drop shadow so the digits stay readable on any content.
    uint rowD = glyphRow(cx, min(r + 1, 6));
    bool litD = col >= 0 && col < 5 && ((rowD >> (4 - col)) & 1u) != 0u;
    if (litD) { outColor = vec4(0.0, 0.0, 0.0, 1.0); return; }
    discard;
}
