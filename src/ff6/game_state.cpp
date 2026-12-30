#include "game_state.hpp"

namespace ff6 {

uint16_t vramWord(const emu::FrameSnapshot& snap, uint32_t wordAddr) {
    wordAddr &= 0x7FFFu;
    return snap.snesMemory[wordAddr];
}

uint8_t wramByte(const emu::FrameSnapshot& snap, uint32_t off) {
    off &= 0x1FFFFu;
    const uint16_t word = snap.snesMemory[0x8000u + (off >> 1)];
    return static_cast<uint8_t>((off & 1u) != 0u ? (word >> 8) : (word & 0xFFu));
}

uint16_t wramWord(const emu::FrameSnapshot& snap, uint32_t off) {
    return static_cast<uint16_t>(wramByte(snap, off) | (static_cast<uint16_t>(wramByte(snap, off + 1u)) << 8));
}

int32_t lineReg(const emu::FrameSnapshot& snap, int line, int col) {
    if (line < 0) line = 0;
    if (line >= 240) line = 239;
    const size_t base = static_cast<size_t>(384 + line) * emu::FrameSnapshot::kSnesMemW + static_cast<size_t>(col * 2);
    const uint32_t lo = snap.snesMemory[base + 0u];
    const uint32_t hi = snap.snesMemory[base + 1u];
    return static_cast<int32_t>(lo | (hi << 16));
}

FieldMapState extractFieldMapState(const emu::FrameSnapshot& snap) {
    FieldMapState st{};
    st.ppuMode = static_cast<uint8_t>(lineReg(snap, 112, 8) & 0x07);
    st.brightness = static_cast<uint8_t>(lineReg(snap, 112, 9) & 0x0F);
    const bool forcedBlank = (lineReg(snap, 112, 10) != 0);

    st.mapId = static_cast<uint16_t>(wramWord(snap, 0x0082u) & 0x01FFu);
    st.partyTileX = wramByte(snap, 0x0541u);
    st.partyTileY = wramByte(snap, 0x0542u);

    st.scrollX1 = lineReg(snap, 112, 0);
    st.scrollY1 = lineReg(snap, 112, 1);
    st.scrollX2 = lineReg(snap, 112, 2);
    st.scrollY2 = lineReg(snap, 112, 3);
    st.scrollX3 = lineReg(snap, 112, 4);
    st.scrollY3 = lineReg(snap, 112, 5);

    st.charBase1 = static_cast<uint32_t>(lineReg(snap, 112, 15)) & 0x7FFFu;
    st.charBase2 = static_cast<uint32_t>(lineReg(snap, 112, 16)) & 0x7FFFu;
    st.charBase3 = static_cast<uint32_t>(lineReg(snap, 112, 17)) & 0x7FFFu;

    const uint32_t objBases = static_cast<uint32_t>(lineReg(snap, 112, 21));
    st.objTileBase1 = objBases & 0x7FFFu;
    st.objTileBase2 = (objBases >> 16) & 0x7FFFu;

    // Decode BG1/BG2 presence from tile map & formation regions.
    uint32_t nzBg1 = 0, nzForm1 = 0, nzBg2 = 0;
    for (uint32_t i = 0; i < 1024u; i += 4u) {
        if (wramByte(snap, 0x10000u + i) != 0u) ++nzBg1;
        if (wramByte(snap, 0x14000u + i) != 0u) ++nzBg2;
        if (wramWord(snap, 0x1C000u + i * 2u) != 0u) ++nzForm1;
    }
    st.hasValidBg1 = (nzBg1 > 0u && nzForm1 > 0u);
    st.hasValidBg2 = (nzBg2 > 0u);

    if (!forcedBlank && st.brightness > 0u) {
        const uint8_t battleBg = wramByte(snap, 0x11E0u);
        const uint16_t formation = wramWord(snap, 0x11E2u);
        const uint32_t bg1tm = static_cast<uint32_t>(lineReg(snap, 112, 11)) & 0x7FFFu;
        const uint32_t bg2tm = static_cast<uint32_t>(lineReg(snap, 112, 12)) & 0x7FFFu;
        const uint32_t bg3tm = static_cast<uint32_t>(lineReg(snap, 112, 13)) & 0x7FFFu;
        // Real FF6 field engine always places tilemaps at VRAM $4800/$5000/$5800.
        // FF6's opening storm/lightning/logo/title sequence uses map 0x003 with
        // $0000/$1000/$1800 and charBase1=$3000 — route it to the 3D OpeningRenderer
        // (matching ff6hd) instead of falling back to Flat2D or mis-extruding BG1.
        const bool isOpeningLayout = (st.ppuMode == 1u && st.mapId == 0x003u &&
                                      bg1tm == 0x0000u && bg2tm == 0x1000u &&
                                      st.charBase1 == 0x3000u);
        const bool syntheticRegs = (bg1tm == 0u && bg2tm == 0u && bg3tm == 0u);
        const bool fieldVramLayout = (bg1tm == 0x4800u && bg2tm == 0x5000u) || syntheticRegs;

        if (isOpeningLayout) {
            st.mode = SceneMode::Opening;
        } else if (st.ppuMode == 7u && st.mapId <= 2u) {
            st.mode = SceneMode::World;
        } else if (st.ppuMode == 1u && !st.hasValidBg1 && battleBg < 64u && formation != 0u) {
            st.mode = SceneMode::Battle;
        } else if (st.ppuMode == 1u && st.mapId >= 3u && st.mapId < 0x1A0u &&
                   st.hasValidBg1 && fieldVramLayout) {
            st.mode = SceneMode::Field;
        } else {
            st.mode = SceneMode::Flat2D;
        }
    }

    // Decode all 128 OAM sprites mirroring common/snes.glsl::oamSprite.
    st.sprites.reserve(64u);
    for (uint32_t i = 0; i < 128u; ++i) {
        const uint16_t w0 = snap.oam[i * 2u + 0u];
        const uint16_t w1 = snap.oam[i * 2u + 1u];
        const uint32_t hi = (snap.oamHi[i >> 2] >> ((i & 3u) * 2u)) & 0x03u;

        int32_t x = static_cast<int32_t>(w0 & 0xFFu) | (static_cast<int32_t>(hi & 1u) << 8);
        if (x >= 256) x -= 512;
        const int32_t y = static_cast<int32_t>(w0 >> 8);
        if (y >= 224 || x <= -32 || x >= 256) continue;

        OamSpriteInfo sp{};
        sp.screenX = static_cast<int16_t>(x);
        sp.screenY = static_cast<int16_t>(y);
        sp.tile = static_cast<uint16_t>((w1 & 0xFFu) | (((w1 >> 8) & 1u) << 8));
        sp.palette = static_cast<uint8_t>((w1 >> 9) & 7u);
        sp.priority = static_cast<uint8_t>((w1 >> 12) & 3u);
        sp.hflip = (w1 & 0x4000u) != 0u;
        sp.vflip = (w1 & 0x8000u) != 0u;
        sp.large = (hi & 2u) != 0u;
        st.sprites.push_back(sp);
    }

    return st;
}

}  // namespace ff6
