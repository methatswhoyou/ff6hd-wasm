#include "battle_state.hpp"

#include <algorithm>

namespace ff6 {

BattleSceneState extractBattleState(const emu::FrameSnapshot& snap, const FieldMapState& fieldState) {
    BattleSceneState bs{};
    bs.isBattleMode = (fieldState.mode == SceneMode::Battle);
    bs.battleBgId = wramByte(snap, 0x11E0u);
    bs.formationId = wramWord(snap, 0x11E2u);

    // Sample battle arena layer bases from mid-arena scanline 48, and ATB menu from scanline 180.
    bs.bg2ScrollX = lineReg(snap, 48, 2);
    bs.bg2ScrollY = lineReg(snap, 48, 3);
    bs.bg1TilemapAdr = static_cast<uint32_t>(lineReg(snap, 48, 11)) & 0x7FFFu;
    bs.bg2TilemapAdr = static_cast<uint32_t>(lineReg(snap, 48, 12)) & 0x7FFFu;
    bs.bg3TilemapAdr = static_cast<uint32_t>(lineReg(snap, 180, 13)) & 0x7FFFu;
    bs.bg1CharBase = static_cast<uint32_t>(lineReg(snap, 48, 15)) & 0x7FFFu;
    bs.bg2CharBase = static_cast<uint32_t>(lineReg(snap, 48, 16)) & 0x7FFFu;
    bs.bg3CharBase = static_cast<uint32_t>(lineReg(snap, 180, 17)) & 0x7FFFu;
    bs.objTileBase1 = static_cast<uint32_t>(lineReg(snap, 48, 21)) & 0x7FFFu;

    const float rowSpan = static_cast<float>(std::max(1, bs.fieldBottom - bs.horizonRow));

    bs.actors.reserve(fieldState.sprites.size());
    for (const auto& sp : fieldState.sprites) {
        if (sp.screenY >= bs.fieldBottom) continue;
        const float pxSize = sp.large ? 16.0f : 8.0f;
        const float wx = (static_cast<float>(sp.screenX) + pxSize * 0.5f - 128.0f) * 0.80f;
        const float tDepth = std::clamp(
            (static_cast<float>(sp.screenY) + pxSize - static_cast<float>(bs.horizonRow)) / rowSpan,
            0.0f, 1.0f);
        const float wz = -48.0f + tDepth * 100.0f;

        BattleActor a{};
        a.worldPos[0] = wx;
        a.worldPos[1] = 0.0f;
        a.worldPos[2] = wz;
        a.width = sp.large ? 22.0f : 12.0f;
        a.height = sp.large ? 26.0f : 14.0f;
        a.screenX = sp.screenX;
        a.screenY = sp.screenY;
        a.tile = sp.tile;
        a.palette = sp.palette;
        a.hflip = sp.hflip;
        a.vflip = sp.vflip;
        a.large = sp.large;
        a.isParty = (sp.screenX >= 152);
        bs.actors.push_back(a);
    }

    return bs;
}

}  // namespace ff6
