// Compute-based frustum cull and discrete LOD tier selector replacing
// extracted/shaders/world/terrain.tesc (the only tessellation stage in ff6hd).
// Dispatched with ceil(patchCount * patchCount / 64) workgroups.

struct CullParams {
    cullVP: mat4x4<f32>,
    camPos: vec3<f32>,
    lodScale: f32,
    patchOrigin: vec2<f32>,
    patchSize: f32,
    patchCount: u32,
    minH: f32,
    maxH: f32,
    bendCenter: vec2<f32>,
    curvature: f32,
    worldPx: f32,
    stageAnchor: vec3<f32>,
    stageEnabled: u32,
};

// Matches TerrainPatch record consumed by terrain_lod.vert.wgsl.
struct TerrainPatch {
    originXZ: vec2<f32>,
    patchSize: f32,
    subdivN: f32,
};

struct DrawIndexedIndirect {
    indexCount: u32,
    instanceCount: atomic<u32>,
    firstIndex: u32,
    baseVertex: i32,
    firstInstance: u32,
};

const TIER_COUNT: u32 = 7u;

@group(0) @binding(0) var<uniform> params: CullParams;
@group(0) @binding(1) var uHeight: texture_2d<f32>;
@group(0) @binding(2) var uHeightSamp: sampler;
// Flat buffer partitioned into 7 tiers, each holding up to maxPatchesPerTier records.
@group(0) @binding(3) var<storage, read_write> visiblePatches: array<TerrainPatch>;
@group(0) @binding(4) var<storage, read_write> drawArgs: array<DrawIndexedIndirect>;
@group(0) @binding(5) var<storage, read> tierMeta: array<vec4<u32>>; // x=baseOffset, y=maxCount, z=indexCount, w=subdivN

fn bendWorld(p: vec3<f32>) -> vec3<f32> {
    let d = p.xz - params.bendCenter;
    return vec3<f32>(p.x, p.y - params.curvature * dot(d, d), p.z);
}

fn terrainHeight(xz: vec2<f32>) -> f32 {
    let h = textureSampleLevel(uHeight, uHeightSamp, xz / params.worldPx, 0.0);
    return h.r + h.g;
}

fn edgeLevel(a: vec2<f32>, b: vec2<f32>) -> f32 {
    let m = 0.5 * (a + b);
    if (params.stageEnabled != 0u) {
        let local = (m - params.stageAnchor.xy) * params.stageAnchor.z + vec2<f32>(456.0, 272.0);
        if (all(local >= vec2<f32>(-96.0)) && all(local < vec2<f32>(1120.0))) {
            return 64.0;
        }
    }
    let hm = terrainHeight(m);
    let d = distance(params.camPos, bendWorld(vec3<f32>(m.x, hm, m.y)));
    let edgeLen = distance(a, b);
    return clamp(edgeLen * params.lodScale / max(d, 1.0), 1.0, 64.0);
}

fn isOutside(c0: vec2<f32>, c1: vec2<f32>, c2: vec2<f32>, c3: vec2<f32>) -> bool {
    var pts: array<vec4<f32>, 8>;
    let corners = array<vec2<f32>, 4>(c0, c1, c2, c3);
    for (var i = 0u; i < 4u; i = i + 1u) {
        pts[i] = params.cullVP * vec4<f32>(bendWorld(vec3<f32>(corners[i].x, params.minH, corners[i].y)), 1.0);
        pts[i + 4u] = params.cullVP * vec4<f32>(bendWorld(vec3<f32>(corners[i].x, params.maxH, corners[i].y)), 1.0);
    }
    for (var k = 0u; k < 3u; k = k + 1u) {
        var allLo = true;
        var allHi = true;
        for (var i = 0u; i < 8u; i = i + 1u) {
            let v = pts[i][k];
            let w = pts[i].w;
            allLo = allLo && (v < -w);
            allHi = allHi && (v > w);
        }
        if (allLo || allHi) {
            return true;
        }
    }
    return false;
}

fn selectTier(level: f32) -> u32 {
    // Tiers correspond to subdivN = {1, 2, 4, 8, 16, 32, 64}.
    if (level <= 1.5) { return 0u; }
    if (level <= 3.0) { return 1u; }
    if (level <= 6.0) { return 2u; }
    if (level <= 12.0) { return 3u; }
    if (level <= 24.0) { return 4u; }
    if (level <= 48.0) { return 5u; }
    return 6u;
}

@compute @workgroup_size(64, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let total = params.patchCount * params.patchCount;
    let idx = gid.x;
    if (idx >= total) {
        return;
    }

    let px = idx % params.patchCount;
    let py = idx / params.patchCount;
    let origin = params.patchOrigin + vec2<f32>(f32(px), f32(py)) * params.patchSize;
    let c0 = origin;
    let c1 = origin + vec2<f32>(params.patchSize, 0.0);
    let c2 = origin + vec2<f32>(0.0, params.patchSize);
    let c3 = origin + vec2<f32>(params.patchSize, params.patchSize);

    if (isOutside(c0, c1, c2, c3)) {
        return;
    }

    let e0 = edgeLevel(c0, c2);
    let e1 = edgeLevel(c0, c1);
    let e2 = edgeLevel(c1, c3);
    let e3 = edgeLevel(c2, c3);
    let maxLevel = max(max(e0, e1), max(e2, e3));
    let tier = selectTier(maxLevel);

    let tierInfo = tierMeta[tier];
    let slot = atomicAdd(&drawArgs[tier].instanceCount, 1u);
    if (slot < tierInfo.y) {
        visiblePatches[tierInfo.x + slot] = TerrainPatch(origin, params.patchSize, f32(tierInfo.w));
    }
}
