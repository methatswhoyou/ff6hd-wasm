// Instanced grid vertex shader replacing extracted/shaders/world/terrain.vert + .tese.
// Evaluates terrainHeight(xz) + bendWorld(w) directly per grid vertex with WebGPU Z in [0, 1].

struct TerrainDrawParams {
    viewProj: mat4x4<f32>,
    bendCenter: vec2<f32>,
    curvature: f32,
    worldPx: f32,
    tierBaseOffset: u32,
    subdivN: u32,
    _pad: vec2<u32>,
};

struct TerrainPatch {
    originXZ: vec2<f32>,
    patchSize: f32,
    subdivN: f32,
};

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) vWorld: vec3<f32>,
};

@group(0) @binding(0) var<uniform> params: TerrainDrawParams;
@group(0) @binding(1) var uHeight: texture_2d<f32>;
@group(0) @binding(2) var uHeightSamp: sampler;
@group(0) @binding(3) var<storage, read> visiblePatches: array<TerrainPatch>;

fn bendWorld(p: vec3<f32>) -> vec3<f32> {
    let d = p.xz - params.bendCenter;
    return vec3<f32>(p.x, p.y - params.curvature * dot(d, d), p.z);
}

@vertex
fn vs_main(
    @builtin(vertex_index) vIdx: u32,
    @builtin(instance_index) instIdx: u32
) -> VsOut {
    let patchRec = visiblePatches[params.tierBaseOffset + instIdx];
    let stride = params.subdivN + 1u;
    let gx = vIdx % stride;
    let gy = vIdx / stride;
    let uv = vec2<f32>(f32(gx), f32(gy)) / f32(params.subdivN);
    let xz = patchRec.originXZ + uv * patchRec.patchSize;
    let h = textureSampleLevel(uHeight, uHeightSamp, xz / params.worldPx, 0.0);
    let w = vec3<f32>(xz.x, h.r + h.g, xz.y);

    var clip = params.viewProj * vec4<f32>(bendWorld(w), 1.0);
    // OpenGL NDC z in [-1, 1] -> WebGPU z in [0, 1]
    clip.z = clip.z * 0.5 + clip.w * 0.5;

    var out: VsOut;
    out.pos = clip;
    out.vWorld = w;
    return out;
}
