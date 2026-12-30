// Core-WebGPU lowered port of extracted/shaders/post/bokeh_extract.comp.
// Compacts kept bokeh sprites globally into a single DrawIndirect record
// (vertexCount = 4, instanceCount = atomic<u32>, firstVertex = 0, firstInstance = 0)
// so no optional `indirect-first-instance` feature is required.

struct BokehParams {
    blocks: vec2<u32>,
    minCoc: f32,
    _pad: f32,
};

struct DrawIndirect {
    vertexCount: u32,
    instanceCount: atomic<u32>,
    firstVertex: u32,
    firstInstance: u32,
};

@group(0) @binding(0) var<uniform> params: BokehParams;
@group(0) @binding(1) var uSrc: texture_2d<f32>;
@group(0) @binding(2) var uHighlight: texture_2d<f32>;
@group(0) @binding(3) var<storage, read_write> drawArgs: DrawIndirect;
@group(0) @binding(4) var<storage, read_write> sprites: array<vec4<f32>>;

var<workgroup> kept: array<atomic<u32>, 8>;
var<workgroup> wgBase: u32;

fn luminance(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

@compute @workgroup_size(256, 1, 1)
fn main(
    @builtin(local_invocation_index) i: u32,
    @builtin(workgroup_id) wgId: vec3<u32>
) {
    if (i < 8u) {
        atomicStore(&kept[i], 0u);
    }
    workgroupBarrier();

    let first = wgId.x * 256u;
    let j = first + i;
    var e = vec3<f32>(0.0);
    var ctr = vec2<f32>(0.0);
    var wsum = 0.0;
    var coc = 0.0;
    var keep = false;

    if (j < params.blocks.x * params.blocks.y) {
        let bx = j % params.blocks.x;
        let by = j / params.blocks.x;
        let dims = textureDimensions(uSrc, 0);
        let maxp = vec2<i32>(i32(dims.x) - 1, i32(dims.y) - 1);
        for (var k = 0u; k < 4u; k = k + 1u) {
            let p = min(
                vec2<i32>(i32(bx * 2u + (k & 1u)), i32(by * 2u + (k >> 1u))),
                maxp
            );
            let h = textureLoad(uHighlight, p, 0).rgb;
            let l = luminance(h);
            e = e + h;
            ctr = ctr + (vec2<f32>(f32(p.x), f32(p.y)) + 0.5) * l;
            wsum = wsum + l;
            let c = textureLoad(uSrc, p, 0).a;
            if (abs(c) > abs(coc)) {
                coc = c;
            }
        }
        keep = !(wsum <= 1e-5 || abs(coc) < params.minCoc);
    }

    if (keep) {
        atomicOr(&kept[i / 32u], 1u << (i % 32u));
    }
    workgroupBarrier();

    if (i == 0u) {
        var wgCount = 0u;
        for (var k = 0u; k < 8u; k = k + 1u) {
            wgCount = wgCount + countOneBits(atomicLoad(&kept[k]));
        }
        if (wgCount > 0u) {
            wgBase = atomicAdd(&drawArgs.instanceCount, wgCount);
        } else {
            wgBase = 0u;
        }
        // Ensure draw metadata stays valid even on empty frames.
        drawArgs.vertexCount = 4u;
        drawArgs.firstVertex = 0u;
        drawArgs.firstInstance = 0u;
    }
    workgroupBarrier();

    if (keep) {
        let wordIdx = i / 32u;
        let bitIdx = i % 32u;
        let lowerMask = (1u << bitIdx) - 1u;
        var localSlot = countOneBits(atomicLoad(&kept[wordIdx]) & lowerMask);
        for (var k = 0u; k < wordIdx; k = k + 1u) {
            localSlot = localSlot + countOneBits(atomicLoad(&kept[k]));
        }
        let dst = wgBase + localSlot;
        sprites[2u * dst] = vec4<f32>(ctr / wsum, coc, 0.0);
        sprites[2u * dst + 1u] = vec4<f32>(e, 0.0);
    }
}
