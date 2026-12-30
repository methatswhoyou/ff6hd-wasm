#include <SDL3/SDL.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "shader_registry.hpp"
#include "terrain_lod_wgpu.hpp"
#include "wgpu_context.hpp"
#include "wgpu_formats.hpp"
#include "wgpu_passes.hpp"
#include "wgpu_pipeline.hpp"
#include "wgpu_resources.hpp"

namespace {

using namespace gfx_wgpu;

struct SuiteState {
    Context ctx;
    TerrainLodPipeline terrain;
    int passed = 0;
    int failed = 0;
};

SuiteState gSuite;

uint16_t floatToHalf(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = x & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        uint32_t shift = static_cast<uint32_t>(14 - exp);
        return static_cast<uint16_t>(sign | (mant >> shift));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7c00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

bool nearFloat(float a, float b, float eps = 0.05f) {
    return std::fabs(a - b) <= eps;
}

std::string readTextFile(const char* path) {
    std::ifstream ifs(path);
    if (!ifs) return {};
    std::ostringstream oss;
    oss << ifs.rdbuf();
    return oss.str();
}

void reportPass(const char* name) {
    ++gSuite.passed;
    std::printf("TEST_PASS %s\n", name);
    std::fflush(stdout);
}

void reportFail(const char* name, const std::string& reason) {
    ++gSuite.failed;
    std::printf("TEST_FAIL %s: %s\n", name, reason.c_str());
    std::fflush(stdout);
}

void finishSuite() {
    if (gSuite.ctx.uncapturedErrorCount() > 0) {
        std::printf("TEST_FAIL uncaptured_errors: count=%u last=%s\n",
                    gSuite.ctx.uncapturedErrorCount(), gSuite.ctx.lastError().c_str());
        ++gSuite.failed;
    }
    if (gSuite.failed == 0 && gSuite.passed == 3) {
        std::printf("ALL_PHASE3_TESTS_PASSED (3/3)\n");
    } else {
        std::printf("PHASE3_SUITE_DONE passed=%d failed=%d\n", gSuite.passed, gSuite.failed);
    }
    std::fflush(stdout);
}

void runTest8_TerrainLodComputeCullAndDraw();
void runTest9_BokehExtractCompaction();

// -----------------------------------------------------------------------------
// Test 7: shader_registry_reflection
// -----------------------------------------------------------------------------
void runTest7_ShaderRegistryReflection() {
    const uint32_t count = shaderRegistryCount();
    if (count != 269u) {
        reportFail("shader_registry_reflection",
                   "expected 269 shaders, got " + std::to_string(count));
        runTest8_TerrainLodComputeCullAndDraw();
        return;
    }

    auto checkShader = [](const char* name, bool requireUniforms, std::string& err) -> bool {
        const ShaderReflection* r = findShaderReflection(name);
        if (!r) {
            err = std::string("missing shader ") + name;
            return false;
        }
        auto umap = buildUniformFieldMap(*r);
        if (umap.size() != r->uniformCount) {
            err = std::string("uniform map size mismatch for ") + name;
            return false;
        }
        if (requireUniforms && r->uniformCount == 0) {
            err = std::string("expected non-empty uniforms for ") + name;
            return false;
        }
        if (r->bindingCount == 0) {
            err = std::string("expected bindings for ") + name;
            return false;
        }
        // Check strictly increasing collision-free bindings inside stage group (0=vert/comp, 1=frag)
        const uint32_t expectedGroup = (std::strcmp(r->stage, "frag") == 0) ? 1u : 0u;
        std::set<uint32_t> seen;
        for (uint32_t i = 0; i < r->bindingCount; ++i) {
            if (r->bindings[i].group != expectedGroup) {
                err = std::string("unexpected group in ") + name;
                return false;
            }
            if (!seen.insert(r->bindings[i].binding).second) {
                err = std::string("duplicate binding in ") + name;
                return false;
            }
        }
        return true;
    };

    std::string err;
    if (!checkShader("battle/card.vert", true, err) ||
        !checkShader("battle/blob.frag", true, err) ||
        !checkShader("aa/native.comp", false, err)) {
        reportFail("shader_registry_reflection", err);
        runTest8_TerrainLodComputeCullAndDraw();
        return;
    }

    // Verify storage texture promotions made it into reflection metadata
    auto checkPromo = [](const char* shaderName, const char* varName, const char* expectedFmt,
                         std::string& errOut) -> bool {
        const ShaderReflection* r = findShaderReflection(shaderName);
        if (!r) {
            errOut = std::string("missing promo shader ") + shaderName;
            return false;
        }
        for (uint32_t i = 0; i < r->bindingCount; ++i) {
            if (r->bindings[i].kind == BindingKind::StorageTexture &&
                std::strcmp(r->bindings[i].name, varName) == 0) {
                if (std::strstr(r->bindings[i].detail, expectedFmt) != nullptr) {
                    return true;
                }
                errOut = std::string(shaderName) + "." + varName + " detail=" + r->bindings[i].detail +
                         " expected " + expectedFmt;
                return false;
            }
        }
        errOut = std::string("missing storage texture ") + varName + " in " + shaderName;
        return false;
    };

    if (!checkPromo("cinematic/ending_cloud_density.comp", "uDensity", "rgba16float", err) ||
        !checkPromo("field/continent_light.comp", "uShade", "rgba8unorm", err) ||
        !checkPromo("field/narshe_forms.comp", "uFormationOutput", "r32uint", err)) {
        reportFail("shader_registry_reflection", err);
        runTest8_TerrainLodComputeCullAndDraw();
        return;
    }

    // Check unrolled opening shaders have no binding_array details
    for (const char* openingName : {
             "opening/march_fx.frag",
             "opening/march_preview.frag",
             "opening/march_snowfall.frag",
             "opening/storm_clouds_native.frag",
         }) {
        const ShaderReflection* r = findShaderReflection(openingName);
        if (!r) {
            reportFail("shader_registry_reflection", std::string("missing ") + openingName);
            runTest8_TerrainLodComputeCullAndDraw();
            return;
        }
        for (uint32_t i = 0; i < r->bindingCount; ++i) {
            if (std::strchr(r->bindings[i].detail, '[') != nullptr) {
                reportFail("shader_registry_reflection",
                           std::string("unexpected array binding in ") + openingName + ": " +
                               r->bindings[i].name);
                runTest8_TerrainLodComputeCullAndDraw();
                return;
            }
        }
    }

    std::printf("  [registry] count=%u promos=3/3 opening_unrolled=4/4\n", count);
    reportPass("shader_registry_reflection");
    runTest8_TerrainLodComputeCullAndDraw();
}

// -----------------------------------------------------------------------------
// Test 8: terrain_lod_compute_cull_and_draw
// -----------------------------------------------------------------------------
void runTest8_TerrainLodComputeCullAndDraw() {
    auto dev = gSuite.ctx.device();
    auto q = gSuite.ctx.queue();

    gSuite.terrain.init(dev, 64u);

    // 1. Synthetic 32x32 RGBA16Float heightfield (h.r + h.g = 2.5)
    constexpr uint32_t kHW = 32u, kHH = 32u;
    auto heightTex = std::make_shared<Texture>(Texture::create(
        dev, TextureDesc{
                 .width = kHW,
                 .height = kHH,
                 .format = GlFormat::RGBA16F,
                 .sampled = true,
                 .copySrc = false,
                 .copyDst = true,
                 .label = "terrain_height",
             }));
    {
        std::vector<uint16_t> hf(kHW * kHH * 4u);
        const uint16_t hr = floatToHalf(2.0f);
        const uint16_t hg = floatToHalf(0.5f);
        const uint16_t h0 = floatToHalf(0.0f);
        const uint16_t h1 = floatToHalf(1.0f);
        for (uint32_t i = 0; i < kHW * kHH; ++i) {
            hf[i * 4u + 0u] = hr;
            hf[i * 4u + 1u] = hg;
            hf[i * 4u + 2u] = h0;
            hf[i * 4u + 3u] = h1;
        }
        heightTex->upload2D(q, hf.data(), 8u, 0, 0);
    }

    wgpu::SamplerDescriptor sd{};
    sd.magFilter = wgpu::FilterMode::Linear;
    sd.minFilter = wgpu::FilterMode::Linear;
    sd.addressModeU = wgpu::AddressMode::ClampToEdge;
    sd.addressModeV = wgpu::AddressMode::ClampToEdge;
    wgpu::Sampler heightSamp = dev.CreateSampler(&sd);

    // 2. Column-major ortho matrix covering x in [0, 110], y in [-10, 50], z in [0, 260].
    //    On a 4x4 grid with patchSize=64 (x,z in [0,256]):
    //      px=0 ([0,64]) & px=1 ([64,128]) overlap [0,110] -> 8 visible patches
    //      px=2 ([128,192]) & px=3 ([192,256]) strictly > 110 -> 8 culled patches
    auto makeOrtho = [](float l, float r, float b, float t, float n, float f, float out[16]) {
        std::fill(out, out + 16, 0.0f);
        out[0] = 2.0f / (r - l);
        out[5] = 2.0f / (t - b);
        out[10] = 2.0f / (f - n);
        out[12] = -(r + l) / (r - l);
        out[13] = -(t + b) / (t - b);
        out[14] = -(f + n) / (f - n);
        out[15] = 1.0f;
    };

    // Wait: terrain_lod.vert projects XZ horizontally onto NDC X,Z with Y=2.5 in NDC Y!
    // For top-down rendering into a 64x64 color target, map world X -> NDC X and world Z -> NDC Y!
    auto makeTopDownOrtho = [](float minX, float maxX, float minZ, float maxZ,
                               float minY, float maxY, float out[16]) {
        std::fill(out, out + 16, 0.0f);
        // col 0 (x -> clip.x)
        out[0] = 2.0f / (maxX - minX);
        // col 1 (y -> clip.z)
        out[6] = 2.0f / (maxY - minY);
        // col 2 (z -> clip.y)
        out[9] = 2.0f / (maxZ - minZ);
        // col 3 (translation)
        out[12] = -(maxX + minX) / (maxX - minX);
        out[13] = -(maxZ + minZ) / (maxZ - minZ);
        out[14] = -(maxY + minY) / (maxY - minY);
        out[15] = 1.0f;
    };

    TerrainCullParams cullP{};
    makeOrtho(0.0f, 110.0f, -10.0f, 50.0f, 0.0f, 260.0f, cullP.cullVP);
    cullP.camPos[0] = 0.0f;
    cullP.camPos[1] = 10.0f;
    cullP.camPos[2] = 0.0f;
    cullP.lodScale = 10.0f;
    cullP.patchOrigin[0] = 0.0f;
    cullP.patchOrigin[1] = 0.0f;
    cullP.patchSize = 64.0f;
    cullP.patchCount = 4u;
    cullP.minH = 0.0f;
    cullP.maxH = 16.0f;
    cullP.bendCenter[0] = 128.0f;
    cullP.bendCenter[1] = 128.0f;
    cullP.curvature = 0.0f;
    cullP.worldPx = 256.0f;
    cullP.stageEnabled = 0u;

    TerrainDrawParams drawP{};
    // Map full [0, 256] x [0, 256] XZ grid onto screen so culled right half stays black!
    makeTopDownOrtho(0.0f, 256.0f, 0.0f, 256.0f, -10.0f, 50.0f, drawP.viewProj);
    drawP.bendCenter[0] = 128.0f;
    drawP.bendCenter[1] = 128.0f;
    drawP.curvature = 0.0f;
    drawP.worldPx = 256.0f;

    // 3. Minimal fragment shader outputting solid bright green terrain
    constexpr const char* kFragWgsl = R"(
struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) vWorld: vec3<f32>,
};
@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let g = clamp(0.4 + 0.1 * in.vWorld.y, 0.0, 1.0);
    return vec4<f32>(0.1, g, 0.25, 1.0);
}
)";
    wgpu::ShaderSourceWGSL fSrc{};
    fSrc.code = kFragWgsl;
    wgpu::ShaderModuleDescriptor fSd{};
    fSd.nextInChain = &fSrc;
    fSd.label = "terrain_test_frag";
    wgpu::ShaderModule fragMod = dev.CreateShaderModule(&fSd);

    wgpu::BindGroupLayout drawBgl = gSuite.terrain.drawBindGroupLayout();
    wgpu::PipelineLayoutDescriptor pld{};
    pld.bindGroupLayoutCount = 1;
    pld.bindGroupLayouts = &drawBgl;
    wgpu::PipelineLayout pLayout = dev.CreatePipelineLayout(&pld);

    wgpu::ColorTargetState target{};
    target.format = wgpu::TextureFormat::RGBA8Unorm;
    wgpu::FragmentState fs{};
    fs.module = fragMod;
    fs.entryPoint = "fs_main";
    fs.targetCount = 1;
    fs.targets = &target;

    wgpu::RenderPipelineDescriptor rpd{};
    rpd.layout = pLayout;
    rpd.vertex.module = gSuite.terrain.vertexShaderModule();
    rpd.vertex.entryPoint = "vs_main";
    rpd.primitive.topology = wgpu::PrimitiveTopology::TriangleList;
    rpd.primitive.cullMode = wgpu::CullMode::None;
    rpd.fragment = &fs;
    wgpu::RenderPipeline renderPipe = dev.CreateRenderPipeline(&rpd);

    constexpr uint32_t kRT = 64u;
    auto colorTex = std::make_shared<Texture>(Texture::create(
        dev, TextureDesc{
                 .width = kRT,
                 .height = kRT,
                 .format = GlFormat::RGBA8,
                 .renderAttachment = true,
                 .sampled = false,
                 .copySrc = true,
                 .copyDst = false,
                 .label = "terrain_rt",
             }));

    // 4. Encode cull + draw all 7 LOD tiers
    gSuite.terrain.resetDrawArgs(q);
    auto enc = gSuite.ctx.createEncoder("test8_terrain");
    gSuite.terrain.dispatchCull(dev, q, enc, cullP, heightTex->defaultView(), heightSamp);

    {
        wgpu::RenderPassColorAttachment ca{};
        ca.view = colorTex->defaultView();
        ca.loadOp = wgpu::LoadOp::Clear;
        ca.storeOp = wgpu::StoreOp::Store;
        ca.clearValue = {0.0, 0.0, 0.0, 1.0};
        wgpu::RenderPassDescriptor rpDesc{};
        rpDesc.colorAttachmentCount = 1;
        rpDesc.colorAttachments = &ca;
        auto pass = enc.BeginRenderPass(&rpDesc);
        for (uint32_t t = 0; t < TerrainLodPipeline::kTierCount; ++t) {
            gSuite.terrain.drawTier(dev, q, pass, t, drawP, heightTex->defaultView(), heightSamp, renderPipe);
        }
        pass.End();
    }

    struct Test8Result {
        bool argsDone = false;
        bool imgDone = false;
        bool argsOk = false;
        bool imgOk = false;
        uint32_t visible = 0;
        uint32_t tiersUsed = 0;
        uint32_t nonZeroFirstInst = 0;
        uint32_t leftGreen = 0;
        uint32_t rightGreen = 0;
    };
    auto state = std::make_shared<Test8Result>();

    auto maybeFinish = [state, heightTex, colorTex]() {
        if (!state->argsDone || !state->imgDone) return;
        std::printf("  [terrain] visible=%u/16 tiersUsed=%u nonZeroFirstInst=%u leftGreen=%u rightGreen=%u\n",
                    state->visible, state->tiersUsed, state->nonZeroFirstInst,
                    state->leftGreen, state->rightGreen);
        if (!state->argsOk || !state->imgOk) {
            reportFail("terrain_lod_compute_cull_and_draw", "readback failed");
        } else if (state->visible != 8u) {
            reportFail("terrain_lod_compute_cull_and_draw",
                       "expected 8 visible patches, got " + std::to_string(state->visible));
        } else if (state->tiersUsed < 2u) {
            reportFail("terrain_lod_compute_cull_and_draw",
                       "expected >=2 LOD tiers used, got " + std::to_string(state->tiersUsed));
        } else if (state->nonZeroFirstInst != 0u) {
            reportFail("terrain_lod_compute_cull_and_draw", "firstInstance must remain 0");
        } else if (state->leftGreen == 0u || state->rightGreen != 0u) {
            reportFail("terrain_lod_compute_cull_and_draw",
                       "unexpected rasterized pixel coverage");
        } else {
            reportPass("terrain_lod_compute_cull_and_draw");
        }
        runTest9_BokehExtractCompaction();
    };

    const uint64_t argsSize = TerrainLodPipeline::kTierCount * sizeof(TerrainDrawIndirectArgs);
    // Copy drawArgs into a staging readback and submit together with render pass
    wgpu::CommandEncoder enc2 = gSuite.ctx.createEncoder("test8_read_img");
    gSuite.ctx.submit(enc);

    wgpu::CommandEncoder encArgs = gSuite.ctx.createEncoder("test8_read_args");
    ReadbackPool::readBuffer(
        dev, q, encArgs, gSuite.terrain.drawArgsBuffer(), 0, argsSize,
        [state, maybeFinish](bool ok, const std::vector<uint8_t>& d) {
            state->argsDone = true;
            state->argsOk = ok && d.size() == TerrainLodPipeline::kTierCount * sizeof(TerrainDrawIndirectArgs);
            if (state->argsOk) {
                std::array<TerrainDrawIndirectArgs, TerrainLodPipeline::kTierCount> args{};
                std::memcpy(args.data(), d.data(), d.size());
                for (uint32_t t = 0; t < TerrainLodPipeline::kTierCount; ++t) {
                    if (args[t].instanceCount > 0) {
                        ++state->tiersUsed;
                        state->visible += args[t].instanceCount;
                    }
                    if (args[t].firstInstance != 0) ++state->nonZeroFirstInst;
                }
            }
            maybeFinish();
        });

    ReadbackPool::readTexture2D(
        dev, q, enc2, *colorTex, 0, 0,
        [state, maybeFinish](bool ok, const std::vector<uint8_t>& d) {
            state->imgDone = true;
            state->imgOk = ok && d.size() >= kRT * kRT * 4u;
            if (state->imgOk) {
                for (uint32_t y = 0; y < kRT; ++y) {
                    for (uint32_t x = 0; x < kRT; ++x) {
                        const uint8_t g = d[(y * kRT + x) * 4u + 1u];
                        if (g > 120u) {
                            if (x < kRT / 2u) {
                                ++state->leftGreen;
                            } else if (x > (kRT * 5u) / 8u) {
                                ++state->rightGreen;
                            }
                        }
                    }
                }
            }
            maybeFinish();
        });
}

// -----------------------------------------------------------------------------
// Test 9: bokeh_extract_compaction_single_indirect
// -----------------------------------------------------------------------------
void runTest9_BokehExtractCompaction() {
    auto dev = gSuite.ctx.device();
    auto q = gSuite.ctx.queue();

    const std::string wgsl = readTextFile("/bokeh_extract_wgpu.comp.wgsl");
    if (wgsl.empty()) {
        reportFail("bokeh_extract_compaction_single_indirect", "failed to load /bokeh_extract_wgpu.comp.wgsl");
        finishSuite();
        return;
    }

    wgpu::ShaderSourceWGSL src{};
    src.code = wgsl.c_str();
    wgpu::ShaderModuleDescriptor sd{};
    sd.nextInChain = &src;
    sd.label = "bokeh_extract_wgpu";
    wgpu::ShaderModule mod = dev.CreateShaderModule(&sd);

    // 16x20 blocks = 320 blocks -> 2 workgroups of 256 invocations!
    constexpr uint32_t kBlocksX = 16u, kBlocksY = 20u;
    constexpr uint32_t kW = kBlocksX * 2u, kH = kBlocksY * 2u;  // 32x40

    struct alignas(16) BokehParams {
        uint32_t blocks[2];
        float minCoc;
        float _pad;
    } params{{kBlocksX, kBlocksY}, 1.0f, 0.0f};

    struct ExpectedSprite {
        float cx, cy, coc;
        float er, eg, eb;
    };
    const std::array<ExpectedSprite, 3> expected = {{
        {2.5f, 0.5f, 3.0f, 2.0f, 1.0f, 0.5f},     // WG 0: block (1, 0), pixel (2, 0)
        {20.5f, 10.5f, -4.0f, 0.5f, 3.0f, 1.0f},  // WG 0: block (10, 5), pixel (20, 10)
        {11.5f, 37.5f, 5.0f, 1.0f, 1.0f, 4.0f},   // WG 1: block (5, 18), pixel (11, 37)
    }};

    std::vector<uint16_t> srcData(kW * kH * 4u, floatToHalf(0.0f));
    std::vector<uint16_t> hiData(kW * kH * 4u, floatToHalf(0.0f));
    auto putPx = [&](uint32_t x, uint32_t y, float r, float g, float b, float coc) {
        const size_t base = (static_cast<size_t>(y) * kW + x) * 4u;
        srcData[base + 3u] = floatToHalf(coc);
        hiData[base + 0u] = floatToHalf(r);
        hiData[base + 1u] = floatToHalf(g);
        hiData[base + 2u] = floatToHalf(b);
        hiData[base + 3u] = floatToHalf(1.0f);
    };
    putPx(2, 0, 2.0f, 1.0f, 0.5f, 3.0f);
    putPx(20, 10, 0.5f, 3.0f, 1.0f, -4.0f);
    putPx(11, 37, 1.0f, 1.0f, 4.0f, 5.0f);
    // Add one sub-threshold pixel (|coc| < minCoc) that must be rejected
    putPx(0, 0, 5.0f, 5.0f, 5.0f, 0.5f);

    auto srcTex = std::make_shared<Texture>(Texture::create(
        dev, TextureDesc{
                 .width = kW,
                 .height = kH,
                 .format = GlFormat::RGBA16F,
                 .sampled = true,
                 .copySrc = false,
                 .copyDst = true,
                 .label = "bokeh_src",
             }));
    auto hiTex = std::make_shared<Texture>(Texture::create(
        dev, TextureDesc{
                 .width = kW,
                 .height = kH,
                 .format = GlFormat::RGBA16F,
                 .sampled = true,
                 .copySrc = false,
                 .copyDst = true,
                 .label = "bokeh_hi",
             }));
    srcTex->upload2D(q, srcData.data(), 8u, 0, 0);
    hiTex->upload2D(q, hiData.data(), 8u, 0, 0);

    auto paramsBuf = std::make_shared<Buffer>(Buffer::create(
        dev, {sizeof(BokehParams), wgpu::BufferUsage::Uniform | wgpu::BufferUsage::CopyDst, "bokeh_params"}));
    paramsBuf->upload(q, &params, sizeof(params));

    auto drawBuf = std::make_shared<Buffer>(Buffer::create(
        dev, {16u, wgpu::BufferUsage::Storage | wgpu::BufferUsage::Indirect | wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::CopySrc, "bokeh_draw_args"}));
    const uint32_t zeroDraw[4] = {0, 0, 0, 0};
    drawBuf->upload(q, zeroDraw, sizeof(zeroDraw));

    auto spritesBuf = std::make_shared<Buffer>(Buffer::create(
        dev, {16u * 16u, wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst | wgpu::BufferUsage::CopySrc, "bokeh_sprites"}));
    std::vector<uint8_t> zeroSprites(16u * 16u, 0);
    spritesBuf->upload(q, zeroSprites.data(), zeroSprites.size());

    std::array<wgpu::BindGroupLayoutEntry, 5> bglE{};
    bglE[0].binding = 0;
    bglE[0].visibility = wgpu::ShaderStage::Compute;
    bglE[0].buffer.type = wgpu::BufferBindingType::Uniform;
    bglE[1].binding = 1;
    bglE[1].visibility = wgpu::ShaderStage::Compute;
    bglE[1].texture.sampleType = wgpu::TextureSampleType::Float;
    bglE[1].texture.viewDimension = wgpu::TextureViewDimension::e2D;
    bglE[2].binding = 2;
    bglE[2].visibility = wgpu::ShaderStage::Compute;
    bglE[2].texture.sampleType = wgpu::TextureSampleType::Float;
    bglE[2].texture.viewDimension = wgpu::TextureViewDimension::e2D;
    bglE[3].binding = 3;
    bglE[3].visibility = wgpu::ShaderStage::Compute;
    bglE[3].buffer.type = wgpu::BufferBindingType::Storage;
    bglE[4].binding = 4;
    bglE[4].visibility = wgpu::ShaderStage::Compute;
    bglE[4].buffer.type = wgpu::BufferBindingType::Storage;

    wgpu::BindGroupLayoutDescriptor bgld{};
    bgld.entryCount = bglE.size();
    bgld.entries = bglE.data();
    wgpu::BindGroupLayout bgl = dev.CreateBindGroupLayout(&bgld);

    wgpu::PipelineLayoutDescriptor pld{};
    pld.bindGroupLayoutCount = 1;
    pld.bindGroupLayouts = &bgl;
    wgpu::PipelineLayout pLayout = dev.CreatePipelineLayout(&pld);

    wgpu::ComputePipelineDescriptor cpd{};
    cpd.layout = pLayout;
    cpd.compute.module = mod;
    cpd.compute.entryPoint = "main";
    wgpu::ComputePipeline pipe = dev.CreateComputePipeline(&cpd);

    std::array<wgpu::BindGroupEntry, 5> bgE{};
    bgE[0].binding = 0;
    bgE[0].buffer = paramsBuf->handle();
    bgE[0].size = sizeof(BokehParams);
    bgE[1].binding = 1;
    bgE[1].textureView = srcTex->defaultView();
    bgE[2].binding = 2;
    bgE[2].textureView = hiTex->defaultView();
    bgE[3].binding = 3;
    bgE[3].buffer = drawBuf->handle();
    bgE[3].size = 16u;
    bgE[4].binding = 4;
    bgE[4].buffer = spritesBuf->handle();
    bgE[4].size = 16u * 16u;

    wgpu::BindGroupDescriptor bgd{};
    bgd.layout = bgl;
    bgd.entryCount = bgE.size();
    bgd.entries = bgE.data();
    wgpu::BindGroup bg = dev.CreateBindGroup(&bgd);

    auto enc = gSuite.ctx.createEncoder("test9_bokeh");
    {
        auto cpass = enc.BeginComputePass();
        cpass.SetPipeline(pipe);
        cpass.SetBindGroup(0, bg);
        cpass.DispatchWorkgroups(2u, 1u, 1u);
        cpass.End();
    }
    gSuite.ctx.submit(enc);

    struct Test9Result {
        bool drawDone = false;
        bool sprDone = false;
        bool drawOk = false;
        bool sprOk = false;
        std::array<uint32_t, 4> drawArgs{};
        std::array<float, 24> sprites{};
    };
    auto res = std::make_shared<Test9Result>();

    auto maybeFinish = [res, expected, srcTex, hiTex, paramsBuf, drawBuf, spritesBuf]() {
        if (!res->drawDone || !res->sprDone) return;
        std::printf("  [bokeh] drawArgs=(%u,%u,%u,%u)\n",
                    res->drawArgs[0], res->drawArgs[1], res->drawArgs[2], res->drawArgs[3]);
        if (!res->drawOk || !res->sprOk) {
            reportFail("bokeh_extract_compaction_single_indirect", "readback failed");
            finishSuite();
            return;
        }
        if (res->drawArgs[0] != 4u || res->drawArgs[1] != 3u ||
            res->drawArgs[2] != 0u || res->drawArgs[3] != 0u) {
            reportFail("bokeh_extract_compaction_single_indirect", "unexpected DrawIndirect args");
            finishSuite();
            return;
        }
        std::array<bool, 3> matched{};
        for (uint32_t s = 0; s < 3u; ++s) {
            const float* p = &res->sprites[s * 8u];
            std::printf("  [bokeh] sprite[%u] ctr=(%.1f,%.1f) coc=%.1f e=(%.1f,%.1f,%.1f)\n",
                        s, p[0], p[1], p[2], p[4], p[5], p[6]);
            for (uint32_t e = 0; e < 3u; ++e) {
                if (!matched[e] &&
                    nearFloat(p[0], expected[e].cx) && nearFloat(p[1], expected[e].cy) &&
                    nearFloat(p[2], expected[e].coc) && nearFloat(p[4], expected[e].er) &&
                    nearFloat(p[5], expected[e].eg) && nearFloat(p[6], expected[e].eb)) {
                    matched[e] = true;
                    break;
                }
            }
        }
        if (matched[0] && matched[1] && matched[2]) {
            reportPass("bokeh_extract_compaction_single_indirect");
        } else {
            reportFail("bokeh_extract_compaction_single_indirect", "compacted sprites did not match expected set");
        }
        finishSuite();
    };

    auto encD = gSuite.ctx.createEncoder("test9_read_draw");
    ReadbackPool::readBuffer(
        dev, q, encD, *drawBuf, 0, 16u,
        [res, maybeFinish](bool ok, const std::vector<uint8_t>& d) {
            res->drawDone = true;
            res->drawOk = ok && d.size() == 16u;
            if (res->drawOk) std::memcpy(res->drawArgs.data(), d.data(), 16u);
            maybeFinish();
        });

    auto encS = gSuite.ctx.createEncoder("test9_read_sprites");
    ReadbackPool::readBuffer(
        dev, q, encS, *spritesBuf, 0, 96u,
        [res, maybeFinish](bool ok, const std::vector<uint8_t>& d) {
            res->sprDone = true;
            res->sprOk = ok && d.size() == 96u;
            if (res->sprOk) std::memcpy(res->sprites.data(), d.data(), 96u);
            maybeFinish();
        });
}

}  // namespace

int main() {
    if (!SDL_Init(SDL_INIT_VIDEO)) {
        std::printf("TEST_FAIL sdl_init: %s\n", SDL_GetError());
        return 1;
    }

    gSuite.ctx.initAsync(nullptr, [](bool ok, const std::string& err) {
        if (!ok) {
            std::printf("TEST_FAIL wgpu_init: %s\n", err.c_str());
            std::fflush(stdout);
            return;
        }
        runTest7_ShaderRegistryReflection();
    });

    return 0;
}
