#include "upscale-part.hpp"
#include "upscale/cloud-mask.hpp"
#include "upscale/vendor-part.hpp"
#include "pipeline.hpp"
#include "timing.hpp"
#include <algorithm>
#include <array>
#include <stdexcept>
#include <utility>

namespace engine::gpu::d3d12 {
namespace {
constexpr auto pixel = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
constexpr auto compute = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
constexpr auto writable = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
constexpr UINT CLOUD_BASE = 16, CLOUD_SLOTS = CloudMask::SLOTS;
struct BridgeConstants {
    std::array<unsigned, 2> render, output;
    unsigned fromFsr, photometric;
    std::array<unsigned, 2> padding{};
};
static_assert(sizeof(BridgeConstants) == 32);
struct Refused : std::runtime_error { using std::runtime_error::runtime_error; };
// Constructed exactly once by the optional Pipeline factory. This object
// remains immutable after creation and survives replacement of every view.
class Shared final : public UpscaleShared, public std::enable_shared_from_this<Shared> {
  public:
    Context* const context;
    const bool photometric;
    ComPtr<ID3D12RootSignature> composeRoot, finishRoot;
    Pipeline composeProgram, snapshotProgram, displayProgram, linearProgram, compositeProgram, reactiveProgram,
             reflectionMaskProgram, reflectionSnapshotProgram;
    CloudMaskPrograms clouds;
    std::shared_ptr<const Fsr31::Programs> fsr;
    UpscaleReason failure = UpscaleReason::none;
    std::string detail;
    bool fatal = false, portableUnavailable = false;
    Shared(Context& gpu, const std::filesystem::path& directory, bool exposed) : context(&gpu), photometric(exposed) {
        try {
            for (const auto* name : {"upscale-bridge-vs.dxil", "upscale-finish-ps.dxil", "upscale-finish-linear-ps.dxil"})
                if (!std::filesystem::is_regular_file(directory / name)) {
                    fail(UpscaleReason::programMissing, std::string("Upscale program missing: ") + name, true); return;
                }
            D3D12_ROOT_PARAMETER constants{};
            constants.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
            constants.Constants = {1, 0, sizeof(BridgeConstants) / 4};
            const D3D12_DESCRIPTOR_RANGE finishSources{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 3, 0, 0, 0};
            finishRoot = signature(*gpu.gpu.Get(), std::array{descriptor(D3D12_ROOT_PARAMETER_TYPE_CBV, 0), constants,
                table(finishSources), descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 4)}, {});
            const Shader vs(directory / "upscale-bridge-vs.dxil"), ps(directory / "upscale-finish-ps.dxil"), linear(directory / "upscale-finish-linear-ps.dxil");
            auto draw = graphics(finishRoot.Get(), vs, ps.code(), true, true);
            draw.NumRenderTargets = 1; draw.RTVFormats[0] = OUTPUT_FORMAT;
            displayProgram = build(gpu, draw);
            draw.PS = linear.code(); draw.RTVFormats[0] = HDR_FORMAT;
            linearProgram = build(gpu, draw);
            for (const auto* name : {"upscale-composite.dxil", "upscale-reactive.dxil", "upscale-snapshot.dxil",
                                     "upscale-reflection-mask.dxil", "upscale-reflection-snapshot.dxil",
                                     "upscale-cloud-picture.dxil", "upscale-cloud-mask.dxil"})
                if (!std::filesystem::is_regular_file(directory / name)) {
                    portableUnavailable = true;
                    fail(UpscaleReason::programMissing, std::string("Upscale program missing: ") + name); return;
                }
            draw.RTVFormats[0] = DXGI_FORMAT_R8G8_UNORM;
            auto& merge = draw.BlendState.RenderTarget[0];
            merge.BlendEnable = TRUE;
            merge.SrcBlend = merge.DestBlend = merge.SrcBlendAlpha = merge.DestBlendAlpha = D3D12_BLEND_ONE;
            merge.BlendOp = merge.BlendOpAlpha = D3D12_BLEND_OP_MAX;
            const Shader composite(directory / "upscale-composite.dxil"), reactive(directory / "upscale-reactive.dxil");
            draw.PS = composite.code(); compositeProgram = build(gpu, draw);
            draw.PS = reactive.code(); reactiveProgram = build(gpu, draw);
            clouds.create(gpu, directory, draw);
            const Shader reflectionMask(directory / "upscale-reflection-mask.dxil");
            draw.PS = reflectionMask.code(); reflectionMaskProgram = build(gpu, draw);
            const Shader reflectionSnapshot(directory / "upscale-reflection-snapshot.dxil");
            draw.PS = reflectionSnapshot.code(); draw.RTVFormats[0] = HDR_FORMAT;
            draw.BlendState.RenderTarget[0].BlendEnable = FALSE;
            draw.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_RED |
                D3D12_COLOR_WRITE_ENABLE_GREEN | D3D12_COLOR_WRITE_ENABLE_BLUE;
            reflectionSnapshotProgram = build(gpu, draw);
            if (!std::filesystem::is_regular_file(directory / "upscale-compose.dxil")) {
                portableUnavailable = true;
                fail(UpscaleReason::programMissing, "Upscale program missing: upscale-compose.dxil"); return;
            }
            const D3D12_DESCRIPTOR_RANGE sources{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 2, 0, 0, 0};
            const D3D12_DESCRIPTOR_RANGE destination{D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0, 0, 0};
            composeRoot = signature(*gpu.gpu.Get(), std::array{descriptor(D3D12_ROOT_PARAMETER_TYPE_CBV, 0), constants, table(sources), table(destination)}, {});
            const Shader cs(directory / "upscale-compose.dxil");
            D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
            desc.pRootSignature = composeRoot.Get(); desc.CS = cs.code();
            composeProgram = build(gpu, desc, "Create upscale composed input");
            const Shader capture(directory / "upscale-snapshot.dxil");
            desc.CS = capture.code();
            snapshotProgram = build(gpu, desc, "Create upscale composite snapshot");
            // Presence prepares programs and format support even while off;
            // only prepare() allocates a view's active graph images.
            fsr = Fsr31::preparePrograms(gpu, directory);
            const auto preparation = Fsr31::programState(*fsr);
            if (preparation.state == Fsr31::Preparation::State::failed) {
                portableUnavailable = true;
                fail(preparation.reason, preparation.detail);
            }
        } catch (const DeviceLost&) { throw; }
          catch (const std::bad_alloc&) { portableUnavailable = true; fail(UpscaleReason::memoryRefused, "Upscale bridge program preparation", !linearProgram); }
          catch (const std::exception& e) { portableUnavailable = true; fail(UpscaleReason::evaluationFailed, e.what(), !linearProgram); }
    }
    std::unique_ptr<UpscalePart> makeView() const override;
  private:
    void fail(UpscaleReason reason, std::string why, bool permanent = false) {
        failure = reason; detail = std::move(why); fatal |= permanent;
    }
};

class Bridge final : public UpscalePart {
    struct Images {
        Extent render{}, output{};
        Resource color, masks, result, snapshot;
        Descriptors heap, rtvs;
        CloudMask::Storage clouds;
        std::uint64_t bytes = 0;
    };
    std::shared_ptr<const Shared> shared;
    Context* const context;
    const bool photometric;
    std::unique_ptr<Fsr31> fsr;
    Inputs inputs;
    Descriptors spatialHeap;
    std::unique_ptr<Images> images;
    CloudMask cloudMask;
    struct Retired {
        UINT64 serial;
        std::unique_ptr<Images> images;
        Inputs inputs;
        Descriptors spatial;
    };
    std::vector<Retired> retired;
    UpscaleReason failure = UpscaleReason::none;
    std::string detail;
    const bool fatal, portableUnavailable;
    bool bound = false, compositeSnapshot = false;
    Extent requestedRender{}, requestedOutput{};
    void collect() {
        if (retired.empty()) return;
        std::erase_if(retired, [&](const Retired& r) { return context->finished(r.serial); });
    }
    void fail(UpscaleReason reason, std::string why) {
        if (fsr) fsr->release();
        if (images) retired.push_back({context->latest(), std::move(images), {}, {}});
        cloudMask.clear();
        failure = reason; detail = std::move(why);
        collect();
    }
    static void srv(ID3D12Device& gpu, const Resource& image, const Descriptors& heap, UINT index) {
        gpu.CreateShaderResourceView(image.Get(), nullptr, heap.cpu(index));
    }
    void finish(List& list, const Descriptors& heap, UINT first, Extent render, Extent output,
                bool fromFsr, GpuAddress frame, D3D12_CPU_DESCRIPTOR_HANDLE target, bool linear, GpuAddress exposure) {
        const TimedPass pass(list, "Upscale spatial finish");
        ID3D12DescriptorHeap* heaps[]{heap.get()};
        list.SetDescriptorHeaps(1, heaps);
        list.SetGraphicsRootSignature(shared->finishRoot.Get());
        list.SetPipelineState(linear ? shared->linearProgram.Get() : shared->displayProgram.Get());
        list.SetGraphicsRootConstantBufferView(0, frame);
        const BridgeConstants c{{render.width, render.height}, {output.width, output.height}, unsigned(fromFsr), unsigned(photometric), {}};
        list.SetGraphicsRoot32BitConstants(1, sizeof(c) / 4, &c, 0);
        list.SetGraphicsRootDescriptorTable(2, heap.gpu(first));
        if (linear)
            list.SetGraphicsRootShaderResourceView(3, exposure);
        const D3D12_VIEWPORT viewport{0, 0, float(output.width), float(output.height), 0, 1};
        const D3D12_RECT scissor{0, 0, LONG(output.width), LONG(output.height)};
        list.RSSetViewports(1, &viewport); list.RSSetScissorRects(1, &scissor);
        list.OMSetRenderTargets(1, &target, FALSE, nullptr);
        list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        list.DrawInstanced(3, 1, 0, 0);
    }
    void maskDraw(List& list, ID3D12PipelineState* program, UINT first, GpuAddress frame,
                  std::array<unsigned, 4> rectangle, bool saveReflection = false) {
        ID3D12DescriptorHeap* heaps[]{images->heap.get()};
        list.SetDescriptorHeaps(1, heaps);
        list.SetGraphicsRootSignature(shared->finishRoot.Get());
        list.SetPipelineState(program);
        list.SetGraphicsRootConstantBufferView(0, frame);
        const BridgeConstants c{{images->render.width, images->render.height}, {images->output.width, images->output.height}, 1, unsigned(photometric), {}};
        list.SetGraphicsRoot32BitConstants(1, sizeof(c) / 4, &c, 0);
        list.SetGraphicsRootDescriptorTable(2, images->heap.gpu(first));
        const D3D12_VIEWPORT viewport{0, 0, float(images->render.width), float(images->render.height), 0, 1};
        const D3D12_RECT scissor{LONG(rectangle[0]), LONG(rectangle[1]), LONG(rectangle[0] + rectangle[2]), LONG(rectangle[1] + rectangle[3])};
        list.RSSetViewports(1, &viewport); list.RSSetScissorRects(1, &scissor);
        const auto target = images->rtvs.cpu(saveReflection ? 2 : 0);
        list.OMSetRenderTargets(1, &target, FALSE, nullptr);
        list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        list.DrawInstanced(3, 1, 0, 0);
    }
  public:
    explicit Bridge(std::shared_ptr<const Shared> prepared)
        : shared(std::move(prepared)), context(shared->context), photometric(shared->photometric),
          failure(shared->failure), detail(shared->detail), fatal(shared->fatal),
          portableUnavailable(shared->portableUnavailable) {}
    ~Bridge() override {
        if (context) {
            try { context->wait(context->latest()); } catch (...) {}
        }
    }
    void prepareSpatial(const Inputs& in) override {
        const bool same = inputs.color.Get() == in.color.Get() && inputs.motion.Get() == in.motion.Get() &&
                          inputs.depth.Get() == in.depth.Get() && inputs.reflection.Get() == in.reflection.Get();
        const bool empty = !in.color && !in.motion && !in.depth;
        // Off visits this with empty inputs every frame. Reusing the accepted
        // handles (including the empty binding) touches no allocation/retirement.
        if (fatal || (same && (bound || empty))) return;
        collect();
        release();
        if (empty) {
            if (spatialHeap.get()) retired.push_back({context->latest(), {}, std::move(inputs), std::move(spatialHeap)});
            inputs = {}; bound = false; collect(); return;
        }
        if (!in.color || !in.motion || !in.depth || in.color->GetDesc().SampleDesc.Count != 1)
            throw std::invalid_argument("Upscale scene attachments require one sample");
        try {
        Descriptors heap;
        heap.create(*context->gpu.Get(), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 3);
        srv(*context->gpu.Get(), in.color, heap, 0); srv(*context->gpu.Get(), in.motion, heap, 1); srv(*context->gpu.Get(), in.color, heap, 2);
        if (spatialHeap.get()) retired.push_back({context->latest(), {}, std::move(inputs), std::move(spatialHeap)});
        spatialHeap = std::move(heap); inputs = in; bound = true;
        } catch (const DeviceLost&) { throw; }
          catch (const std::bad_alloc&) { bound = false; fail(UpscaleReason::memoryRefused, "Upscale spatial input descriptors"); }
          catch (const std::exception& e) { bound = false; fail(UpscaleReason::evaluationFailed, e.what()); }
    }
    void prepare(Extent render, Extent output, std::uint64_t budget, bool snapshot) override {
        collect();
        if (fatal || portableUnavailable || !bound) return;
        const bool same = requestedRender == render && requestedOutput == output && compositeSnapshot == snapshot;
        if (same && (images || failure != UpscaleReason::none)) return;
        if (!same) { release(); requestedRender = render; requestedOutput = output; compositeSnapshot = snapshot; }
        try {
            if (!fsr) fsr = std::make_unique<Fsr31>(shared->fsr);
            const auto preparation = fsr->preparation();
            if (preparation.state == Fsr31::Preparation::State::failed) { fail(preparation.reason, preparation.detail); return; }
            const auto required = upscaling::memory(render, output, UpscaleFormatTier::narrow, compositeSnapshot).totalBytes;
            if (required > budget) { fail(UpscaleReason::memoryBudget, upscaling::budgetDetail("Upscale view", required, budget)); return; }
            std::uint64_t bridgeRetiring = 0;
            for (const auto& r : retired) if (r.images) bridgeRetiring += r.images->bytes;
            const auto retiring = fsr->bytes() + bridgeRetiring;
            if (retiring > budget - required) return;
            auto next = std::make_unique<Images>();
            next->render = render; next->output = output;
            const auto texture = [&](Resource& destination, Extent size, DXGI_FORMAT format, D3D12_RESOURCE_FLAGS flags, const wchar_t* name) {
                const auto desc = imageDesc(size.width, size.height, format, flags);
                const auto bytes = context->gpu->GetResourceAllocationInfo(0, 1, &desc).SizeInBytes;
                if (bytes > budget - retiring - next->bytes) throw std::length_error("Upscale bridge aligned allocation exceeds view budget");
                D3D12_CLEAR_VALUE clear{}; clear.Format = format;
                destination = context->tryCreate(desc, compute, D3D12_HEAP_TYPE_DEFAULT, name,
                    flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET ? &clear : nullptr);
                if (!destination) {
                    std::string label; // The names above are plain ASCII.
                    for (const wchar_t* letter = name; *letter; ++letter) label += static_cast<char>(*letter);
                    throw Refused("The graphics card refused " + label);
                }
                next->bytes += bytes;
            };
            texture(next->color, render, HDR_FORMAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, L"Upscale composed color");
            if (compositeSnapshot)
                texture(next->snapshot, render, HDR_FORMAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, L"Upscale composite snapshot");
            texture(next->result, output, HDR_FORMAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, L"Upscale sharp result");
            texture(next->masks, output, DXGI_FORMAT_R8G8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, L"Upscale reactive/transparency mask");
            if (compositeSnapshot) {
                const auto allocated = next->clouds.allocate(*context, budget - retiring - next->bytes);
                if (allocated == CloudMask::AllocResult::overBudget)
                    throw std::length_error("Upscale cloud constants exceed view budget");
                if (allocated == CloudMask::AllocResult::refused)
                    throw Refused("The graphics card refused Upscale cloud constants");
                next->bytes += next->clouds.bytes;
            }
            next->heap.create(*context->gpu.Get(), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                              compositeSnapshot ? CLOUD_BASE + FRAME_COUNT * CLOUD_SLOTS : 6);
            srv(*context->gpu.Get(), inputs.color, next->heap, 0); srv(*context->gpu.Get(), inputs.motion, next->heap, 1);
            context->gpu->CreateUnorderedAccessView(next->color.Get(), nullptr, nullptr, next->heap.cpu(2));
            srv(*context->gpu.Get(), inputs.color, next->heap, 3); srv(*context->gpu.Get(), inputs.motion, next->heap, 4); srv(*context->gpu.Get(), next->result, next->heap, 5);
            if (compositeSnapshot) {
                context->gpu->CreateUnorderedAccessView(next->snapshot.Get(), nullptr, nullptr, next->heap.cpu(6));
                srv(*context->gpu.Get(), inputs.color, next->heap, 7); srv(*context->gpu.Get(), inputs.motion, next->heap, 8);
                srv(*context->gpu.Get(), next->snapshot, next->heap, 9);
                if (inputs.reflection) {
                    srv(*context->gpu.Get(), inputs.reflection, next->heap, 10);
                    srv(*context->gpu.Get(), inputs.motion, next->heap, 11);
                    srv(*context->gpu.Get(), next->snapshot, next->heap, 12);
                    // The save draw attaches snapshot, so none of its descriptors
                    // may sample it. The unused third input aliases reflection.
                    srv(*context->gpu.Get(), inputs.reflection, next->heap, 13);
                    srv(*context->gpu.Get(), inputs.motion, next->heap, 14);
                    srv(*context->gpu.Get(), inputs.reflection, next->heap, 15);
                }
                next->clouds.bindStatic(*context->gpu.Get(), next->heap, CLOUD_BASE, *next->snapshot.Get(), *inputs.motion.Get());
            }
            next->rtvs.create(*context->gpu.Get(), D3D12_DESCRIPTOR_HEAP_TYPE_RTV, compositeSnapshot ? 3 : 2);
            context->gpu->CreateRenderTargetView(next->masks.Get(), nullptr, next->rtvs.cpu(0));
            context->gpu->CreateRenderTargetView(next->result.Get(), nullptr, next->rtvs.cpu(1));
            if (compositeSnapshot)
                context->gpu->CreateRenderTargetView(next->snapshot.Get(), nullptr, next->rtvs.cpu(2));
            if (!fsr->prepare(render, output, budget - next->bytes - bridgeRetiring)) {
                const auto ready = fsr->preparation();
                if (ready.state == Fsr31::Preparation::State::failed) fail(ready.reason, ready.detail);
                return;
            }
            fsr->bindInputs({next->color, inputs.depth, inputs.motion, next->masks, next->result, {}});
            images = std::move(next);
        } catch (const DeviceLost&) { throw; }
          catch (const Refused& e) { fail(UpscaleReason::memoryRefused, e.what()); }
          catch (const std::bad_alloc&) { fail(UpscaleReason::memoryRefused, "Upscale bridge setup has no CPU memory for its descriptors"); }
          catch (const std::length_error& e) { fail(UpscaleReason::memoryBudget, e.what()); }
          catch (const std::exception& e) { fail(UpscaleReason::evaluationFailed, e.what()); }
    }
    Status status() override {
        collect();
        Status s;
        s.spatialReady = bound && shared->finishRoot && !fatal;
        s.bytes = fsr ? fsr->bytes() : 0;
        for (const auto& r : retired) if (r.images) s.bytes += r.images->bytes;
        if (images) { s.bytes += images->bytes; s.render = images->render; s.output = images->output; }
        s.reason = failure; s.detail = detail;
        s.state = failure != UpscaleReason::none ? Status::State::failed : images ? Status::State::ready : requestedOutput.width ? Status::State::preparing : Status::State::empty;
        return s;
    }
    std::uint64_t bytes() const noexcept override {
        std::uint64_t total = fsr ? fsr->bytes() : 0;
        if (images) total += images->bytes;
        for (const auto& r : retired) if (r.images && !context->finished(r.serial)) total += r.images->bytes;
        return total;
    }
    void beginMasks(List& list) override {
        if (!images) throw std::logic_error("Upscale masks are not ready");
        cloudMask.beginFrame();
        transition(list, *images->masks.Get(), compute, D3D12_RESOURCE_STATE_RENDER_TARGET);
        constexpr float zero[4]{};
        list.ClearRenderTargetView(images->rtvs.cpu(0), zero, 0, nullptr);
    }
    D3D12_CPU_DESCRIPTOR_HANDLE maskView() const override { return images ? images->rtvs.cpu(0) : D3D12_CPU_DESCRIPTOR_HANDLE{}; }
    void snapshot(List& list, GpuAddress frame) override {
        if (!images || !images->snapshot) throw std::logic_error("Upscale composite snapshot is not ready");
        const TimedPass pass(list, "Upscale composite snapshot");
        constexpr auto drawing = D3D12_RESOURCE_STATE_RENDER_TARGET;
        transition(list, *inputs.color.Get(), drawing, compute);
        transition(list, *inputs.motion.Get(), drawing, compute);
        transition(list, *images->snapshot.Get(), compute, writable);
        ID3D12DescriptorHeap* heaps[]{images->heap.get()}; list.SetDescriptorHeaps(1, heaps);
        list.SetComputeRootSignature(shared->composeRoot.Get()); list.SetPipelineState(shared->snapshotProgram.Get());
        list.SetComputeRootConstantBufferView(0, frame);
        const BridgeConstants c{{images->render.width, images->render.height}, {images->output.width, images->output.height}, 1, unsigned(photometric), {}};
        list.SetComputeRoot32BitConstants(1, sizeof(c) / 4, &c, 0);
        list.SetComputeRootDescriptorTable(2, images->heap.gpu(0)); list.SetComputeRootDescriptorTable(3, images->heap.gpu(6));
        list.Dispatch((images->render.width + 7) / 8, (images->render.height + 7) / 8, 1);
        transition(list, *images->snapshot.Get(), writable, compute);
        transition(list, *inputs.color.Get(), compute, drawing);
        transition(list, *inputs.motion.Get(), compute, drawing);
    }
    void composite(List& list, GpuAddress frame) override {
        if (!images || !images->snapshot) throw std::logic_error("Upscale composite snapshot is not ready");
        const TimedPass pass(list, "Upscale composite masks");
        constexpr auto drawing = D3D12_RESOURCE_STATE_RENDER_TARGET;
        transition(list, *inputs.color.Get(), drawing, pixel);
        transition(list, *inputs.motion.Get(), drawing, pixel);
        transition(list, *images->snapshot.Get(), compute, pixel);
        maskDraw(list, shared->compositeProgram.Get(), 7, frame, {0, 0, images->render.width, images->render.height});
        transition(list, *inputs.color.Get(), pixel, drawing);
        transition(list, *inputs.motion.Get(), pixel, drawing);
        transition(list, *images->snapshot.Get(), pixel, compute);
    }
    bool prepareClouds(const CloudInputs& in) override {
        return cloudMask.prepare(in, images ? &images->clouds : nullptr, images && images->snapshot);
    }
    bool clouds(List& list, UINT flight, bool cut) override {
        return cloudMask.record(*context, list, shared->clouds, images ? &images->clouds : nullptr,
                                images ? &images->heap : nullptr, images ? images->snapshot.Get() : nullptr,
                                inputs.motion.Get(), images ? images->rtvs.cpu(0) : D3D12_CPU_DESCRIPTOR_HANDLE{},
                                images ? images->render : Extent{}, flight, cut);
    }
    void reactive(List& list, GpuAddress frame, std::array<unsigned, 4> rectangle) override {
        if (!images || !rectangle[2] || !rectangle[3]) return;
        const TimedPass pass(list, "Upscale compositor coverage");
        maskDraw(list, shared->reactiveProgram.Get(), 3, frame, rectangle);
    }
    void reflectionMask(List& list, GpuAddress frame) override {
        if (!images || !images->snapshot || !inputs.reflection) throw std::logic_error("Upscale reflection snapshot is not ready");
        const TimedPass pass(list, "Upscale reflection masks");
        transition(list, *inputs.motion.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, pixel);
        transition(list, *images->snapshot.Get(), compute, pixel);
        maskDraw(list, shared->reflectionMaskProgram.Get(), 10, frame, {0, 0, images->render.width, images->render.height});
        transition(list, *inputs.motion.Get(), pixel, D3D12_RESOURCE_STATE_RENDER_TARGET);
        transition(list, *images->snapshot.Get(), pixel, compute);
    }
    void reflectionSnapshot(List& list, GpuAddress frame) override {
        if (!images || !images->snapshot || !inputs.reflection) throw std::logic_error("Upscale reflection snapshot is not ready");
        const TimedPass pass(list, "Upscale reflection snapshot");
        transition(list, *inputs.motion.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, pixel);
        transition(list, *images->snapshot.Get(), compute, D3D12_RESOURCE_STATE_RENDER_TARGET);
        maskDraw(list, shared->reflectionSnapshotProgram.Get(), 13, frame, {0, 0, images->render.width, images->render.height}, true);
        transition(list, *images->snapshot.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, compute);
        transition(list, *inputs.motion.Get(), pixel, D3D12_RESOURCE_STATE_RENDER_TARGET);
    }
    Ticket encode(List& list, upscaling::fsr31::Constants constants, GpuAddress frame,
                  D3D12_CPU_DESCRIPTOR_HANDLE target, bool linear, UINT flight,
                  GpuAddress exposure) override {
        if (!images || failure != UpscaleReason::none) throw std::logic_error("Upscale graph not prepared");
        if (linear && !exposure) throw std::invalid_argument("Linear upscale finish requires exposure state");
        transition(list, *inputs.color.Get(), pixel, compute);
        transition(list, *inputs.motion.Get(), pixel, compute);
        transition(list, *inputs.depth.Get(), D3D12_RESOURCE_STATE_DEPTH_WRITE, compute);
        transition(list, *images->color.Get(), compute, writable);
        transition(list, *images->masks.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, compute);
        {
            const TimedPass pass(list, "Upscale compose");
            ID3D12DescriptorHeap* heaps[]{images->heap.get()}; list.SetDescriptorHeaps(1, heaps);
            list.SetComputeRootSignature(shared->composeRoot.Get()); list.SetPipelineState(shared->composeProgram.Get());
            list.SetComputeRootConstantBufferView(0, frame);
            const BridgeConstants c{{images->render.width, images->render.height}, {images->output.width, images->output.height}, 1, unsigned(photometric), {}};
            list.SetComputeRoot32BitConstants(1, sizeof(c) / 4, &c, 0);
            list.SetComputeRootDescriptorTable(2, images->heap.gpu(0)); list.SetComputeRootDescriptorTable(3, images->heap.gpu(2));
            list.Dispatch((images->render.width + 7) / 8, (images->render.height + 7) / 8, 1);
        }
        transition(list, *images->color.Get(), writable, compute);
        transition(list, *images->result.Get(), compute, writable);
        const auto ticket = fsr->encode(list, constants, flight);
        transition(list, *inputs.color.Get(), compute, pixel);
        transition(list, *inputs.motion.Get(), compute, pixel);
        transition(list, *inputs.depth.Get(), compute, D3D12_RESOURCE_STATE_DEPTH_WRITE);
        transition(list, *images->result.Get(), compute, pixel);
        finish(list, images->heap, 3, images->render, images->output, true, frame, target, linear, exposure);
        transition(list, *images->result.Get(), pixel, compute);
        return ticket;
    }
    void spatial(List& list, Extent render, Extent output, GpuAddress frame,
                 D3D12_CPU_DESCRIPTOR_HANDLE target, bool linear, GpuAddress exposure) override {
        if (!bound || fatal) throw std::logic_error("Upscale spatial finish not prepared");
        if (linear && !exposure) throw std::invalid_argument("Linear upscale finish requires exposure state");
        finish(list, spatialHeap, 0, render, output, false, frame, target, linear, exposure);
    }
    void submitted(Ticket ticket, UINT64 serial) override {
        fsr->submitted(ticket, serial);
        cloudMask.submitted();
    }
    void discarded(Ticket ticket) override { fsr->discarded(ticket); cloudMask.discarded(); }
    void reset() override { if (fsr) fsr->reset(); cloudMask.reset(); }
    void release() override {
        // The ordinary off/spatial frame is a handful of comparisons. Pending
        // retirements are collected by status(), not by this idle path.
        if (!images && !requestedRender.width && !requestedOutput.width &&
            (failure == UpscaleReason::none || fatal || portableUnavailable)) return;
        if (fsr) fsr->release();
        if (images) retired.push_back({context->latest(), std::move(images), {}, {}});
        cloudMask.clear();
        requestedRender = {}; requestedOutput = {};
        if (!fatal && !portableUnavailable) { failure = UpscaleReason::none; detail.clear(); }
        collect();
    }
    ID3D12Resource* result() const override { return images ? images->result.Get() : nullptr; }
    D3D12_CPU_DESCRIPTOR_HANDLE resultView() const override { return images ? images->rtvs.cpu(1) : D3D12_CPU_DESCRIPTOR_HANDLE{}; }
};
std::unique_ptr<UpscalePart> Shared::makeView() const {
    return std::make_unique<Bridge>(shared_from_this());
}

} // namespace
} // namespace engine::gpu::d3d12

extern "C" { extern const int raysynapse_upscaling; }
const int raysynapse_upscaling = [] {
    engine::gpu::d3d12::makeUpscale = [](engine::gpu::d3d12::Context& context, const std::filesystem::path& directory,
                                       bool photometric) -> std::shared_ptr<const engine::gpu::d3d12::UpscaleShared> {
        return engine::gpu::d3d12::upscale::vendor::wrapShared(
            std::make_shared<engine::gpu::d3d12::Shared>(context, directory, photometric), context, directory, photometric);
    };
    return 1;
}();
