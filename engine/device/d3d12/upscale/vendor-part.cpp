#include "vendor-part.hpp"
#include "cloud-mask.hpp"
#include "transport-owner.hpp"
#include "vendor-state.hpp"
#include "../pipeline.hpp"
#include "../timing.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace engine::gpu::d3d12::upscale::vendor {
namespace {
constexpr auto pixel = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
constexpr auto compute = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
constexpr auto writable = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
// Vendor heap layout (AMD snapshot): 0..10 core/masks/exposure, 11..14 composite,
// 15..20 reflections, 21..47 per-flight clouds (FRAME_COUNT * CloudMask::SLOTS).
constexpr UINT CLOUD_BASE = 21;
struct Constants {
    std::array<unsigned, 2> render, output;
    std::array<float, 2> depth{}, jitter{};
    unsigned invertedDepth = 0;
    std::array<unsigned, 3> padding{};
};
struct BridgeConstants {
    std::array<unsigned, 2> render, output;
    unsigned fromFsr, photometric;
    std::array<unsigned, 2> padding{};
};
static_assert(sizeof(Constants) == 48 && sizeof(BridgeConstants) == 32);

class Programs {
  public:
    Context& context;
    bool photometric;
    ComPtr<ID3D12RootSignature> composeRoot, finishRoot, depthRoot, masksRoot, exposureRoot;
    Pipeline compose, snapshot, display, linear, composite, reactive, reflectionMask, reflectionSnapshot, masks, depth, exposure;
    CloudMaskPrograms clouds;
    Reason failure = Reason::none;
    std::string detail;
    Programs(Context& gpu, const std::filesystem::path& directory, bool exposed) : context(gpu), photometric(exposed) {
        try {
            D3D12_ROOT_PARAMETER bridgeConstants{};
            bridgeConstants.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
            bridgeConstants.Constants = {1, 0, UINT(sizeof(BridgeConstants) / 4)};
            const D3D12_DESCRIPTOR_RANGE sources{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 2, 0, 0, 0};
            const D3D12_DESCRIPTOR_RANGE destination{D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 0, 0, 0};
            composeRoot = signature(*gpu.gpu.Get(),
                std::array{descriptor(D3D12_ROOT_PARAMETER_TYPE_CBV, 0), bridgeConstants, table(sources), table(destination)}, {});
            const auto shader = [&](const char* name) {
                auto file = directory / name;
                if (!std::filesystem::is_regular_file(file))
                    throw std::runtime_error(std::string("Upscale program missing: ") + name);
                return Shader(file);
            };
            D3D12_COMPUTE_PIPELINE_STATE_DESC description{};
            description.pRootSignature = composeRoot.Get();
            const auto cs = shader("upscale-compose.dxil");
            description.CS = cs.code();
            compose = build(gpu, description, "Create vendor compose");
            const auto snap = shader("upscale-snapshot.dxil");
            description.CS = snap.code();
            snapshot = build(gpu, description, "Create vendor composite snapshot");

            const D3D12_DESCRIPTOR_RANGE finishSources{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 3, 0, 0, 0};
            finishRoot = signature(*gpu.gpu.Get(),
                std::array{descriptor(D3D12_ROOT_PARAMETER_TYPE_CBV, 0), bridgeConstants,
                           table(finishSources), descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 4)}, {});
            const auto vs = shader("upscale-bridge-vs.dxil"), ps = shader("upscale-finish-ps.dxil"), lp = shader("upscale-finish-linear-ps.dxil");
            auto draw = graphics(finishRoot.Get(), vs, ps.code(), true, true);
            draw.NumRenderTargets = 1; draw.RTVFormats[0] = OUTPUT_FORMAT;
            display = build(gpu, draw);
            draw.PS = lp.code(); draw.RTVFormats[0] = HDR_FORMAT;
            linear = build(gpu, draw);

            draw.RTVFormats[0] = DXGI_FORMAT_R8G8_UNORM;
            auto& merge = draw.BlendState.RenderTarget[0];
            merge.BlendEnable = TRUE;
            merge.SrcBlend = merge.DestBlend = merge.SrcBlendAlpha = merge.DestBlendAlpha = D3D12_BLEND_ONE;
            merge.BlendOp = merge.BlendOpAlpha = D3D12_BLEND_OP_MAX;
            const auto comp = shader("upscale-composite.dxil"), react = shader("upscale-reactive.dxil");
            const auto reflMask = shader("upscale-reflection-mask.dxil"), reflSnap = shader("upscale-reflection-snapshot.dxil");
            draw.PS = comp.code(); composite = build(gpu, draw);
            draw.PS = react.code(); reactive = build(gpu, draw);
            clouds.create(gpu, directory, draw);
            draw.PS = reflMask.code(); reflectionMask = build(gpu, draw);
            draw.PS = reflSnap.code(); draw.RTVFormats[0] = HDR_FORMAT;
            draw.BlendState.RenderTarget[0].BlendEnable = FALSE;
            draw.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_RED |
                D3D12_COLOR_WRITE_ENABLE_GREEN | D3D12_COLOR_WRITE_ENABLE_BLUE;
            reflectionSnapshot = build(gpu, draw);

            D3D12_ROOT_PARAMETER vendorConstants{};
            vendorConstants.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
            vendorConstants.Constants = {0, 0, UINT(sizeof(Constants) / 4)};

            const D3D12_DESCRIPTOR_RANGE depthInput{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 0, 0, 0};
            depthRoot = signature(*gpu.gpu.Get(), std::array{vendorConstants, table(depthInput)}, {});
            const auto physicalDepth = shader("upscale-vendor-depth.dxil");
            auto depthDraw = graphics(depthRoot.Get(), vs, physicalDepth.code(), true, true);
            depthDraw.NumRenderTargets = 1; depthDraw.RTVFormats[0] = HDR_FORMAT;
            depthDraw.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALPHA;
            depth = build(gpu, depthDraw);

            const D3D12_DESCRIPTOR_RANGE maskInput{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, 1, 0, 0};
            const D3D12_DESCRIPTOR_RANGE maskOutputs{D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 2, 0, 0, 0};
            masksRoot = signature(*gpu.gpu.Get(), std::array{vendorConstants, table(maskInput), table(maskOutputs)}, {});
            const auto maskCode = shader("upscale-vendor-masks.dxil");
            description.pRootSignature = masksRoot.Get(); description.CS = maskCode.code();
            masks = build(gpu, description, "Create vendor mask split");

            const D3D12_DESCRIPTOR_RANGE exposureOutput{D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, 2, 0, 0};
            exposureRoot = signature(*gpu.gpu.Get(), std::array{table(exposureOutput)}, {});
            const auto exposureCode = shader("upscale-vendor-exposure.dxil");
            description.pRootSignature = exposureRoot.Get(); description.CS = exposureCode.code();
            exposure = build(gpu, description, "Create vendor unit exposure");
        } catch (const DeviceLost&) { throw; }
          catch (const std::bad_alloc&) { failure = Reason::memoryRefused; detail = "Vendor bridge program memory refused"; }
          catch (const std::exception& e) { failure = Reason::programMissing; detail = e.what(); }
    }
};

class Part final : public UpscalePart {
    std::unique_ptr<UpscalePart> portable;
    std::shared_ptr<const Programs> programs;
    Context& context;
    const View view;
    Inputs inputs;
    Adapter* adapter = nullptr;
    Settings settings{};
    Selection selection{};
    Reason failure = Reason::none;
    std::string diagnostic;
    bool releasing = false, spatialReady = false, snapshotActive = false;
    UpscaleActive attempted = UpscaleActive::off;
    struct Images {
        Resource color, result, masks, reactive, composition, biasHint, exposure, snapshot;
        // A preallocated holder can retain every bridge dependency if a wait
        // fails while the device is still live. The error path allocates nothing.
        Inputs retainedInputs;
        std::shared_ptr<const Programs> retainedPrograms;
        Descriptors heap, rtvs;
        CloudMask::Storage clouds;
        std::uint64_t bytes = 0;
        struct Flight { ComPtr<ID3D12CommandAllocator> allocator; ComPtr<List> list; UINT64 serial = 0; };
        std::array<Flight, 3> flights;
    };
    std::unique_ptr<Images> images;
    CloudMask cloudMask;
    std::uint64_t featureBytes = 0;
    UINT64 releaseSerial = 0;
    static View identity() {
        static std::atomic<View> next{1};
        const auto value = next.fetch_add(1);
        if (!value) throw std::overflow_error("Upscale view identity exhausted");
        return value;
    }
    void collect() {
        if (releasing && context.finished(releaseSerial)) {
            if (adapter) {
                bool refusedRelease = false;
                try {
                    adapter->release(view);
                    const auto remaining = adapter->selected(view);
                    refusedRelease = remaining.provider != UpscaleActive::off || remaining.render.width != 0;
                    if (refusedRelease) refuse(adapter->reason(), adapter->detail());
                } catch (const std::bad_alloc&) {
                    refusedRelease = true; refuse(Reason::memoryRefused, "Vendor view release bookkeeping refused");
                } catch (...) {
                    refusedRelease = true; refuse(Reason::evaluationFailed, "Vendor view release failed");
                }
                if (refusedRelease)
                    if (auto* owner = context.vendors()) owner->refused(attempted == UpscaleActive::dlss, failure, diagnostic);
            }
            adapter = nullptr; images.reset(); featureBytes = 0; selection = {};
            cloudMask.clear();
            releasing = false; releaseSerial = 0; snapshotActive = false;
        }
    }
    void refuse(Reason why, std::string_view detail) {
        if (failure != Reason::none) return;
        failure = why == Reason::none ? Reason::evaluationFailed : why;
        diagnostic = detail;
    }
    void maskDraw(List& list, ID3D12PipelineState* program, UINT first, GpuAddress frame,
                  std::array<unsigned, 4> rectangle, bool saveReflection = false) {
        ID3D12DescriptorHeap* heaps[]{images->heap.get()};
        list.SetDescriptorHeaps(1, heaps);
        list.SetGraphicsRootSignature(programs->finishRoot.Get());
        list.SetPipelineState(program);
        list.SetGraphicsRootConstantBufferView(0, frame);
        const BridgeConstants c{{selection.render.width, selection.render.height},
                                {settings.output.width, settings.output.height}, 1, unsigned(programs->photometric), {}};
        list.SetGraphicsRoot32BitConstants(1, UINT(sizeof(c) / 4), &c, 0);
        list.SetGraphicsRootDescriptorTable(2, images->heap.gpu(first));
        const D3D12_VIEWPORT viewport{0, 0, float(selection.render.width), float(selection.render.height), 0, 1};
        const D3D12_RECT scissor{LONG(rectangle[0]), LONG(rectangle[1]),
                                 LONG(rectangle[0] + rectangle[2]), LONG(rectangle[1] + rectangle[3])};
        list.RSSetViewports(1, &viewport); list.RSSetScissorRects(1, &scissor);
        const auto target = images->rtvs.cpu(saveReflection ? 2 : 1);
        list.OMSetRenderTargets(1, &target, FALSE, nullptr);
        list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        list.DrawInstanced(3, 1, 0, 0);
    }
  public:
    Part(std::unique_ptr<UpscalePart> fallback, std::shared_ptr<const Programs> p)
        : portable(std::move(fallback)), programs(std::move(p)), context(programs->context), view(identity()) {}
    ~Part() override {
        bool idle = false;
        try { context.wait(context.latest()); idle = true; }
        catch (...) { idle = context.gpu && FAILED(context.gpu->GetDeviceRemovedReason()); }
        if (!idle) {
            // Context retains the feature until a safe shutdown. Keep our input,
            // image, allocator and program references when completion is unknown.
            (void)images.release(); (void)portable.release();
            return;
        }
        if (adapter) try { adapter->release(view); } catch (...) {}
    }
    void prepareSpatial(const Inputs& in) override {
        if (inputs.color.Get() != in.color.Get() || inputs.motion.Get() != in.motion.Get() ||
            inputs.depth.Get() != in.depth.Get() || inputs.reflection.Get() != in.reflection.Get()) {
            if (adapter || images || releasing) { context.wait(context.latest()); release(); collect(); }
            inputs = in;
        }
        portable->prepareSpatial(in);
        spatialReady = portable->status().spatialReady;
    }
    void prepare(Extent render, Extent output, std::uint64_t budget, bool compositeSnapshot = false) override {
        release(); collect();
        if (!adapter) { failure = Reason::none; diagnostic.clear(); portable->prepare(render, output, budget, compositeSnapshot); }
    }
    void beginMasks(List& list) override {
        if (!vendorActive()) { portable->beginMasks(list); return; }
        cloudMask.beginFrame();
        transition(list, *images->masks.Get(), compute, D3D12_RESOURCE_STATE_RENDER_TARGET);
        constexpr float zero[4]{};
        list.ClearRenderTargetView(images->rtvs.cpu(1), zero, 0, nullptr);
    }
    D3D12_CPU_DESCRIPTOR_HANDLE maskView() const override {
        if (!vendorActive()) return portable->maskView();
        return images->rtvs.cpu(1);
    }
    void snapshot(List& list, GpuAddress frame) override {
        if (!vendorActive()) { portable->snapshot(list, frame); return; }
        if (!images->snapshot) return;
        const TimedPass pass(list, "Upscale composite snapshot");
        constexpr auto drawing = D3D12_RESOURCE_STATE_RENDER_TARGET;
        transition(list, *inputs.color.Get(), drawing, compute);
        transition(list, *inputs.motion.Get(), drawing, compute);
        transition(list, *images->snapshot.Get(), compute, writable);
        ID3D12DescriptorHeap* heaps[]{images->heap.get()}; list.SetDescriptorHeaps(1, heaps);
        list.SetComputeRootSignature(programs->composeRoot.Get()); list.SetPipelineState(programs->snapshot.Get());
        list.SetComputeRootConstantBufferView(0, frame);
        const BridgeConstants c{{selection.render.width, selection.render.height},
                                {settings.output.width, settings.output.height}, 1, unsigned(programs->photometric), {}};
        list.SetComputeRoot32BitConstants(1, UINT(sizeof(c) / 4), &c, 0);
        list.SetComputeRootDescriptorTable(2, images->heap.gpu(0)); list.SetComputeRootDescriptorTable(3, images->heap.gpu(11));
        list.Dispatch((selection.render.width + 7) / 8, (selection.render.height + 7) / 8, 1);
        transition(list, *images->snapshot.Get(), writable, compute);
        transition(list, *inputs.color.Get(), compute, drawing);
        transition(list, *inputs.motion.Get(), compute, drawing);
    }
    void composite(List& list, GpuAddress frame) override {
        if (!vendorActive()) { portable->composite(list, frame); return; }
        if (!images->snapshot) return;
        const TimedPass pass(list, "Upscale composite masks");
        constexpr auto drawing = D3D12_RESOURCE_STATE_RENDER_TARGET;
        transition(list, *inputs.color.Get(), drawing, pixel);
        transition(list, *inputs.motion.Get(), drawing, pixel);
        transition(list, *images->snapshot.Get(), compute, pixel);
        maskDraw(list, programs->composite.Get(), 12, frame, {0, 0, selection.render.width, selection.render.height});
        transition(list, *inputs.color.Get(), pixel, drawing);
        transition(list, *inputs.motion.Get(), pixel, drawing);
        transition(list, *images->snapshot.Get(), pixel, compute);
    }
    bool prepareClouds(const CloudInputs& in) override {
        if (!vendorActive()) return portable->prepareClouds(in);
        if (selection.provider == UpscaleActive::dlss) return true; // DLSS uses no masks.
        return cloudMask.prepare(in, &images->clouds, bool(images->snapshot));
    }
    bool clouds(List& list, UINT flight, bool cut) override {
        if (!vendorActive()) return portable->clouds(list, flight, cut);
        if (selection.provider == UpscaleActive::dlss) return false; // DLSS allocates/draws no cloud mask.
        return cloudMask.record(context, list, programs->clouds, &images->clouds, &images->heap,
                                images->snapshot.Get(), inputs.motion.Get(), images->rtvs.cpu(1),
                                {selection.render.width, selection.render.height}, flight, cut);
    }
    void reactive(List& list, GpuAddress frame, std::array<unsigned, 4> rectangle) override {
        if (!vendorActive()) { portable->reactive(list, frame, rectangle); return; }
        if (!rectangle[2] || !rectangle[3]) return;
        const TimedPass pass(list, "Upscale compositor coverage");
        maskDraw(list, programs->reactive.Get(), 3, frame, rectangle);
    }
    void reflectionMask(List& list, GpuAddress frame) override {
        if (!vendorActive()) { portable->reflectionMask(list, frame); return; }
        if (!images->snapshot || !inputs.reflection) return;
        const TimedPass pass(list, "Upscale reflection masks");
        transition(list, *inputs.motion.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, pixel);
        transition(list, *images->snapshot.Get(), compute, pixel);
        maskDraw(list, programs->reflectionMask.Get(), 15, frame, {0, 0, selection.render.width, selection.render.height});
        transition(list, *inputs.motion.Get(), pixel, D3D12_RESOURCE_STATE_RENDER_TARGET);
        transition(list, *images->snapshot.Get(), pixel, compute);
    }
    void reflectionSnapshot(List& list, GpuAddress frame) override {
        if (!vendorActive()) { portable->reflectionSnapshot(list, frame); return; }
        if (!images->snapshot || !inputs.reflection) return;
        const TimedPass pass(list, "Upscale reflection snapshot");
        transition(list, *inputs.motion.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, pixel);
        transition(list, *images->snapshot.Get(), compute, D3D12_RESOURCE_STATE_RENDER_TARGET);
        maskDraw(list, programs->reflectionSnapshot.Get(), 18, frame, {0, 0, selection.render.width, selection.render.height}, true);
        transition(list, *images->snapshot.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, compute);
        transition(list, *inputs.motion.Get(), pixel, D3D12_RESOURCE_STATE_RENDER_TARGET);
    }
    void prepareVendor(Adapter& provider, const Settings& requested, std::uint64_t budget, bool compositeSnapshot = false) override {
        collect();
        auto* const owner = context.vendors();
        const bool nvidia = owner && owner->dlss() == &provider;
        const bool amd = owner && owner->amd() == &provider;
        const bool wantSnapshot = amd && compositeSnapshot;
        if (adapter == &provider && settings == requested && snapshotActive == wantSnapshot && vendorActive()) return;
        if (adapter) { release(); collect(); if (adapter) return; }
        portable->release();
        failure = Reason::none; diagnostic.clear();
        // This is a refusal category until creation identifies AMD's algorithm.
        // Only selected(view) may supply the identity of a successful picture.
        attempted = nvidia ? UpscaleActive::dlss : UpscaleActive::fsr31Runtime;
        settings = requested;
        if ((!nvidia && !amd) || !logic::validSettings(requested)) {
            refuse(Reason::combinationUnsupported, "Vendor adapter or view settings do not belong to this context"); return;
        }
        if (programs->failure != Reason::none) { refuse(programs->failure, programs->detail); return; }
        const auto support = provider.query(requested.output);
        const auto mode = static_cast<unsigned>(requested.mode);
        if (!support.available || mode >= support.modes.size() || !support.modes[mode].available) {
            const auto reason = !support.available ? support.reason : mode >= support.modes.size()
                ? Reason::combinationUnsupported : support.modes[mode].reason;
            refuse(reason, support.detail); return;
        }
        const Size render{support.modes[mode].width, support.modes[mode].height};
        if (!logic::validSize(render) || render.width > requested.output.width || render.height > requested.output.height) {
            refuse(Reason::viewSizeUnsupported, "Vendor returned an invalid render extent"); return;
        }
        const auto estimate = support.modes[mode].estimatedBytes;
        const auto retiring = portable->bytes();
        if (retiring > budget || estimate > budget - retiring) { refuse(Reason::memoryBudget, "Vendor feature exceeds view budget"); return; }
        // Retain uncommitted images until any queued exposure initialization completes.
        // On the happy path ownership transfers to `images` without waiting on the GPU.
        struct Pending {
            Context& gpu;
            std::unique_ptr<Images> resources;
            UINT64 serial = 0;
            ~Pending() {
                if (!resources || !serial) return;
                bool idle = false;
                try { gpu.wait(serial); idle = true; }
                catch (...) { idle = gpu.gpu && FAILED(gpu.gpu->GetDeviceRemovedReason()); }
                if (!idle) (void)resources.release();
            }
        } pending{context, nullptr, 0};
        try {
            pending.resources = std::make_unique<Images>();
            auto& next = pending.resources;
            next->retainedInputs = inputs; next->retainedPrograms = programs;
            const auto texture = [&](Resource& target, Size size, DXGI_FORMAT format, D3D12_RESOURCE_FLAGS flags, const wchar_t* name) {
                const auto desc = imageDesc(size.width, size.height, format, flags);
                const auto amount = context.gpu->GetResourceAllocationInfo(0, 1, &desc).SizeInBytes;
                if (amount > budget - retiring - estimate - next->bytes) throw std::length_error("Vendor bridge exceeds view budget");
                D3D12_CLEAR_VALUE clear{}; clear.Format = format;
                target = context.tryCreate(desc, compute, D3D12_HEAP_TYPE_DEFAULT, name,
                    flags & D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET ? &clear : nullptr);
                if (!target) throw std::bad_alloc();
                next->bytes += amount;
            };
            texture(next->color, render, HDR_FORMAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, L"Vendor composed color");
            texture(next->result, requested.output, HDR_FORMAT,
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, L"Vendor RGB and physical depth");
            texture(next->exposure, {1, 1}, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, L"Vendor unit exposure");
            // Blended camera pipelines bind this output-sized RG8 attachment alongside HDR and motion.
            texture(next->masks, requested.output, DXGI_FORMAT_R8G8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, L"Vendor packed masks");
            if (amd) {
                // Separate render-sized R8 planes, snapshot and cloud constants exist only while AMD's signed program draws.
                texture(next->reactive, render, DXGI_FORMAT_R8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, L"Vendor reactive mask");
                texture(next->composition, render, DXGI_FORMAT_R8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, L"Vendor composition mask");
                if (wantSnapshot) {
                    texture(next->snapshot, render, HDR_FORMAT,
                            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, L"Vendor composite snapshot");
                    const auto allocated = next->clouds.allocate(context, budget - retiring - estimate - next->bytes);
                    if (allocated == CloudMask::AllocResult::overBudget)
                        throw std::length_error("Vendor cloud constants exceed view budget");
                    if (allocated == CloudMask::AllocResult::refused)
                        throw std::bad_alloc();
                    next->bytes += next->clouds.bytes;
                }
            } else {
                // DLSS consumes a single render-sized R8 bias-current-color plane from the packed masks.
                texture(next->biasHint, render, DXGI_FORMAT_R8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, L"Vendor DLSS bias hint");
            }
            next->rtvs.create(*context.gpu.Get(), D3D12_DESCRIPTOR_HEAP_TYPE_RTV, wantSnapshot ? 3 : 2);
            context.gpu->CreateRenderTargetView(next->result.Get(), nullptr, next->rtvs.cpu(0));
            context.gpu->CreateRenderTargetView(next->masks.Get(), nullptr, next->rtvs.cpu(1));
            if (wantSnapshot)
                context.gpu->CreateRenderTargetView(next->snapshot.Get(), nullptr, next->rtvs.cpu(2));
            next->heap.create(*context.gpu.Get(), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                              wantSnapshot ? CLOUD_BASE + FRAME_COUNT * CloudMask::SLOTS : 11);
            const auto srv = [&](ID3D12Resource* resource, UINT index, DXGI_FORMAT format = DXGI_FORMAT_UNKNOWN) {
                D3D12_SHADER_RESOURCE_VIEW_DESC desc{};
                desc.Format = format; desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D; desc.Texture2D.MipLevels = 1;
                desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
                context.gpu->CreateShaderResourceView(resource, format == DXGI_FORMAT_UNKNOWN ? nullptr : &desc, next->heap.cpu(index));
            };
            srv(inputs.color.Get(), 0); srv(inputs.motion.Get(), 1);
            context.gpu->CreateUnorderedAccessView(next->color.Get(), nullptr, nullptr, next->heap.cpu(2));
            srv(inputs.color.Get(), 3); srv(inputs.motion.Get(), 4); srv(next->result.Get(), 5);
            srv(inputs.depth.Get(), 6, DXGI_FORMAT_R32_FLOAT);
            srv(next->masks.Get(), 7, DXGI_FORMAT_R8G8_UNORM);
            if (amd) {
                context.gpu->CreateUnorderedAccessView(next->reactive.Get(), nullptr, nullptr, next->heap.cpu(8));
                context.gpu->CreateUnorderedAccessView(next->composition.Get(), nullptr, nullptr, next->heap.cpu(9));
            } else {
                context.gpu->CreateUnorderedAccessView(next->biasHint.Get(), nullptr, nullptr, next->heap.cpu(8));
                context.gpu->CreateUnorderedAccessView(next->biasHint.Get(), nullptr, nullptr, next->heap.cpu(9));
            }
            context.gpu->CreateUnorderedAccessView(next->exposure.Get(), nullptr, nullptr, next->heap.cpu(10));
            if (wantSnapshot) {
                context.gpu->CreateUnorderedAccessView(next->snapshot.Get(), nullptr, nullptr, next->heap.cpu(11));
                srv(inputs.color.Get(), 12); srv(inputs.motion.Get(), 13); srv(next->snapshot.Get(), 14);
                if (inputs.reflection) {
                    srv(inputs.reflection.Get(), 15); srv(inputs.motion.Get(), 16); srv(next->snapshot.Get(), 17);
                    // The save draw attaches snapshot, so none of its descriptors may sample it.
                    srv(inputs.reflection.Get(), 18); srv(inputs.motion.Get(), 19); srv(inputs.reflection.Get(), 20);
                }
                next->clouds.bindStatic(*context.gpu.Get(), next->heap, CLOUD_BASE, *next->snapshot.Get(), *inputs.motion.Get());
            }
            for (auto& flight : next->flights) {
                flight.allocator = context.allocator(); flight.list = context.commandList(*flight.allocator.Get());
                check(flight.list->Close(), "Close prepared vendor commands");
            }
            // Unit exposure never changes. Queue its write on flights.back() without
            // stalling: direct-queue ordering precedes later reads, flights[0] and
            // flights[1] run first with zero wait, and `pending` waits only on failure.
            auto& initFlight = next->flights.back();
            check(initFlight.list->Reset(initFlight.allocator.Get(), nullptr), "Open vendor exposure commands");
            transition(*initFlight.list.Get(), *next->exposure.Get(), compute, writable);
            ID3D12DescriptorHeap* initHeaps[]{next->heap.get()};
            initFlight.list->SetDescriptorHeaps(1, initHeaps);
            initFlight.list->SetComputeRootSignature(programs->exposureRoot.Get());
            initFlight.list->SetPipelineState(programs->exposure.Get());
            initFlight.list->SetComputeRootDescriptorTable(0, next->heap.gpu(10));
            initFlight.list->Dispatch(1, 1, 1);
            transition(*initFlight.list.Get(), *next->exposure.Get(), writable, compute);
            initFlight.serial = context.submit(*initFlight.list.Get());
            pending.serial = initFlight.serial;

            const auto available = budget - retiring - next->bytes;
            const auto shared = owner->bytes(true) + owner->bytes(false);
            owner->constrainMemoryLimit(shared > UINT64_MAX - available ? UINT64_MAX : shared + available);
            const auto before = provider.bytes();
            if (!provider.prepare(view, requested)) { refuse(provider.reason(), provider.detail()); return; }
            const auto chosen = provider.selected(view);
            const auto after = provider.bytes();
            const auto grown = after - std::min(before, after);
            const bool actualProvider = nvidia ? chosen.provider == UpscaleActive::dlss
                : chosen.provider == UpscaleActive::fsr31Runtime || chosen.provider == UpscaleActive::fsr4;
            if (chosen.render != render || chosen.settings != requested || !actualProvider || grown > available) {
                try { provider.release(view); } catch (...) {}
                refuse(grown > available ? Reason::memoryBudget : Reason::providerUnknown,
                       grown > available ? "Vendor feature exceeds view budget"
                                         : "Vendor prepared a different provider or render extent");
                return;
            }
            adapter = &provider; settings = requested; selection = chosen;
            featureBytes = grown;
            attempted = selection.provider;
            snapshotActive = wantSnapshot;
            images = std::move(next);
        } catch (const DeviceLost&) { throw; }
          catch (const std::length_error& e) { refuse(Reason::memoryBudget, e.what()); }
          catch (const std::bad_alloc&) { refuse(Reason::memoryRefused, "Vendor bridge images or descriptors refused"); }
          catch (const std::exception& e) { refuse(Reason::evaluationFailed, e.what()); }
    }
    const Selection* vendorSelection() const noexcept override { return vendorActive() ? &selection : nullptr; }
    bool vendorActive() const noexcept override { return adapter && images && !releasing && failure == Reason::none; }
    Status status() override {
        collect();
        if (!adapter && failure == Reason::none) return portable->status();
        Status s; s.spatialReady = spatialReady;
        s.bytes = bytes(); s.provider = attempted; s.reason = failure; s.detail = diagnostic;
        s.render = {selection.render.width, selection.render.height}; s.output = {settings.output.width, settings.output.height};
        s.state = releasing ? Status::State::preparing : failure != Reason::none ? Status::State::failed : !images ? Status::State::preparing : Status::State::ready;
        return s;
    }
    std::uint64_t bytes() const noexcept override { return portable->bytes() + featureBytes + (images ? images->bytes : 0); }
    std::uint64_t vendorBytes() const noexcept override { return featureBytes; }
    bool evaluateVendor(List& scene, ID3D12CommandAllocator& sceneAllocator, Frame frame, GpuAddress address, UINT index,
                        VendorProgress* progress = nullptr, List* transfer = nullptr) override {
        if (!vendorActive() || index >= images->flights.size()) throw std::logic_error("Vendor view not prepared");
        const bool amd = selection.provider != UpscaleActive::dlss;
        const auto read = amd ? compute : pixel;
        transition(scene, *inputs.color.Get(), pixel, compute);
        transition(scene, *inputs.motion.Get(), pixel, compute);
        transition(scene, *images->color.Get(), compute, writable);
        transition(scene, *images->masks.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, compute);
        {
            const TimedPass pass(scene, "Upscale compose");
            ID3D12DescriptorHeap* heaps[]{images->heap.get()}; scene.SetDescriptorHeaps(1, heaps);
            scene.SetComputeRootSignature(programs->composeRoot.Get()); scene.SetPipelineState(programs->compose.Get());
            scene.SetComputeRootConstantBufferView(0, address);
            const BridgeConstants bridge{{selection.render.width, selection.render.height},
                                         {settings.output.width, settings.output.height}, 1, unsigned(programs->photometric), {}};
            scene.SetComputeRoot32BitConstants(1, UINT(sizeof(bridge) / 4), &bridge, 0);
            scene.SetComputeRootDescriptorTable(2, images->heap.gpu(0)); scene.SetComputeRootDescriptorTable(3, images->heap.gpu(2));
            scene.Dispatch((selection.render.width + 7) / 8, (selection.render.height + 7) / 8, 1);
        }
        transition(scene, *inputs.color.Get(), compute, pixel);
        transition(scene, *inputs.motion.Get(), compute, pixel);
        transition(scene, *images->color.Get(), writable, compute);
        {
            const TimedPass pass(scene, "Upscale split masks");
            if (amd) {
                transition(scene, *images->reactive.Get(), compute, writable);
                transition(scene, *images->composition.Get(), compute, writable);
            } else {
                transition(scene, *images->biasHint.Get(), compute, writable);
            }
            Constants c{{selection.render.width, selection.render.height}, {settings.output.width, settings.output.height}};
            c.padding[0] = amd ? 0u : 1u;
            ID3D12DescriptorHeap* heaps[]{images->heap.get()}; scene.SetDescriptorHeaps(1, heaps);
            scene.SetComputeRootSignature(programs->masksRoot.Get()); scene.SetPipelineState(programs->masks.Get());
            scene.SetComputeRoot32BitConstants(0, UINT(sizeof(c) / 4), &c, 0);
            scene.SetComputeRootDescriptorTable(1, images->heap.gpu(7));
            scene.SetComputeRootDescriptorTable(2, images->heap.gpu(8));
            scene.Dispatch((selection.render.width + 7) / 8, (selection.render.height + 7) / 8, 1);
            if (amd) {
                transition(scene, *images->reactive.Get(), writable, compute);
                transition(scene, *images->composition.Get(), writable, compute);
            } else {
                transition(scene, *images->biasHint.Get(), writable, compute);
            }
        }
        auto& flight = images->flights[index]; context.wait(flight.serial);
        check(flight.allocator->Reset(), "Reset vendor allocator");
        check(flight.list->Reset(flight.allocator.Get(), nullptr), "Open vendor commands");
        transition(*flight.list.Get(), *images->color.Get(), compute, read);
        transition(*flight.list.Get(), *inputs.motion.Get(), pixel, read);
        transition(*flight.list.Get(), *inputs.depth.Get(), D3D12_RESOURCE_STATE_DEPTH_WRITE, read);
        transition(*flight.list.Get(), *images->exposure.Get(), compute, read);
        if (!amd) transition(*flight.list.Get(), *images->biasHint.Get(), compute, read);
        transition(*flight.list.Get(), *images->result.Get(), compute, writable);
        frame.images = {images->color.Get(), inputs.depth.Get(), inputs.motion.Get(), images->exposure.Get(),
                        images->result.Get(), images->reactive.Get(), images->composition.Get(), images->biasHint.Get()};
        frame.render = selection.render;
        const auto beforeBytes = adapter->bytes();
        bool accepted = false;
        try {
            const TimedPass pass(*flight.list.Get(), amd ? "Vendor FSR" : "Vendor DLSS");
            accepted = adapter->encode(view, *flight.list.Get(), frame);
        } catch (...) { (void)flight.list->Close(); throw; }
        if (!accepted) {
            (void)flight.list->Close();
            cloudMask.discarded();
            refuse(adapter->reason(), adapter->detail());
            // Latch device-wide refusal only on fatal provider errors so per-view
            // validation refusals keep other views active and allow Off-and-back retry.
            const bool fatal = failure == Reason::evaluationFailed || failure == Reason::memoryRefused ||
                               failure == Reason::deviceLost || failure == Reason::sessionMismatch;
            if (fatal)
                if (auto* owner = context.vendors()) owner->refused(!amd, failure, diagnostic);
            if (failure == Reason::deviceLost) {
                if (auto lost = context.lost()) throw DeviceLost(std::move(*lost));
                throw std::runtime_error("Vendor device lost; recreate the pipeline");
            }
            return false;
        }
        transition(*flight.list.Get(), *images->color.Get(), read, compute);
        transition(*flight.list.Get(), *inputs.motion.Get(), read, pixel);
        transition(*flight.list.Get(), *inputs.depth.Get(), read, D3D12_RESOURCE_STATE_DEPTH_WRITE);
        transition(*flight.list.Get(), *images->exposure.Get(), read, compute);
        if (!amd) transition(*flight.list.Get(), *images->biasHint.Get(), read, compute);
        transition(*flight.list.Get(), *images->result.Get(), writable, compute);
        // Submit ordered lists only once vendor encoding succeeded.
        bool submittedScene = false;
        try {
            if (transfer) {
                (void)context.submit(*transfer);
                if (progress) progress->transferSubmitted = true;
            }
            if (progress) progress->sceneClosed = true;
            (void)context.submit(scene);
            submittedScene = true;
            if (progress) progress->sceneSubmitted = true;
            flight.serial = context.submit(*flight.list.Get());
        } catch (...) {
            if (!submittedScene) {
                (void)flight.list->Close();
                adapter->discarded(view);
            } else if (context.gpu && FAILED(context.gpu->GetDeviceRemovedReason())) {
                // ExecuteCommandLists may have run before Signal reported device removal.
                adapter->submitted(view);
                if (auto* owner = context.vendors()) owner->markFrameUsed(!amd);
                if (progress) progress->vendorSubmitted = true;
            } else {
                adapter->discarded(view);
            }
            cloudMask.discarded();
            throw;
        }
        adapter->submitted(view);
        if (auto* owner = context.vendors()) owner->markFrameUsed(!amd);
        if (progress) progress->vendorSubmitted = true;
        const auto afterBytes = adapter->bytes();
        if (afterBytes > beforeBytes) featureBytes += afterBytes - beforeBytes;
        // Resetting a submitted command list is legal while its allocator is in
        // use. The allocator itself is reset only by the next retired Slot.
        check(scene.Reset(&sceneAllocator, nullptr), "Open vendor display commands");
        if (progress) progress->sceneClosed = false;
        return true;
    }
    Ticket encode(List& list, upscaling::fsr31::Constants constants, GpuAddress frame,
                  D3D12_CPU_DESCRIPTOR_HANDLE target, bool linear, UINT flight, GpuAddress exposure) override {
        if (!vendorActive()) return portable->encode(list, constants, frame, target, linear, flight, exposure);
        if (linear && !exposure) throw std::invalid_argument("Linear upscale finish requires exposure state");
        transition(list, *inputs.depth.Get(), D3D12_RESOURCE_STATE_DEPTH_WRITE, pixel);
        transition(list, *images->result.Get(), compute, D3D12_RESOURCE_STATE_RENDER_TARGET);
        const Constants c{{selection.render.width, selection.render.height}, {settings.output.width, settings.output.height},
                          {constants.deviceToViewDepth[0], constants.deviceToViewDepth[1]}, constants.jitter,
                          unsigned(constants.invertedDepth), {}};
        ID3D12DescriptorHeap* heaps[]{images->heap.get()}; list.SetDescriptorHeaps(1, heaps);
        const D3D12_VIEWPORT viewport{0, 0, float(settings.output.width), float(settings.output.height), 0, 1};
        const D3D12_RECT scissor{0, 0, LONG(settings.output.width), LONG(settings.output.height)};
        list.RSSetViewports(1, &viewport); list.RSSetScissorRects(1, &scissor);
        list.SetGraphicsRootSignature(programs->depthRoot.Get()); list.SetPipelineState(programs->depth.Get());
        list.SetGraphicsRoot32BitConstants(0, UINT(sizeof(c) / 4), &c, 0);
        list.SetGraphicsRootDescriptorTable(1, images->heap.gpu(6));
        const auto depthTarget = images->rtvs.cpu(0);
        list.OMSetRenderTargets(1, &depthTarget, FALSE, nullptr); list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        list.DrawInstanced(3, 1, 0, 0);
        transition(list, *images->result.Get(), D3D12_RESOURCE_STATE_RENDER_TARGET, pixel);
        transition(list, *inputs.depth.Get(), pixel, D3D12_RESOURCE_STATE_DEPTH_WRITE);
        {
            const TimedPass pass(list, "Upscale spatial finish");
            list.SetGraphicsRootSignature(programs->finishRoot.Get());
            list.SetPipelineState(linear ? programs->linear.Get() : programs->display.Get());
            list.SetGraphicsRootConstantBufferView(0, frame);
            const BridgeConstants bridge{c.render, c.output, 1, unsigned(programs->photometric), {}};
            list.SetGraphicsRoot32BitConstants(1, UINT(sizeof(bridge) / 4), &bridge, 0);
            list.SetGraphicsRootDescriptorTable(2, images->heap.gpu(3));
            if (linear)
                list.SetGraphicsRootShaderResourceView(3, exposure);
            list.OMSetRenderTargets(1, &target, FALSE, nullptr); list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            list.DrawInstanced(3, 1, 0, 0);
        }
        transition(list, *images->result.Get(), pixel, compute);
        return {};
    }
    void spatial(List& list, Extent render, Extent output, GpuAddress frame,
                 D3D12_CPU_DESCRIPTOR_HANDLE target, bool linear, GpuAddress exposure) override {
        portable->spatial(list, render, output, frame, target, linear, exposure);
    }
    void submitted(Ticket ticket, UINT64 serial) override {
        if (vendorActive()) { cloudMask.submitted(); return; }
        portable->submitted(ticket, serial);
    }
    void discarded(Ticket ticket) override {
        if (vendorActive()) { cloudMask.discarded(); return; }
        portable->discarded(ticket);
    }
    void release() override {
        if (adapter && !releasing) { releasing = true; releaseSerial = context.latest(); }
        collect(); portable->release();
    }
    void reset() override { if (adapter) adapter->reset(view); cloudMask.reset(); portable->reset(); }
    ID3D12Resource* result() const override { return vendorActive() ? images->result.Get() : portable->result(); }
    D3D12_CPU_DESCRIPTOR_HANDLE resultView() const override { return vendorActive() ? images->rtvs.cpu(0) : portable->resultView(); }
};

class Shared final : public UpscaleShared {
    std::shared_ptr<const UpscaleShared> portable;
    std::shared_ptr<const Programs> programs;
  public:
    Shared(std::shared_ptr<const UpscaleShared> fallback, Context& context, const std::filesystem::path& directory, bool photometric)
        : portable(std::move(fallback)), programs(std::make_shared<Programs>(context, directory, photometric)) {}
    std::unique_ptr<UpscalePart> makeView() const override { return std::make_unique<Part>(portable->makeView(), programs); }
};
} // namespace

std::shared_ptr<const UpscaleShared> wrapShared(std::shared_ptr<const UpscaleShared> fallback, Context& context,
                                               const std::filesystem::path& directory, bool photometric) {
    if (!context.vendors()) return fallback;
    return std::make_shared<Shared>(std::move(fallback), context, directory, photometric);
}
} // namespace engine::gpu::d3d12::upscale::vendor
