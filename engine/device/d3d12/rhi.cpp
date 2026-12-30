// SPDX-License-Identifier: MIT
#include "../rhi/adapter.hpp"

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <cstring>
#include <string>
#include <vector>

namespace engine::gpu::rhi {
using Microsoft::WRL::ComPtr;

namespace {
constexpr auto colorFormat = DXGI_FORMAT_R8G8B8A8_UNORM;

void check(HRESULT result, const char* action) {
    if (FAILED(result))
        throw std::runtime_error(std::string(action) + " failed with HRESULT " + std::to_string(result));
}

ComPtr<ID3D12Resource> allocate(ID3D12Device& device, D3D12_HEAP_TYPE type,
                              const D3D12_RESOURCE_DESC& desc, D3D12_RESOURCE_STATES state) {
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = type;
    heap.CreationNodeMask = heap.VisibleNodeMask = 1;
    ComPtr<ID3D12Resource> result;
    check(device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr,
                                         IID_PPV_ARGS(&result)), "CreateCommittedResource");
    return result;
}
} // namespace

struct NativeBuffer {
    BufferDesc desc;
    ComPtr<ID3D12Resource> resource;
};
struct NativeImage {
    Extent size;
    ComPtr<ID3D12Resource> resource;
    ComPtr<ID3D12DescriptorHeap> heap;
};
struct NativeGraphics {
    ComPtr<ID3D12RootSignature> root;
    ComPtr<ID3D12PipelineState> pipeline;
};

struct Adapter::Impl {
    std::string name;
    Limits limits;
    ComPtr<ID3D12Device> device;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> allocator;
    ComPtr<ID3D12GraphicsCommandList> list;
    ComPtr<ID3D12Fence> fence;
    std::uint64_t serial = 0;
    bool pending = false, open = false;
    Ticket accepted{};
    NativeBuffer* result = nullptr;
#ifdef RHI_TEST_FAILURES
    Fault fault = Fault::none;
#endif

    Impl() {
        ComPtr<IDXGIFactory6> factory;
        check(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)), "CreateDXGIFactory2");
        for (UINT i = 0; ; ++i) {
            ComPtr<IDXGIAdapter1> adapter;
            auto status = factory->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
                                                              IID_PPV_ARGS(&adapter));
            if (status == DXGI_ERROR_NOT_FOUND)
                throw std::runtime_error("No hardware D3D12 adapter with feature level 12.0");
            check(status, "Enumerate graphics adapters");
            DXGI_ADAPTER_DESC1 desc{};
            check(adapter->GetDesc1(&desc), "Adapter description");
            if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) continue;
            if (FAILED(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device))))
                continue;
            char text[512]{};
            if (!WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1, text, sizeof(text), nullptr, nullptr))
                throw std::runtime_error("Cannot read the D3D12 adapter name");
            name = text;
            break;
        }
        limits.maxTexture2D = D3D12_REQ_TEXTURE2D_U_OR_V_DIMENSION;
        limits.maxBufferBytes = UINT32_MAX; // Maximum IA byte view.
        D3D12_FEATURE_DATA_FORMAT_SUPPORT format{};
        format.Format = colorFormat;
        check(device->CheckFeatureSupport(D3D12_FEATURE_FORMAT_SUPPORT, &format, sizeof(format)), "RGBA8 format");
        limits.rgba8CopySource = (format.Support1 & D3D12_FORMAT_SUPPORT1_TEXTURE2D) != 0;
        if (format.Support1 & D3D12_FORMAT_SUPPORT1_RENDER_TARGET) {
            for (UINT samples : {1u, 2u, 4u, 8u, 16u}) {
                D3D12_FEATURE_DATA_MULTISAMPLE_QUALITY_LEVELS support{};
                support.Format = colorFormat;
                support.SampleCount = samples;
                if (SUCCEEDED(device->CheckFeatureSupport(D3D12_FEATURE_MULTISAMPLE_QUALITY_LEVELS,
                                                         &support, sizeof(support))) && support.NumQualityLevels)
                    limits.rgba8Samples |= samples;
            }
        }
        D3D12_COMMAND_QUEUE_DESC desc{};
        desc.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        check(device->CreateCommandQueue(&desc, IID_PPV_ARGS(&queue)), "Create graphics queue");
        check(device->CreateCommandAllocator(desc.Type, IID_PPV_ARGS(&allocator)), "Create allocator");
        check(device->CreateCommandList(0, desc.Type, allocator.Get(), nullptr, IID_PPV_ARGS(&list)),
              "Create command list");
        check(list->Close(), "Close initial command list");
        check(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)), "Create completion fence");
    }
};

#ifdef RHI_TEST_FAILURES
Adapter::Adapter(Fault fail) : impl(std::make_unique<Impl>()) {
    impl->fault = fail;
    if (fail == Fault::partialCreation)
        throw std::runtime_error("Injected D3D12 partial creation failure");
}
#else
Adapter::Adapter() : impl(std::make_unique<Impl>()) {}
#endif
Adapter::~Adapter() { close(); }
std::string_view Adapter::name() const noexcept { return impl->name; }
Limits Adapter::limits() const noexcept { return impl->limits; }
std::uint32_t Adapter::rowAlignment() const noexcept { return D3D12_TEXTURE_DATA_PITCH_ALIGNMENT; }

std::shared_ptr<NativeBuffer> Adapter::buffer(BufferDesc request) {
    const bool read = request.use == BufferUse::readback;
    auto buffer = std::make_shared<NativeBuffer>();
    buffer->desc = request;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = request.size;
    desc.Height = desc.DepthOrArraySize = desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    buffer->resource = allocate(*impl->device.Get(), read ? D3D12_HEAP_TYPE_READBACK : D3D12_HEAP_TYPE_UPLOAD,
                                desc, read ? D3D12_RESOURCE_STATE_COPY_DEST : D3D12_RESOURCE_STATE_GENERIC_READ);
    return buffer;
}

std::shared_ptr<NativeImage> Adapter::target(Extent size) {
    auto image = std::make_shared<NativeImage>();
    image->size = size;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    desc.Width = size.width;
    desc.Height = size.height;
    desc.DepthOrArraySize = desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Format = colorFormat;
    desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    image->resource = allocate(*impl->device.Get(), D3D12_HEAP_TYPE_DEFAULT, desc,
                               D3D12_RESOURCE_STATE_RENDER_TARGET);
    D3D12_DESCRIPTOR_HEAP_DESC heap{};
    heap.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
    heap.NumDescriptors = 1;
    check(impl->device->CreateDescriptorHeap(&heap, IID_PPV_ARGS(&image->heap)), "Create target heap");
    impl->device->CreateRenderTargetView(image->resource.Get(), nullptr,
                                         image->heap->GetCPUDescriptorHandleForHeapStart());
    return image;
}

std::shared_ptr<NativeGraphics> Adapter::graphics(const GraphicsDesc& desc) {
    auto graphics = std::make_shared<NativeGraphics>();
    D3D12_ROOT_SIGNATURE_DESC root{};
    root.Flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
    ComPtr<ID3DBlob> blob;
    check(D3D12SerializeRootSignature(&root, D3D_ROOT_SIGNATURE_VERSION_1, &blob, nullptr), "Serialize layout");
    check(impl->device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(),
                                            IID_PPV_ARGS(&graphics->root)), "Create graphics layout");
    std::vector<D3D12_INPUT_ELEMENT_DESC> input;
    for (auto attribute : desc.inputs) {
        const auto format = attribute.type == Attribute::Type::float2 ? DXGI_FORMAT_R32G32_FLOAT
                                                                     : DXGI_FORMAT_R32G32B32_FLOAT;
        input.push_back({"TEXCOORD", static_cast<UINT>(input.size()), format, 0, attribute.offset,
                         D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0});
    }
    D3D12_GRAPHICS_PIPELINE_STATE_DESC pso{};
    pso.pRootSignature = graphics->root.Get();
    pso.VS = {desc.vertex.data(), desc.vertex.size()};
    pso.PS = {desc.fragment.data(), desc.fragment.size()};
    pso.InputLayout = {input.data(), static_cast<UINT>(input.size())};
    pso.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    pso.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    pso.RasterizerState.DepthClipEnable = TRUE;
    pso.SampleMask = UINT_MAX;
    pso.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    pso.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    pso.NumRenderTargets = 1;
    pso.RTVFormats[0] = colorFormat;
    pso.SampleDesc.Count = 1;
    check(impl->device->CreateGraphicsPipelineState(&pso, IID_PPV_ARGS(&graphics->pipeline)), "Graphics pipeline");
    return graphics;
}

void Adapter::begin() {
    if (impl->pending || impl->open || impl->serial == UINT64_MAX - 1)
        throw std::logic_error("The D3D12 command slot is unavailable");
    check(impl->allocator->Reset(), "Reset graphics allocator");
    check(impl->list->Reset(impl->allocator.Get(), nullptr), "Reset graphics list");
    impl->open = true;
}

void Adapter::upload(NativeBuffer& buffer, std::span<const std::byte> bytes) {
    if (bytes.size() != buffer.desc.size) throw std::invalid_argument("Wrong D3D12 upload size");
    D3D12_RANGE empty{};
    void* mapping = nullptr;
    check(buffer.resource->Map(0, &empty, &mapping), "Map host-visible buffer");
    std::memcpy(mapping, bytes.data(), bytes.size());
    buffer.resource->Unmap(0, nullptr);
}

void Adapter::beginColor(NativeImage& image, Color clear) {
    const auto target = image.heap->GetCPUDescriptorHandleForHeapStart();
    impl->list->OMSetRenderTargets(1, &target, FALSE, nullptr);
    const float color[]{clear.r, clear.g, clear.b, clear.a};
    impl->list->ClearRenderTargetView(target, color, 0, nullptr);
    const D3D12_VIEWPORT viewport{0, 0, float(image.size.width), float(image.size.height), 0, 1};
    const D3D12_RECT rect{0, 0, LONG(image.size.width), LONG(image.size.height)};
    impl->list->RSSetViewports(1, &viewport);
    impl->list->RSSetScissorRects(1, &rect);
}

void Adapter::bind(NativeGraphics& graphics) {
    impl->list->SetGraphicsRootSignature(graphics.root.Get());
    impl->list->SetPipelineState(graphics.pipeline.Get());
    impl->list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
}

void Adapter::vertices(NativeBuffer& buffer, std::uint32_t stride) {
    const D3D12_VERTEX_BUFFER_VIEW view{buffer.resource->GetGPUVirtualAddress(), UINT(buffer.desc.size), stride};
    impl->list->IASetVertexBuffers(0, 1, &view);
}

void Adapter::indices(NativeBuffer& buffer) {
    const D3D12_INDEX_BUFFER_VIEW view{buffer.resource->GetGPUVirtualAddress(), UINT(buffer.desc.size),
                                       DXGI_FORMAT_R16_UINT};
    impl->list->IASetIndexBuffer(&view);
}

void Adapter::drawIndexed(std::uint32_t count) { impl->list->DrawIndexedInstanced(count, 1, 0, 0, 0); }
void Adapter::endColor() { impl->list->OMSetRenderTargets(0, nullptr, FALSE, nullptr); }

void Adapter::copy(NativeImage& image, NativeBuffer& buffer, Footprint layout) {
    const auto expected = rgba8Footprint(image.size, limits(), rowAlignment());
    if (layout.rowPitch != expected.rowPitch || layout.rowBytes != expected.rowBytes ||
        layout.size != expected.size || buffer.desc.use != BufferUse::readback || buffer.desc.size != layout.size)
        throw std::invalid_argument("Invalid D3D12 copy layout");
    impl->result = &buffer;
    D3D12_RESOURCE_BARRIER barrier{};
    barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    barrier.Transition = {image.resource.Get(), 0, D3D12_RESOURCE_STATE_RENDER_TARGET,
                          D3D12_RESOURCE_STATE_COPY_SOURCE};
    impl->list->ResourceBarrier(1, &barrier);
    D3D12_TEXTURE_COPY_LOCATION src{}, dst{};
    src.pResource = image.resource.Get();
    src.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
    dst.pResource = buffer.resource.Get();
    dst.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
    dst.PlacedFootprint.Footprint = {colorFormat, image.size.width, image.size.height, 1, layout.rowPitch};
    impl->list->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    std::swap(barrier.Transition.StateBefore, barrier.Transition.StateAfter);
    impl->list->ResourceBarrier(1, &barrier);
}

void Adapter::submit(Ticket ticket) {
    if (!ticket.domain.device || !ticket.domain.epoch || !ticket.serial || !impl->open || !impl->result ||
        (impl->accepted.serial && (ticket.domain != impl->accepted.domain || ticket.serial <= impl->accepted.serial)))
        throw std::invalid_argument("Invalid D3D12 submission ticket");
    check(impl->list->Close(), "Close graphics list");
    impl->open = false;
    ID3D12CommandList* lists[]{impl->list.Get()};
    impl->queue->ExecuteCommandLists(1, lists);
    impl->pending = true;
    impl->accepted = ticket;
    ++impl->serial;
#ifdef RHI_TEST_FAILURES
    if (impl->fault == Fault::lostSignal)
        throw std::runtime_error("Injected D3D12 signal loss after accepted queue submission");
#endif
    check(impl->queue->Signal(impl->fence.Get(), impl->serial), "Signal graphics completion");
}

Ticket Adapter::poll(NativeBuffer& buffer, Footprint layout, std::span<std::byte> destination) {
    if (!layout.rowPitch || !layout.rowBytes || layout.rowPitch < layout.rowBytes ||
        layout.size % layout.rowPitch || impl->result != &buffer)
        throw std::invalid_argument("Wrong D3D12 readback");
    if (!impl->pending) throw std::logic_error("Nothing submitted for D3D12 readback");
    const auto done = impl->fence->GetCompletedValue();
    if (done == UINT64_MAX) throw std::runtime_error("D3D12 device lost during readback");
    if (done < impl->serial) return {};
    const auto rows = layout.size / layout.rowPitch;
    if (destination.size() != rows * layout.rowBytes || buffer.desc.size < layout.size)
        throw std::invalid_argument("Wrong D3D12 readback size");
    void* mapping = nullptr;
    check(buffer.resource->Map(0, nullptr, &mapping), "Map readback");
    const auto* src = static_cast<const std::byte*>(mapping);
    for (std::size_t row = 0; row < rows; ++row)
        std::memcpy(destination.data() + row * layout.rowBytes, src + row * layout.rowPitch, layout.rowBytes);
    D3D12_RANGE empty{};
    buffer.resource->Unmap(0, &empty);
    impl->pending = false;
    impl->result = nullptr;
    return impl->accepted;
}

void Adapter::abandon() noexcept {
    if (impl->open) {
        impl->result = nullptr;
        (void)impl->list->Close();
        impl->open = false;
    }
}

void Adapter::close() noexcept {
    if (!impl) return;
    abandon();
    if (impl->pending) {
        // The original signal may have failed after ExecuteCommandLists. Never
        // interpret a failed signal as completion. Retry only on a live device.
        while (impl->fence->GetCompletedValue() < impl->serial) {
            if (FAILED(impl->device->GetDeviceRemovedReason())) break;
            if (SUCCEEDED(impl->queue->Signal(impl->fence.Get(), impl->serial))) {
                (void)impl->fence->SetEventOnCompletion(impl->serial, nullptr);
            } else {
                Sleep(1);
            }
        }
    }
    impl.reset();
}

} // namespace engine::gpu::rhi
