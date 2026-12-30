// SPDX-License-Identifier: MIT
#include "../rhi/adapter.hpp"

#include <webgpu/webgpu_cpp.h>

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace engine::gpu::rhi {
struct NativeBuffer {
    wgpu::Buffer buffer;
    BufferDesc desc;
    std::uint64_t allocation;
};

struct NativeImage {
    wgpu::Texture texture;
    wgpu::TextureView view;
    Extent extent;
};

struct NativeGraphics {
    wgpu::RenderPipeline pipeline;
    std::uint32_t stride;
};

namespace {
constexpr auto format = wgpu::TextureFormat::RGBA8Unorm;
constexpr auto spontaneous = wgpu::CallbackMode::AllowSpontaneous;

wgpu::ShaderModule shader(const wgpu::Device& device, std::span<const std::byte> bytes) {
    if (bytes.empty()) throw std::invalid_argument("Empty WGSL module");
    wgpu::ShaderSourceWGSL source;
    source.code = std::string_view(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    const wgpu::ShaderModuleDescriptor desc{.nextInChain = &source};
    return device.CreateShaderModule(&desc);
}

// The browser dispatches both promises on the module's event loop. They keep
// the native objects alive independently of the caller, even on early close.
// No callback references the adapter, the flight or application memory.
struct Batch {
    wgpu::CommandEncoder encoder;
    wgpu::RenderPassEncoder pass;
    std::vector<wgpu::Buffer> transfers;
    wgpu::Texture texture;
    wgpu::TextureView view;
    wgpu::RenderPipeline pipeline;
    wgpu::Buffer vertex, index, output;
    std::uint32_t stride = 0;
    std::uint64_t indexCount = 0;
    Footprint layout{};
    Ticket queued{}, mapped{};
    bool submitted = false, failed = false;
#ifdef RHI_TEST_FAILURES
    wgpu::CommandBuffer firstUpload;
#endif

    ~Batch() {
        if (mapped.serial && output.GetMapState() == wgpu::BufferMapState::Mapped)
            output.Unmap();
    }
};
} // namespace

struct Adapter::Impl {
    wgpu::Device device = wgpu::Device::Acquire(emscripten_webgpu_get_device());
    wgpu::Queue queue;
    wgpu::Limits enabled;
    std::string name;
    std::shared_ptr<Batch> batch;
#ifdef RHI_TEST_FAILURES
    Fault fault = Fault::none;
#endif

    Batch& recording() {
        if (!batch || batch->submitted) throw std::logic_error("No WebGPU recording");
        return *batch;
    }
};

#ifdef RHI_TEST_FAILURES
Adapter::Adapter(Fault fail) : impl(std::make_unique<Impl>()) {
#else
Adapter::Adapter() : impl(std::make_unique<Impl>()) {
#endif
    if (!impl->device || impl->device.GetLimits(&impl->enabled) != wgpu::Status::Success)
        throw std::runtime_error("Missing preinitialized WebGPU device or limits");
    impl->queue = impl->device.GetQueue();
#ifdef RHI_TEST_FAILURES
    impl->fault = fail;
    if (fail == Fault::partialCreation) throw std::runtime_error("Injected WebGPU partial creation failure");
#endif
    wgpu::AdapterInfo info;
    if (impl->device.GetAdapterInfo(&info) != wgpu::Status::Success)
        throw std::runtime_error("WebGPU adapter information unavailable");
    for (std::string_view field : {info.vendor, info.architecture, info.device, info.description}) {
        if (field.empty()) continue;
        if (!impl->name.empty()) impl->name += ' ';
        impl->name += field;
    }
    if (impl->name.empty()) impl->name = "WebGPU (adapter details withheld)";
}

Adapter::~Adapter() { close(); }
std::string_view Adapter::name() const noexcept { return impl->name; }
Limits Adapter::limits() const noexcept {
    if (!impl->device) return {};
    // RGBA8Unorm renderability at 1x and 4x and single-sample copy are core WebGPU capabilities.
    const auto maximum = std::min<std::uint64_t>(impl->enabled.maxBufferSize, std::numeric_limits<std::size_t>::max());
    return {maximum & ~std::uint64_t{3}, impl->enabled.maxTextureDimension2D, 1u | 4u, true};
}
std::uint32_t Adapter::rowAlignment() const noexcept { return 256; }

std::shared_ptr<NativeBuffer> Adapter::buffer(BufferDesc desc) {
    if (!desc.size || desc.size > limits().maxBufferBytes) throw std::length_error("Invalid WebGPU buffer size");
    wgpu::BufferUsage usage = wgpu::BufferUsage::CopyDst;
    switch (desc.use) {
    case BufferUse::vertex: usage |= wgpu::BufferUsage::Vertex; break;
    case BufferUse::index16: usage |= wgpu::BufferUsage::Index; break;
    case BufferUse::readback: usage |= wgpu::BufferUsage::MapRead; break;
    }
    const auto allocation = (desc.size + 3) & ~std::uint64_t{3};
    const wgpu::BufferDescriptor info{.usage = usage, .size = allocation};
    return std::make_shared<NativeBuffer>(impl->device.CreateBuffer(&info), desc, allocation);
}

std::shared_ptr<NativeImage> Adapter::target(Extent extent) {
    (void)rgba8Footprint(extent, limits(), rowAlignment());
    const wgpu::TextureDescriptor info{
        .usage = wgpu::TextureUsage::RenderAttachment | wgpu::TextureUsage::CopySrc,
        .size = {extent.width, extent.height, 1}, .format = format};
    auto texture = impl->device.CreateTexture(&info);
    return std::make_shared<NativeImage>(texture, texture.CreateView(), extent);
}

std::shared_ptr<NativeGraphics> Adapter::graphics(const GraphicsDesc& desc) {
    if (!impl->device) throw std::logic_error("WebGPU adapter closed");
    if (!desc.stride || desc.stride % 4 || desc.stride > impl->enabled.maxVertexBufferArrayStride ||
        desc.inputs.empty() || desc.inputs.size() > impl->enabled.maxVertexAttributes)
        throw std::invalid_argument("Invalid WebGPU vertex layout");
    std::vector<wgpu::VertexAttribute> attributes;
    for (const auto& input : desc.inputs) {
        const auto xy = input.type == Attribute::Type::float2;
        if (input.offset % 4 || !ByteRange{input.offset, xy ? 8u : 12u}.fits(desc.stride))
            throw std::invalid_argument("Invalid WebGPU vertex attribute");
        attributes.push_back({.format = xy ? wgpu::VertexFormat::Float32x2 : wgpu::VertexFormat::Float32x3,
                              .offset = input.offset, .shaderLocation = std::uint32_t(attributes.size())});
    }
    const wgpu::VertexBufferLayout layout{.stepMode = wgpu::VertexStepMode::Vertex, .arrayStride = desc.stride,
                                          .attributeCount = attributes.size(), .attributes = attributes.data()};
    const wgpu::ColorTargetState color{.format = format};
    // Each supplied module has one entry for its stage. Let WebGPU select it.
    const wgpu::FragmentState fragment{.module = shader(impl->device, desc.fragment),
                                       .targetCount = 1, .targets = &color};
    const wgpu::RenderPipelineDescriptor info{
        .vertex = {.module = shader(impl->device, desc.vertex), .bufferCount = 1, .buffers = &layout},
        .primitive = {.topology = wgpu::PrimitiveTopology::TriangleList}, .fragment = &fragment};
    return std::make_shared<NativeGraphics>(impl->device.CreateRenderPipeline(&info), desc.stride);
}

void Adapter::begin() {
    if (!impl->device || impl->batch) throw std::logic_error("WebGPU adapter closed or occupied");
    auto batch = std::make_shared<Batch>();
    batch->encoder = impl->device.CreateCommandEncoder();
    impl->batch = std::move(batch);
}

void Adapter::upload(NativeBuffer& destination, std::span<const std::byte> bytes) {
    auto& batch = impl->recording();
    if (batch.texture || bytes.size() != destination.desc.size)
        throw std::invalid_argument("WebGPU upload must cover the logical buffer before rendering");
    // Only the allocation and the copy are rounded up. Mapping at creation
    // takes an owned snapshot without a queue operation during recording.
    const wgpu::BufferDescriptor info{.usage = wgpu::BufferUsage::CopySrc, .size = destination.allocation,
                                      .mappedAtCreation = true};
    auto staging = impl->device.CreateBuffer(&info);
    auto* data = static_cast<std::byte*>(staging.GetMappedRange());
    if (!data) throw std::runtime_error("WebGPU staging map failed");
    std::memcpy(data, bytes.data(), bytes.size());
    std::memset(data + bytes.size(), 0, static_cast<std::size_t>(destination.allocation) - bytes.size());
    staging.Unmap();
    batch.transfers.push_back(staging);
    batch.transfers.push_back(destination.buffer);
#ifdef RHI_TEST_FAILURES
    if (impl->fault == Fault::afterUpload && !batch.firstUpload) {
        auto first = impl->device.CreateCommandEncoder();
        first.CopyBufferToBuffer(staging, 0, destination.buffer, 0, destination.allocation);
        batch.firstUpload = first.Finish();
        return;
    }
#endif
    batch.encoder.CopyBufferToBuffer(staging, 0, destination.buffer, 0, destination.allocation);
}

void Adapter::beginColor(NativeImage& image, Color clear) {
    auto& batch = impl->recording();
    if (batch.texture) throw std::logic_error("WebGPU color pass already recorded");
    batch.texture = image.texture;
    batch.view = image.view;
    const wgpu::RenderPassColorAttachment attachment{
        .view = image.view, .loadOp = wgpu::LoadOp::Clear, .storeOp = wgpu::StoreOp::Store,
        .clearValue = {clear.r, clear.g, clear.b, clear.a}};
    const wgpu::RenderPassDescriptor info{.colorAttachmentCount = 1, .colorAttachments = &attachment};
    batch.pass = batch.encoder.BeginRenderPass(&info);
}

void Adapter::bind(NativeGraphics& program) {
    auto& batch = impl->recording();
    if (!batch.pass) throw std::logic_error("No WebGPU color pass");
    batch.pipeline = program.pipeline;
    batch.stride = program.stride;
    batch.pass.SetPipeline(batch.pipeline);
}

void Adapter::vertices(NativeBuffer& buffer, std::uint32_t stride) {
    auto& batch = impl->recording();
    if (!batch.pass || !batch.pipeline || stride != batch.stride || buffer.desc.use != BufferUse::vertex ||
        buffer.desc.size % stride)
        throw std::invalid_argument("Invalid WebGPU vertex binding");
    batch.vertex = buffer.buffer;
    batch.pass.SetVertexBuffer(0, batch.vertex, 0, buffer.desc.size);
}

void Adapter::indices(NativeBuffer& buffer) {
    auto& batch = impl->recording();
    if (!batch.pass || buffer.desc.use != BufferUse::index16 || buffer.desc.size % 2)
        throw std::invalid_argument("Invalid WebGPU index binding");
    batch.index = buffer.buffer;
    batch.indexCount = buffer.desc.size / 2;
    batch.pass.SetIndexBuffer(batch.index, wgpu::IndexFormat::Uint16, 0, buffer.desc.size);
}

void Adapter::drawIndexed(std::uint32_t count) {
    auto& batch = impl->recording();
    if (!batch.pass || !batch.pipeline || !batch.vertex || !count || count > batch.indexCount)
        throw std::invalid_argument("Invalid WebGPU indexed draw");
    batch.pass.DrawIndexed(count);
}

void Adapter::endColor() {
    auto& batch = impl->recording();
    if (!batch.pass) throw std::logic_error("No WebGPU color pass");
    batch.pass.End();
    batch.pass = nullptr;
}

void Adapter::copy(NativeImage& image, NativeBuffer& buffer, Footprint layout) {
    auto& batch = impl->recording();
    const auto expected = rgba8Footprint(image.extent, limits(), rowAlignment());
    if (batch.pass || batch.output || batch.texture.Get() != image.texture.Get() ||
        buffer.desc.use != BufferUse::readback || buffer.desc.size != layout.size ||
        expected.rowPitch != layout.rowPitch || expected.rowBytes != layout.rowBytes || expected.size != layout.size)
        throw std::invalid_argument("Invalid WebGPU readback");
    batch.layout = layout;
    batch.output = buffer.buffer;
    const wgpu::TexelCopyTextureInfo source{.texture = image.texture};
    const wgpu::TexelCopyBufferInfo destination{
        .layout = {.bytesPerRow = layout.rowPitch, .rowsPerImage = image.extent.height}, .buffer = batch.output};
    const wgpu::Extent3D size{image.extent.width, image.extent.height, 1};
    batch.encoder.CopyTextureToBuffer(&source, &destination, &size);
}

void Adapter::submit(Ticket ticket) {
    const auto batch = impl->batch;
    if (!batch || batch->submitted || !batch->output || !ticket.serial)
        throw std::logic_error("Incomplete WebGPU submission");
    auto commands = batch->encoder.Finish();
#ifdef RHI_TEST_FAILURES
    if (impl->fault == Fault::afterUpload) {
        if (!batch->firstUpload) throw std::logic_error("No WebGPU upload to submit");
        commands = batch->firstUpload;
    }
#endif
    batch->submitted = true;
    impl->queue.Submit(1, &commands);
    impl->queue.OnSubmittedWorkDone(spontaneous, [batch, ticket](wgpu::QueueWorkDoneStatus status, wgpu::StringView) {
        if (status == wgpu::QueueWorkDoneStatus::Success) batch->queued = ticket;
        else batch->failed = true;
    });
#ifdef RHI_TEST_FAILURES
    if (impl->fault == Fault::afterUpload) throw std::runtime_error("Injected WebGPU failure after upload");
    if (impl->fault == Fault::lostSignal) throw std::runtime_error("Injected WebGPU lost signal");
#endif
    batch->output.MapAsync(wgpu::MapMode::Read, 0, static_cast<std::size_t>(batch->layout.size), spontaneous,
                           [batch, ticket](wgpu::MapAsyncStatus status, wgpu::StringView) {
        if (status == wgpu::MapAsyncStatus::Success) batch->mapped = ticket;
        else batch->failed = true;
    });
}

Ticket Adapter::poll(NativeBuffer& buffer, Footprint layout, std::span<std::byte> destination) {
    auto& batch = impl->batch;
    if (!batch || !batch->submitted || batch->output.Get() != buffer.buffer.Get() ||
        batch->layout.rowBytes != layout.rowBytes || batch->layout.rowPitch != layout.rowPitch ||
        batch->layout.size != layout.size)
        throw std::invalid_argument("Wrong WebGPU readback or footprint");
    if (batch->failed) throw std::runtime_error("WebGPU work or map failed");
    if (!batch->queued.serial || !batch->mapped.serial) return {};
    if (batch->queued != batch->mapped) throw std::runtime_error("WebGPU completion tickets differ");
    const auto rows = static_cast<std::size_t>(layout.size / layout.rowPitch);
    if (destination.size() != rows * layout.rowBytes) throw std::length_error("Wrong RGBA8 destination size");
    const auto* pixels = static_cast<const std::byte*>(batch->output.GetConstMappedRange());
    if (!pixels) throw std::runtime_error("WebGPU readback map unavailable");
    for (std::size_t row = 0; row < rows; ++row)
        std::memcpy(destination.data() + row * layout.rowBytes, pixels + row * layout.rowPitch, layout.rowBytes);
    const auto completed = batch->mapped;
    batch.reset();
    return completed;
}

void Adapter::abandon() noexcept {
    if (impl->batch && !impl->batch->submitted) impl->batch.reset();
}

void Adapter::close() noexcept {
    // Submitted work drains through its own callbacks. The preinitialized
    // device belongs to the host, including device-loss handling and teardown.
    impl->batch.reset();
    impl->queue = nullptr;
    impl->device = nullptr;
}

} // namespace engine::gpu::rhi
