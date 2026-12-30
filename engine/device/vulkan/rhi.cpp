// SPDX-License-Identifier: MIT
#include "../rhi/adapter.hpp"

#include <vulkan/vulkan_core.h>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

namespace engine::gpu::rhi {
namespace {

constexpr auto format = VK_FORMAT_R8G8B8A8_UNORM;
constexpr VkImageUsageFlags targetUse = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
constexpr VkImageSubresourceRange colorRange{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

struct LogicalDevice final {
    VkInstance instance{};
    VkPhysicalDevice physical{};
    VkDevice handle{};
    VkQueue queue{};
    VkRenderPass pass{};
    VkPipelineLayout layout{};
    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceMemoryProperties memory{};
    Limits supported{};
    uint32_t family{}, alignment{};
    bool lost = false;

    LogicalDevice() = default;
    LogicalDevice(const LogicalDevice&) = delete;
    LogicalDevice& operator=(const LogicalDevice&) = delete;

    ~LogicalDevice() {
        if (handle) {
            vkDestroyPipelineLayout(handle, layout, nullptr);
            vkDestroyRenderPass(handle, pass, nullptr);
            vkDestroyDevice(handle, nullptr);
        }
        if (instance) vkDestroyInstance(instance, nullptr);
    }

    void check(VkResult result, const char* operation) {
        if (result == VK_SUCCESS) return;
        if (result == VK_ERROR_DEVICE_LOST) lost = true;
        throw std::runtime_error(std::string(operation) + (lost ? ": Vulkan device lost, VkResult " : ": VkResult ") +
                                 std::to_string(result));
    }

    // Only publish successfully created handles, even if a failed driver call clobbers the output.
    template <class T, class Function, class Info> T make(Function create, const Info& info, const char* operation) {
        T result{};
        check(create(handle, &info, nullptr, &result), operation);
        return result;
    }

    void select() {
        uint32_t count{};
        check(vkEnumeratePhysicalDevices(instance, &count, nullptr), "Enumerate Vulkan devices");
        std::vector<VkPhysicalDevice> candidates(count);
        if (count) check(vkEnumeratePhysicalDevices(instance, &count, candidates.data()), "List Vulkan devices");
        candidates.resize(count);
        VkImageFormatProperties image{};
        for (auto gpu : candidates) {
            VkPhysicalDeviceProperties p{};
            vkGetPhysicalDeviceProperties(gpu, &p);
            if (p.apiVersion < VK_API_VERSION_1_1 || (p.deviceType != VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU &&
                                                      p.deviceType != VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU))
                continue;
            uint32_t n{};
            vkGetPhysicalDeviceQueueFamilyProperties(gpu, &n, nullptr);
            std::vector<VkQueueFamilyProperties> families(n);
            vkGetPhysicalDeviceQueueFamilyProperties(gpu, &n, families.data());
            uint32_t q = 0;
            while (q != n && !(families[q].queueFlags & VK_QUEUE_GRAPHICS_BIT))
                ++q;
            if (q == n) continue;
            VkImageFormatProperties caps{};
            const auto code = vkGetPhysicalDeviceImageFormatProperties(gpu, format, VK_IMAGE_TYPE_2D,
                                                                       VK_IMAGE_TILING_OPTIMAL, targetUse, 0, &caps);
            if (code == VK_ERROR_FORMAT_NOT_SUPPORTED) continue;
            check(code, "Query Vulkan RGBA8 limits");
            if (!(caps.sampleCounts & VK_SAMPLE_COUNT_1_BIT)) continue;
            physical = gpu;
            props = p;
            family = q;
            image = caps;
            if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) break;
        }
        if (!physical) throw std::runtime_error("No Vulkan 1.1 hardware graphics queue with copyable RGBA8 targets");

        VkPhysicalDeviceMaintenance3Properties sizes{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MAINTENANCE_3_PROPERTIES};
        VkPhysicalDeviceProperties2 details{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &sizes};
        vkGetPhysicalDeviceProperties2(physical, &details);
        vkGetPhysicalDeviceMemoryProperties(physical, &memory);
        VkDeviceSize hostBytes{};
        for (uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
            const auto& type = memory.memoryTypes[i];
            if (type.propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
                hostBytes = std::max(hostBytes, memory.memoryHeaps[type.heapIndex].size);
        }
        const auto& l = props.limits;
        supported.maxBufferBytes = std::min(hostBytes, sizes.maxMemoryAllocationSize);
        supported.maxTexture2D =
            std::min({l.maxImageDimension2D, l.maxFramebufferWidth, l.maxFramebufferHeight, l.maxViewportDimensions[0],
                      l.maxViewportDimensions[1], image.maxExtent.width, image.maxExtent.height});
        supported.rgba8Samples = image.sampleCounts & l.framebufferColorSampleCounts;
        supported.rgba8CopySource = true; // Query above includes TRANSFER_SRC.
        const auto row = std::max<VkDeviceSize>(4, l.optimalBufferCopyRowPitchAlignment);
        if (row > UINT32_MAX) throw std::length_error("Vulkan copy alignment exceeds the footprint range");
        alignment = static_cast<uint32_t>(row);
    }

    void open() {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.apiVersion = VK_API_VERSION_1_1;
        VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        ci.pApplicationInfo = &app;
        VkInstance created{};
        check(vkCreateInstance(&ci, nullptr, &created), "Create Vulkan 1.1 instance");
        instance = created;
        select();

        const float priority = 1.f;
        VkDeviceQueueCreateInfo q{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        q.queueFamilyIndex = family;
        q.queueCount = 1;
        q.pQueuePriorities = &priority;
        VkDeviceCreateInfo info{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        info.queueCreateInfoCount = 1;
        info.pQueueCreateInfos = &q;
        VkDevice device{};
        check(vkCreateDevice(physical, &info, nullptr, &device), "Create Vulkan graphics device");
        handle = device;
        vkGetDeviceQueue(handle, family, 0, &queue);

        VkAttachmentDescription color{};
        color.format = format;
        color.samples = VK_SAMPLE_COUNT_1_BIT;
        color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        color.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        color.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        color.initialLayout = color.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        const VkAttachmentReference ref{0, color.initialLayout};
        VkSubpassDescription subpass{};
        subpass.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        subpass.colorAttachmentCount = 1;
        subpass.pColorAttachments = &ref;
        VkRenderPassCreateInfo render{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
        render.attachmentCount = 1;
        render.pAttachments = &color;
        render.subpassCount = 1;
        render.pSubpasses = &subpass;
        pass = make<VkRenderPass>(vkCreateRenderPass, render, "Create Vulkan color pass");
        const VkPipelineLayoutCreateInfo empty{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        layout = make<VkPipelineLayout>(vkCreatePipelineLayout, empty, "Create Vulkan graphics layout");
    }

    VkDeviceMemory allocate(VkMemoryRequirements requirements, VkMemoryDedicatedAllocateInfo resource,
                            VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred, bool* coherent = nullptr) {
        uint32_t selected = UINT32_MAX;
        for (uint32_t i = 0; i < memory.memoryTypeCount; ++i) {
            const auto& type = memory.memoryTypes[i];
            if (!(requirements.memoryTypeBits & (1u << i)) || (type.propertyFlags & required) != required ||
                requirements.size > memory.memoryHeaps[type.heapIndex].size)
                continue;
            if (selected == UINT32_MAX) selected = i;
            if ((type.propertyFlags & preferred) == preferred) {
                selected = i;
                break;
            }
        }
        if (selected == UINT32_MAX) throw std::runtime_error("No compatible Vulkan memory type");
        if (coherent)
            *coherent = (memory.memoryTypes[selected].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
        VkMemoryAllocateInfo info{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        info.pNext = &resource;
        info.allocationSize = requirements.size;
        info.memoryTypeIndex = selected;
        return make<VkDeviceMemory>(vkAllocateMemory, info, "Allocate Vulkan memory");
    }
};

struct Shader final {
    LogicalDevice& owner;
    VkShaderModule handle{};
    Shader(LogicalDevice& device, std::span<const std::byte> code) : owner(device) {
        if (code.empty() || code.size() % sizeof(uint32_t)) throw std::invalid_argument("Invalid SPIR-V size");
        std::vector<uint32_t> words(code.size() / sizeof(uint32_t));
        std::memcpy(words.data(), code.data(), code.size());
        if (words.front() != 0x07230203u || words.size() < 5) throw std::invalid_argument("Invalid SPIR-V header");
        VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        info.codeSize = code.size();
        info.pCode = words.data();
        handle = owner.make<VkShaderModule>(vkCreateShaderModule, info, "Create SPIR-V module");
    }
    Shader(const Shader&) = delete;
    Shader& operator=(const Shader&) = delete;
    ~Shader() { vkDestroyShaderModule(owner.handle, handle, nullptr); }
};

} // namespace

// Flight owns all submission pins. The device survives close until the last pin or unused object is gone.
struct NativeBuffer {
    std::shared_ptr<LogicalDevice> owner;
    BufferDesc desc{};
    VkBuffer handle{};
    VkDeviceMemory memory{};
    void* mapped{};
    bool coherent{};
    ~NativeBuffer() {
        if (mapped) vkUnmapMemory(owner->handle, memory);
        vkDestroyBuffer(owner->handle, handle, nullptr);
        vkFreeMemory(owner->handle, memory, nullptr);
    }
    VkMappedMemoryRange range() const {
        // Each allocation is mapped in full, including the final partial non-coherent atom.
        return {VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, memory, 0, VK_WHOLE_SIZE};
    }
};

struct NativeImage {
    std::shared_ptr<LogicalDevice> owner;
    Extent extent{};
    VkImage handle{};
    VkDeviceMemory memory{};
    VkImageView view{};
    VkFramebuffer framebuffer{};
    ~NativeImage() {
        vkDestroyFramebuffer(owner->handle, framebuffer, nullptr);
        vkDestroyImageView(owner->handle, view, nullptr);
        vkDestroyImage(owner->handle, handle, nullptr);
        vkFreeMemory(owner->handle, memory, nullptr);
    }
};

struct NativeGraphics {
    std::shared_ptr<LogicalDevice> owner;
    VkPipeline handle{};
    uint32_t stride{};
    ~NativeGraphics() { vkDestroyPipeline(owner->handle, handle, nullptr); }
};

struct Adapter::Impl {
    enum class Phase { idle, recording, color, rendered, copied, uncertain, submitted, closed };
    std::shared_ptr<LogicalDevice> device = std::make_shared<LogicalDevice>();
    VkCommandPool pool{};
    VkCommandBuffer commands{};
    VkFence fence{};
    Ticket pending{}, completed{};
#ifdef RHI_TEST_FAILURES
    Fault fault = Fault::none;
#endif
    Phase phase = Phase::idle;
    NativeImage* active{};
    NativeBuffer* result{};
    Footprint layout{};
    uint32_t programStride{}, vertexStride{};
    uint64_t indexBytes{};

    void open() {
        device->open();
        VkCommandPoolCreateInfo info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        info.queueFamilyIndex = device->family;
        pool = device->make<VkCommandPool>(vkCreateCommandPool, info, "Create Vulkan command pool");
#ifdef RHI_TEST_FAILURES
        if (fault == Fault::partialCreation)
            throw std::runtime_error("Injected Vulkan partial creation failure after command pool creation");
#endif
        VkCommandBufferAllocateInfo allocation{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        allocation.commandPool = pool;
        allocation.commandBufferCount = 1;
        allocation.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        device->check(vkAllocateCommandBuffers(device->handle, &allocation, &commands), "Allocate Vulkan commands");
        const VkFenceCreateInfo completion{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
        fence = device->make<VkFence>(vkCreateFence, completion, "Create Vulkan completion fence");
    }

    void ready() const {
        if (!device || device->lost || phase == Phase::uncertain) throw std::logic_error("Inactive Vulkan adapter");
    }
    void require(Phase expected) const {
        ready();
        if (phase != expected) throw std::logic_error("Unexpected Vulkan recording phase");
    }
    void owns(const std::shared_ptr<LogicalDevice>& owner) const {
        if (owner != device) throw std::invalid_argument("Foreign Vulkan resource");
    }
    void reset() noexcept {
        pending = {};
        active = nullptr;
        result = nullptr;
        programStride = vertexStride = 0;
        indexBytes = 0;
        phase = Phase::idle;
    }

    void close() noexcept {
        if (!device) return;
        if (device->handle) {
            // Flight still owns the references. Even a failed notification can have
            // an accepted native fence. Never wait on a fence for a failed submit.
            if (phase == Phase::submitted || phase == Phase::uncertain) {
                for (;;) {
                    constexpr uint64_t sliceNs = 100'000'000;
                    const auto status = pending.serial
                                            ? vkWaitForFences(device->handle, 1, &fence, VK_TRUE, sliceNs)
                                            : vkQueueWaitIdle(device->queue);
                    if (status == VK_SUCCESS || status == VK_ERROR_DEVICE_LOST) break;
                    if (status == VK_TIMEOUT) continue;
                    // A host allocation failure during the wait proves nothing. Keep
                    // the caller's pins live until completion or actual device loss.
                    const auto retry = vkDeviceWaitIdle(device->handle);
                    if (retry == VK_SUCCESS || retry == VK_ERROR_DEVICE_LOST) break;
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }
            }
            vkDestroyCommandPool(device->handle, pool, nullptr);
            vkDestroyFence(device->handle, fence, nullptr);
        }
        reset();
        phase = Phase::closed;
        device.reset();
    }
    ~Impl() { close(); }

    void bufferBarrier(const NativeBuffer& buffer, VkPipelineStageFlags src, VkAccessFlags before,
                       VkPipelineStageFlags dst, VkAccessFlags after) const {
        VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
        barrier.srcAccessMask = before;
        barrier.dstAccessMask = after;
        barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.buffer = buffer.handle;
        barrier.size = buffer.desc.size;
        vkCmdPipelineBarrier(commands, src, dst, 0, 0, nullptr, 1, &barrier, 0, nullptr);
    }

    void transition(const NativeImage& target, VkImageLayout oldLayout, VkImageLayout newLayout,
                    VkPipelineStageFlags src, VkAccessFlags before, VkPipelineStageFlags dst,
                    VkAccessFlags after) const {
        VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        barrier.srcAccessMask = before;
        barrier.dstAccessMask = after;
        barrier.oldLayout = oldLayout;
        barrier.newLayout = newLayout;
        barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = target.handle;
        barrier.subresourceRange = colorRange;
        vkCmdPipelineBarrier(commands, src, dst, 0, 0, nullptr, 0, nullptr, 1, &barrier);
    }
};

#ifdef RHI_TEST_FAILURES
Adapter::Adapter(Fault fail) : impl(std::make_unique<Impl>()) {
    impl->fault = fail;
#else
Adapter::Adapter() : impl(std::make_unique<Impl>()) {
#endif
    impl->open();
}
Adapter::~Adapter() = default;
void Adapter::close() noexcept {
    impl->close();
}

std::string_view Adapter::name() const noexcept {
    return impl->device ? std::string_view(impl->device->props.deviceName) : std::string_view{};
}
Limits Adapter::limits() const noexcept {
    return impl->device ? impl->device->supported : Limits{};
}
uint32_t Adapter::rowAlignment() const noexcept {
    return impl->device ? impl->device->alignment : 0;
}

std::shared_ptr<NativeBuffer> Adapter::buffer(BufferDesc desc) {
    impl->ready();
    if (!desc.size || desc.size > limits().maxBufferBytes) throw std::length_error("Invalid Vulkan buffer size");
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = desc.size;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    switch (desc.use) {
    case BufferUse::vertex: info.usage = VK_BUFFER_USAGE_VERTEX_BUFFER_BIT; break;
    case BufferUse::index16:
        if (desc.size % sizeof(uint16_t)) throw std::invalid_argument("Partial Vulkan 16-bit index");
        info.usage = VK_BUFFER_USAGE_INDEX_BUFFER_BIT;
        break;
    case BufferUse::readback: info.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT; break;
    default: throw std::invalid_argument("Unknown Vulkan buffer use");
    }

    auto b = std::make_shared<NativeBuffer>();
    b->owner = impl->device;
    b->desc = desc;
    auto& d = *b->owner;
    b->handle = d.make<VkBuffer>(vkCreateBuffer, info, "Create Vulkan buffer");
    VkMemoryRequirements requirements{};
    vkGetBufferMemoryRequirements(d.handle, b->handle, &requirements);
    const auto preferred =
        desc.use == BufferUse::readback ? VK_MEMORY_PROPERTY_HOST_CACHED_BIT : VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkMemoryDedicatedAllocateInfo dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, nullptr,
                                                  VK_NULL_HANDLE, b->handle};
    b->memory = d.allocate(requirements, dedicated, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT, preferred, &b->coherent);
    d.check(vkBindBufferMemory(d.handle, b->handle, b->memory, 0), "Bind Vulkan buffer memory");
    void* mapped{};
    d.check(vkMapMemory(d.handle, b->memory, 0, VK_WHOLE_SIZE, 0, &mapped), "Map Vulkan buffer");
    b->mapped = mapped;
    return b;
}

std::shared_ptr<NativeImage> Adapter::target(Extent extent) {
    impl->ready();
    (void)rgba8Footprint(extent, limits(), rowAlignment());
    auto image = std::make_shared<NativeImage>();
    image->owner = impl->device;
    image->extent = extent;
    auto& d = *image->owner;
    VkImageCreateInfo info{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = format;
    info.extent = {extent.width, extent.height, 1};
    info.mipLevels = info.arrayLayers = 1;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = targetUse;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    image->handle = d.make<VkImage>(vkCreateImage, info, "Create Vulkan target");
    VkMemoryRequirements requirements{};
    vkGetImageMemoryRequirements(d.handle, image->handle, &requirements);
    const VkMemoryDedicatedAllocateInfo dedicated{VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO, nullptr,
                                                  image->handle, VK_NULL_HANDLE};
    image->memory = d.allocate(requirements, dedicated, 0, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    d.check(vkBindImageMemory(d.handle, image->handle, image->memory, 0), "Bind Vulkan image memory");

    VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    view.image = image->handle;
    view.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view.format = format;
    view.subresourceRange = colorRange;
    image->view = d.make<VkImageView>(vkCreateImageView, view, "Create Vulkan color view");
    VkFramebufferCreateInfo frame{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
    frame.renderPass = d.pass;
    frame.attachmentCount = 1;
    frame.pAttachments = &image->view;
    frame.width = extent.width;
    frame.height = extent.height;
    frame.layers = 1;
    image->framebuffer = d.make<VkFramebuffer>(vkCreateFramebuffer, frame, "Create Vulkan framebuffer");
    return image;
}

std::shared_ptr<NativeGraphics> Adapter::graphics(const GraphicsDesc& desc) {
    impl->ready();
    auto& d = *impl->device;
    const auto& l = d.props.limits;
    if (!desc.stride || desc.stride % sizeof(float) || desc.stride > l.maxVertexInputBindingStride ||
        desc.inputs.empty() || desc.inputs.size() > l.maxVertexInputAttributes)
        throw std::invalid_argument("Invalid Vulkan vertex layout");
    std::vector<VkVertexInputAttributeDescription> attributes;
    attributes.reserve(desc.inputs.size());
    for (const auto& input : desc.inputs) {
        VkFormat type{};
        uint32_t width{};
        switch (input.type) {
        case Attribute::Type::float2:
            type = VK_FORMAT_R32G32_SFLOAT;
            width = 8;
            break;
        case Attribute::Type::float3:
            type = VK_FORMAT_R32G32B32_SFLOAT;
            width = 12;
            break;
        default: throw std::invalid_argument("Unsupported Vulkan attribute");
        }
        if (input.offset > l.maxVertexInputAttributeOffset || input.offset % sizeof(float) ||
            !ByteRange{input.offset, width}.fits(desc.stride))
            throw std::invalid_argument("Invalid Vulkan attribute offset");
        VkFormatProperties support{};
        vkGetPhysicalDeviceFormatProperties(d.physical, type, &support);
        if (!(support.bufferFeatures & VK_FORMAT_FEATURE_VERTEX_BUFFER_BIT))
            throw std::runtime_error("Vulkan device cannot read the vertex attribute format");
        attributes.push_back({static_cast<uint32_t>(attributes.size()), 0, type, input.offset});
    }
    const Shader vertex(d, desc.vertex), fragment(d, desc.fragment);
    const VkPipelineShaderStageCreateInfo stages[] = {{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                                                       VK_SHADER_STAGE_VERTEX_BIT, vertex.handle, "main", nullptr},
                                                      {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                                                       VK_SHADER_STAGE_FRAGMENT_BIT, fragment.handle, "main", nullptr}};
    const VkVertexInputBindingDescription binding{0, desc.stride, VK_VERTEX_INPUT_RATE_VERTEX};
    VkPipelineVertexInputStateCreateInfo inputs{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    inputs.vertexBindingDescriptionCount = 1;
    inputs.pVertexBindingDescriptions = &binding;
    inputs.vertexAttributeDescriptionCount = static_cast<uint32_t>(attributes.size());
    inputs.pVertexAttributeDescriptions = attributes.data();
    VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo view{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    view.viewportCount = view.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo raster{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    raster.polygonMode = VK_POLYGON_MODE_FILL;
    raster.cullMode = VK_CULL_MODE_NONE;
    raster.lineWidth = 1.f;
    VkPipelineMultisampleStateCreateInfo samples{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    samples.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState color{};
    color.colorWriteMask =
        VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT | VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    blend.attachmentCount = 1;
    blend.pAttachments = &color;
    const VkDynamicState states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dynamic.dynamicStateCount = 2;
    dynamic.pDynamicStates = states;
    VkGraphicsPipelineCreateInfo pipeline{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    pipeline.stageCount = 2;
    pipeline.pStages = stages;
    pipeline.pVertexInputState = &inputs;
    pipeline.pInputAssemblyState = &assembly;
    pipeline.pViewportState = &view;
    pipeline.pRasterizationState = &raster;
    pipeline.pMultisampleState = &samples;
    pipeline.pColorBlendState = &blend;
    pipeline.pDynamicState = &dynamic;
    pipeline.layout = d.layout;
    pipeline.renderPass = d.pass;
    auto graphics = std::make_shared<NativeGraphics>();
    graphics->owner = impl->device;
    graphics->stride = desc.stride;
    d.check(vkCreateGraphicsPipelines(d.handle, VK_NULL_HANDLE, 1, &pipeline, nullptr, &graphics->handle),
            "Create Vulkan graphics pipeline");
    return graphics;
}

void Adapter::begin() {
    impl->require(Impl::Phase::idle);
    auto& d = *impl->device;
    d.check(vkResetCommandPool(d.handle, impl->pool, 0), "Reset Vulkan commands");
    VkCommandBufferBeginInfo info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    d.check(vkBeginCommandBuffer(impl->commands, &info), "Begin Vulkan commands");
    impl->phase = Impl::Phase::recording;
}

void Adapter::upload(NativeBuffer& buffer, std::span<const std::byte> bytes) {
    impl->require(Impl::Phase::recording);
    impl->owns(buffer.owner);
    if (bytes.size() != buffer.desc.size) throw std::invalid_argument("Vulkan upload must cover the logical buffer");
    std::memcpy(buffer.mapped, bytes.data(), bytes.size());
    if (!buffer.coherent) {
        const auto range = buffer.range();
        auto& d = *buffer.owner;
        d.check(vkFlushMappedMemoryRanges(d.handle, 1, &range), "Flush Vulkan upload");
    }
    const bool copy = buffer.desc.use == BufferUse::readback;
    const auto access =
        buffer.desc.use == BufferUse::vertex ? VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT : VK_ACCESS_INDEX_READ_BIT;
    impl->bufferBarrier(buffer, VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_WRITE_BIT,
                        copy ? VK_PIPELINE_STAGE_TRANSFER_BIT : VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
                        copy ? VK_ACCESS_TRANSFER_WRITE_BIT : access);
}

void Adapter::beginColor(NativeImage& image, Color clear) {
    impl->require(Impl::Phase::recording);
    impl->owns(image.owner);
    impl->transition(image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, 0, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
    VkClearValue value{};
    value.color = {{clear.r, clear.g, clear.b, clear.a}};
    VkRenderPassBeginInfo info{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    info.renderPass = impl->device->pass;
    info.framebuffer = image.framebuffer;
    info.renderArea.extent = {image.extent.width, image.extent.height};
    info.clearValueCount = 1;
    info.pClearValues = &value;
    vkCmdBeginRenderPass(impl->commands, &info, VK_SUBPASS_CONTENTS_INLINE);
    const auto height = static_cast<float>(image.extent.height);
    const VkViewport view{0.f, height, static_cast<float>(image.extent.width), -height, 0.f, 1.f};
    vkCmdSetViewport(impl->commands, 0, 1, &view);
    vkCmdSetScissor(impl->commands, 0, 1, &info.renderArea);
    impl->active = &image;
    impl->phase = Impl::Phase::color;
}

void Adapter::bind(NativeGraphics& graphics) {
    impl->require(Impl::Phase::color);
    impl->owns(graphics.owner);
    vkCmdBindPipeline(impl->commands, VK_PIPELINE_BIND_POINT_GRAPHICS, graphics.handle);
    impl->programStride = graphics.stride;
}

void Adapter::vertices(NativeBuffer& vertices, uint32_t stride) {
    impl->require(Impl::Phase::color);
    impl->owns(vertices.owner);
    if (vertices.desc.use != BufferUse::vertex || !stride || vertices.desc.size % stride)
        throw std::invalid_argument("Invalid Vulkan vertex range");
    constexpr VkDeviceSize offset = 0;
    vkCmdBindVertexBuffers(impl->commands, 0, 1, &vertices.handle, &offset);
    impl->vertexStride = stride;
}

void Adapter::indices(NativeBuffer& indices) {
    impl->require(Impl::Phase::color);
    impl->owns(indices.owner);
    if (indices.desc.use != BufferUse::index16) throw std::invalid_argument("Expected Vulkan 16-bit index buffer");
    vkCmdBindIndexBuffer(impl->commands, indices.handle, 0, VK_INDEX_TYPE_UINT16);
    impl->indexBytes = indices.desc.size;
}

void Adapter::drawIndexed(uint32_t count) {
    impl->require(Impl::Phase::color);
    if (!impl->programStride || impl->vertexStride != impl->programStride || !count ||
        count > impl->indexBytes / sizeof(uint16_t))
        throw std::invalid_argument("Invalid Vulkan indexed draw");
    vkCmdDrawIndexed(impl->commands, count, 1, 0, 0, 0);
}

void Adapter::endColor() {
    impl->require(Impl::Phase::color);
    vkCmdEndRenderPass(impl->commands);
    impl->phase = Impl::Phase::rendered;
}

void Adapter::copy(NativeImage& image, NativeBuffer& buffer, Footprint layout) {
    impl->require(Impl::Phase::rendered);
    impl->owns(buffer.owner);
    const auto expected = rgba8Footprint(image.extent, limits(), rowAlignment());
    if (impl->active != &image || buffer.desc.use != BufferUse::readback || buffer.desc.size < layout.size ||
        layout.size != expected.size || layout.rowPitch != expected.rowPitch || layout.rowBytes != expected.rowBytes)
        throw std::invalid_argument("Incompatible Vulkan readback footprint");
    impl->transition(image, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                     VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                     VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    VkBufferImageCopy region{};
    region.bufferRowLength = layout.rowPitch / 4;
    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    region.imageExtent = {image.extent.width, image.extent.height, 1};
    vkCmdCopyImageToBuffer(impl->commands, image.handle, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer.handle, 1,
                           &region);
    impl->bufferBarrier(buffer, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                        VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
    impl->layout = layout;
    impl->result = &buffer;
    impl->phase = Impl::Phase::copied;
}

void Adapter::submit(Ticket ticket) {
    impl->require(Impl::Phase::copied);
    // Flight validates the first domain against its Session. A native queue
    // cannot migrate domains, repeat a serial or wrap back to zero.
    const auto previous = impl->completed;
    if (!ticket.domain.device || !ticket.domain.epoch || !ticket.serial ||
        (previous.serial && (ticket.domain != previous.domain || ticket.serial <= previous.serial)))
        throw std::invalid_argument("Invalid, foreign or stale Vulkan submission ticket");
    auto& d = *impl->device;
    d.check(vkEndCommandBuffer(impl->commands), "End Vulkan commands");
    d.check(vkResetFences(d.handle, 1, &impl->fence), "Reset Vulkan completion fence");
    VkSubmitInfo info{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    info.commandBufferCount = 1;
    info.pCommandBuffers = &impl->commands;
    impl->phase = Impl::Phase::uncertain;
    d.check(vkQueueSubmit(d.queue, 1, &info, impl->fence), "Submit Vulkan commands");
    impl->pending = ticket;
#ifdef RHI_TEST_FAILURES
    if (impl->fault == Fault::lostSignal)
        throw std::runtime_error("Injected Vulkan signal loss after accepted queue submission");
#endif
    impl->phase = Impl::Phase::submitted;
}

Ticket Adapter::poll(NativeBuffer& buffer, Footprint layout, std::span<std::byte> destination) {
    impl->require(Impl::Phase::submitted);
    if (impl->result != &buffer || layout.rowBytes != impl->layout.rowBytes ||
        layout.rowPitch != impl->layout.rowPitch || layout.size != impl->layout.size)
        throw std::invalid_argument("Wrong Vulkan readback");
    const auto rows = layout.size / layout.rowPitch;
    if (destination.size() != rows * layout.rowBytes) throw std::invalid_argument("Wrong Vulkan readback size");
    auto& d = *impl->device;
    const auto status = vkGetFenceStatus(d.handle, impl->fence);
    if (status == VK_NOT_READY) return {};
    d.check(status, "Poll Vulkan completion fence");
    if (!buffer.coherent) {
        const auto range = buffer.range();
        d.check(vkInvalidateMappedMemoryRanges(d.handle, 1, &range), "Invalidate Vulkan readback");
    }
    const auto* src = static_cast<const std::byte*>(buffer.mapped);
    for (uint64_t y = 0; y < rows; ++y)
        std::memcpy(destination.data() + y * layout.rowBytes, src + y * layout.rowPitch, layout.rowBytes);
    impl->completed = impl->pending;
    impl->reset();
    return impl->completed;
}

void Adapter::abandon() noexcept {
    if (impl->phase == Impl::Phase::closed || impl->phase == Impl::Phase::submitted ||
        impl->phase == Impl::Phase::uncertain)
        return;
    if (impl->phase != Impl::Phase::idle && vkResetCommandPool(impl->device->handle, impl->pool, 0) != VK_SUCCESS)
        impl->device->lost = true;
    impl->reset();
}

} // namespace engine::gpu::rhi
