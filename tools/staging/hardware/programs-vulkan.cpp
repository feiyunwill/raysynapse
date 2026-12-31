// SPDX-License-Identifier: MIT
#include "programs.hpp"
#include <vulkan/vulkan.h>
#include <algorithm>
#include <cstring>
#include <map>
#include <optional>
#include <stdexcept>

namespace hardware::programs {
namespace {
void check(VkResult result, const char* action) {
    if (result != VK_SUCCESS) throw std::runtime_error(std::string(action) + " failed with VkResult " + std::to_string(result));
}

// The few instructions of SPIR-V that describe an interface. Numbers are those of the specification.
struct Module {
    explicit Module(std::span<const std::byte> bytes) : code(bytes.size() / 4) {
        if (bytes.size() % 4 || code.size() < 5) throw std::runtime_error("no complete SPIR-V module");
        std::memcpy(code.data(), bytes.data(), bytes.size());
        if (code[0] != 0x07230203) throw std::runtime_error("no complete SPIR-V module");
        bool open = false;
        for (std::size_t at = 5; at < code.size();) {
            const auto size = code[at] >> 16, op = code[at] & 0xffff;
            if (!size || size > code.size() - at) throw std::runtime_error("an instruction is cut short");
            const std::span<const unsigned> words(&code[at], size);
            if (op == 54) open = true;
            if (op == 56) open = false;
            switch (op) {
            case 15: entry = words; break;
            case 71: decorations[words[1]][words[2]] = size > 3 ? words[3] : 1; break;
            case 72: if (words[3] == 11) builtin[words[1]] = true; break;
            case 59: variables.push_back(words); break;
            default:
                // Types and constants stand before the first function and name their result first or second.
                if (op >= 19 && op <= 39) ids[words[1]] = words;
                else if (op == 5341) ids[words[1]] = words;
                else if (op == 43 || op == 50) ids[words[2]] = words;
            }
            at += size;
        }
        if (open || entry.empty()) throw std::runtime_error("no complete SPIR-V module");
    }
    unsigned op(unsigned id) const { return ids.at(id)[0] & 0xffff; }
    std::optional<unsigned> decoration(unsigned id, unsigned kind) const {
        const auto it = decorations.find(id);
        if (it == decorations.end() || !it->second.contains(kind)) return {};
        return it->second.at(kind);
    }
    std::vector<unsigned> code;
    std::map<unsigned, std::span<const unsigned>> ids;
    std::map<unsigned, std::map<unsigned, unsigned>> decorations;
    std::map<unsigned, bool> builtin;
    std::vector<std::span<const unsigned>> variables;
    std::span<const unsigned> entry;
};
enum : unsigned { typeInt = 21, typeFloat, typeVector, typeImage = 25, typeSampler, typeSampledImage, typeArray, typeRuntimeArray, typeStruct, typeStructure = 5341 };
enum : unsigned { bufferBlock = 3, builtIn = 11, location = 30, binding = 33, descriptorSet = 34 };
enum : unsigned { uniformConstant = 0, input, uniform, output, storageBuffer = 12 };

void add(const Module& m, unsigned type, unsigned place, std::vector<Link>& out) {
    if (m.op(type) == typeArray) {
        for (unsigned i = 0; i < m.ids.at(m.ids.at(type)[3])[3]; ++i) add(m, m.ids.at(type)[2], place + i, out);
        return;
    }
    unsigned count = 1;
    if (m.op(type) == typeVector) {
        count = m.ids.at(type)[3];
        type = m.ids.at(type)[2];
    }
    if (m.op(type) != typeInt && m.op(type) != typeFloat) throw std::runtime_error("an unknown type between two stages");
    out.push_back({{}, place, (1u << count) - 1, m.op(type) == typeFloat ? Number::real : m.ids.at(type)[3] ? Number::integer : Number::natural});
}
VkDescriptorType kind(const Module& m, unsigned type, unsigned storage) {
    if (storage == storageBuffer) return VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    if (storage == uniform) return m.decoration(type, bufferBlock) ? VK_DESCRIPTOR_TYPE_STORAGE_BUFFER : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
    switch (m.op(type)) {
    case typeSampler: return VK_DESCRIPTOR_TYPE_SAMPLER;
    case typeSampledImage: return VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    case typeStructure: return VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR;
    case typeImage: {
        const auto image = m.ids.at(type);
        const bool texels = image[3] == 5, stored = image[7] == 2;
        return texels ? (stored ? VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER : VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER)
                      : (stored ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE : VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE);
    }
    default: throw std::runtime_error("an unknown kind of binding");
    }
}

class NativeFactory final : public Factory {
  public:
    NativeFactory() {
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.apiVersion = VK_API_VERSION_1_3;
        VkInstanceCreateInfo info{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
        info.pApplicationInfo = &app;
        check(vkCreateInstance(&info, nullptr, &instance), "Create instance");
        std::uint32_t count = 0;
        check(vkEnumeratePhysicalDevices(instance, &count, nullptr), "Count devices");
        std::vector<VkPhysicalDevice> devices(count);
        check(vkEnumeratePhysicalDevices(instance, &count, devices.data()), "List devices");
        VkPhysicalDevice gpu{};
        for (auto candidate : devices) {
            vkGetPhysicalDeviceProperties(candidate, &properties);
            if (properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
                gpu = candidate;
                break;
            }
        }
        if (!gpu) throw std::runtime_error("No discrete Vulkan device");
        // Everything that the device has, so that a refusal speaks about the program.
        VkPhysicalDeviceRayQueryFeaturesKHR query{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR};
        VkPhysicalDeviceAccelerationStructureFeaturesKHR structures{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR, &query};
        VkPhysicalDeviceVulkan13Features v13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES, &structures};
        VkPhysicalDeviceVulkan12Features v12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &v13};
        VkPhysicalDeviceVulkan11Features v11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &v12};
        VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &v11};
        vkGetPhysicalDeviceFeatures2(gpu, &features);
        const char* names[]{VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME, VK_KHR_RAY_QUERY_EXTENSION_NAME, VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME};
        constexpr float priority = 1;
        VkDeviceQueueCreateInfo queue{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        queue.queueCount = 1;
        queue.pQueuePriorities = &priority;
        VkDeviceCreateInfo create{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &features};
        create.queueCreateInfoCount = 1;
        create.pQueueCreateInfos = &queue;
        create.enabledExtensionCount = 3;
        create.ppEnabledExtensionNames = names;
        check(vkCreateDevice(gpu, &create, nullptr, &device), "Create device");
    }
    ~NativeFactory() {
        if (device) vkDestroyDevice(device, nullptr);
        vkDestroyInstance(instance, nullptr);
    }
    std::string adapter() const override { return properties.deviceName; }

    void inspect(Program& program) const override {
        const Module m(program.bytes);
        const auto model = m.entry[1];
        if (model != 0 && model != 4 && model != 5) throw std::runtime_error("an unknown shader stage");
        program.stage = model == 0 ? Stage::vertex : model == 4 ? Stage::fragment : Stage::compute;
        for (const auto variable : m.variables) {
            const auto id = variable[2], storage = variable[3];
            auto type = m.ids.at(variable[1])[3];
            if (storage == input || storage == output) {
                if (m.decoration(id, builtIn) == 22u) program.depth = true; // FragDepth
                if (const auto place = m.decoration(id, location)) add(m, type, *place, storage == input ? program.inputs : program.outputs);
                continue;
            }
            const auto slot = m.decoration(id, binding);
            if (!slot) continue;
            unsigned count = 1;
            if (m.op(type) == typeArray) count = m.ids.at(m.ids.at(type)[3])[3];
            if (m.op(type) == typeRuntimeArray) count = 1024;
            if (m.op(type) == typeArray || m.op(type) == typeRuntimeArray) type = m.ids.at(type)[2];
            program.slots.push_back({m.decoration(id, descriptorSet).value_or(0), *slot, unsigned(kind(m, type, storage)), count});
        }
    }

    void create(const Program& first, const Program* fragment) override {
        Objects made{device};
        std::map<unsigned, std::vector<VkDescriptorSetLayoutBinding>> sets;
        for (const auto* program : {&first, fragment})
            for (const auto& slot : program ? program->slots : std::vector<Slot>{}) {
                auto& list = sets[slot.set];
                const auto same = std::ranges::find(list, slot.binding, &VkDescriptorSetLayoutBinding::binding);
                if (same == list.end()) list.push_back({slot.binding, VkDescriptorType(slot.type), slot.count, VK_SHADER_STAGE_ALL, nullptr});
                else if (same->descriptorType != VkDescriptorType(slot.type)) throw std::runtime_error("The stages disagree on binding " + std::to_string(slot.binding));
                else same->descriptorCount = std::max(same->descriptorCount, slot.count);
            }
        for (unsigned set = 0; !sets.empty() && set <= sets.rbegin()->first; ++set) {
            VkDescriptorSetLayoutCreateInfo info{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
            info.bindingCount = std::uint32_t(sets[set].size());
            info.pBindings = sets[set].data();
            check(vkCreateDescriptorSetLayout(device, &info, nullptr, &made.sets.emplace_back()), "vkCreateDescriptorSetLayout");
        }
        const VkPushConstantRange constants{VK_SHADER_STAGE_ALL, 0, properties.limits.maxPushConstantsSize};
        VkPipelineLayoutCreateInfo layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        layout.setLayoutCount = std::uint32_t(made.sets.size());
        layout.pSetLayouts = made.sets.data();
        layout.pushConstantRangeCount = 1;
        layout.pPushConstantRanges = &constants;
        check(vkCreatePipelineLayout(device, &layout, nullptr, &made.layout), "vkCreatePipelineLayout");

        std::vector<VkPipelineShaderStageCreateInfo> stages;
        for (const auto* program : {&first, fragment}) {
            if (!program) continue;
            VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
            const Module code(program->bytes);
            info.codeSize = program->bytes.size();
            info.pCode = code.code.data();
            check(vkCreateShaderModule(device, &info, nullptr, &made.modules.emplace_back()), "vkCreateShaderModule");
            const auto stage = program->stage == Stage::compute ? VK_SHADER_STAGE_COMPUTE_BIT : program->stage == Stage::vertex ? VK_SHADER_STAGE_VERTEX_BIT : VK_SHADER_STAGE_FRAGMENT_BIT;
            stages.push_back({VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, stage, made.modules.back(), "main", nullptr});
        }
        if (first.stage == Stage::compute) {
            VkComputePipelineCreateInfo info{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
            info.stage = stages[0];
            info.layout = made.layout;
            check(vkCreateComputePipelines(device, {}, 1, &info, nullptr, &made.pipeline), "vkCreateComputePipelines");
            return;
        }
        std::vector<VkVertexInputBindingDescription> bindings;
        std::vector<VkVertexInputAttributeDescription> attributes;
        for (const auto& link : first.inputs) {
            const auto place = std::uint32_t(bindings.size());
            bindings.push_back({place, 16, VK_VERTEX_INPUT_RATE_VERTEX});
            attributes.push_back({link.location, place, link.number == Number::real ? VK_FORMAT_R32G32B32A32_SFLOAT
                : link.number == Number::integer ? VK_FORMAT_R32G32B32A32_SINT : VK_FORMAT_R32G32B32A32_UINT, 0});
        }
        VkPipelineVertexInputStateCreateInfo inputs{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        inputs.vertexBindingDescriptionCount = inputs.vertexAttributeDescriptionCount = std::uint32_t(bindings.size());
        inputs.pVertexBindingDescriptions = bindings.data();
        inputs.pVertexAttributeDescriptions = attributes.data();
        std::vector<VkAttachmentDescription> attachments;
        std::vector<VkAttachmentReference> colors;
        const auto attach = [&](VkFormat format, VkImageLayout use) {
            VkAttachmentDescription a{};
            a.format = format;
            a.samples = VK_SAMPLE_COUNT_1_BIT;
            a.loadOp = a.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
            a.storeOp = a.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
            a.finalLayout = use;
            attachments.push_back(a);
            return VkAttachmentReference{std::uint32_t(attachments.size() - 1), use};
        };
        if (fragment)
            for (const auto& link : fragment->outputs) {
                while (colors.size() <= link.location) colors.push_back({VK_ATTACHMENT_UNUSED, VK_IMAGE_LAYOUT_UNDEFINED});
                colors[link.location] = attach(link.number == Number::real ? VK_FORMAT_R16G16B16A16_SFLOAT
                    : link.number == Number::integer ? VK_FORMAT_R32G32B32A32_SINT : VK_FORMAT_R32G32B32A32_UINT, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL);
            }
        const auto depth = attach(VK_FORMAT_D32_SFLOAT, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        VkSubpassDescription subpass{};
        subpass.colorAttachmentCount = std::uint32_t(colors.size());
        subpass.pColorAttachments = colors.data();
        subpass.pDepthStencilAttachment = &depth;
        VkRenderPassCreateInfo pass{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
        pass.attachmentCount = std::uint32_t(attachments.size());
        pass.pAttachments = attachments.data();
        pass.subpassCount = 1;
        pass.pSubpasses = &subpass;
        check(vkCreateRenderPass(device, &pass, nullptr, &made.pass), "vkCreateRenderPass");

        VkPipelineInputAssemblyStateCreateInfo assembly{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
        assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkPipelineViewportStateCreateInfo view{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
        view.viewportCount = view.scissorCount = 1;
        VkPipelineRasterizationStateCreateInfo fill{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        fill.lineWidth = 1;
        VkPipelineMultisampleStateCreateInfo samples{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
        samples.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineDepthStencilStateCreateInfo test{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
        test.depthTestEnable = test.depthWriteEnable = VK_TRUE;
        test.depthCompareOp = VK_COMPARE_OP_ALWAYS;
        VkPipelineColorBlendAttachmentState write{};
        write.colorWriteMask = 15;
        const std::vector writes(colors.size(), write);
        VkPipelineColorBlendStateCreateInfo blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
        blend.attachmentCount = std::uint32_t(writes.size());
        blend.pAttachments = writes.data();
        const VkDynamicState moving[]{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
        dynamic.dynamicStateCount = 2;
        dynamic.pDynamicStates = moving;
        VkGraphicsPipelineCreateInfo info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
        info.stageCount = std::uint32_t(stages.size());
        info.pStages = stages.data();
        info.pVertexInputState = &inputs;
        info.pInputAssemblyState = &assembly;
        info.pViewportState = &view;
        info.pRasterizationState = &fill;
        info.pMultisampleState = &samples;
        info.pDepthStencilState = &test;
        info.pColorBlendState = &blend;
        info.pDynamicState = &dynamic;
        info.layout = made.layout;
        info.renderPass = made.pass;
        check(vkCreateGraphicsPipelines(device, {}, 1, &info, nullptr, &made.pipeline), "vkCreateGraphicsPipelines");
    }

  private:
    struct Objects {
        VkDevice device{};
        std::vector<VkDescriptorSetLayout> sets{};
        std::vector<VkShaderModule> modules{};
        VkPipelineLayout layout{};
        VkRenderPass pass{};
        VkPipeline pipeline{};
        ~Objects() {
            vkDestroyPipeline(device, pipeline, nullptr);
            vkDestroyRenderPass(device, pass, nullptr);
            vkDestroyPipelineLayout(device, layout, nullptr);
            for (auto module : modules) vkDestroyShaderModule(device, module, nullptr);
            for (auto set : sets) vkDestroyDescriptorSetLayout(device, set, nullptr);
        }
    };
    VkInstance instance{};
    VkDevice device{};
    VkPhysicalDeviceProperties properties{};
};
} // namespace
std::unique_ptr<Factory> Factory::open() { return std::make_unique<NativeFactory>(); }
} // namespace hardware::programs
