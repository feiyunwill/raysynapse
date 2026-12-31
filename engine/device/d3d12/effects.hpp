// SPDX-License-Identifier: MIT
#pragma once

#include "../rhi/effects.hpp"
#include "pipeline.hpp"
#include "timing.hpp"
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace engine::gpu::d3d12 {

// Effects that are written once, on Direct3D 12. All of them share one descriptor heap. Constants are root constants,
// and kernels with the same shape share a root signature.
class EffectContext {
    static constexpr UINT CAPACITY = 4096;
    static constexpr auto READABLE =
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    struct Heap {
        Descriptors views;
        std::vector<std::pair<UINT, UINT>> free{{0, CAPACITY}}; // First and count, in order.

        UINT take(UINT count) {
            for (auto range = free.begin(); range != free.end(); ++range) {
                if (range->second < count)
                    continue;
                const UINT first = range->first;
                range->first += count;
                if (!(range->second -= count))
                    free.erase(range);
                return first;
            }
            throw std::length_error("The descriptor heap of the effects is full");
        }
        void give(UINT first, UINT count) {
            auto next = std::ranges::lower_bound(free, first, {}, &std::pair<UINT, UINT>::first);
            if (next != free.end() && first + count == next->first)
                next->first = first, next->second += count;
            else
                next = free.insert(next, {first, count});
            if (next != free.begin() && std::prev(next)->first + std::prev(next)->second == next->first) {
                std::prev(next)->second += next->second;
                free.erase(next);
            }
        }
    };

  public:
    struct Kernel {
        ComPtr<ID3D12RootSignature> root;
        Pipeline program;
        UINT reads = 0, writes = 0, words = 0;
    };
    struct Image {
        Resource resource;
    };
    // Held, so that the address of a freed image is never mistaken for its replacement.
    struct Source {
        Resource resource;
        bool operator==(const Source& other) const { return resource.Get() == other.resource.Get(); }
    };
    class Tables {
      public:
        Tables() = default;
        Tables(Tables&& other) noexcept { swap(other); }
        Tables& operator=(Tables&& other) noexcept {
            Tables(std::move(other)).swap(*this);
            return *this;
        }
        ~Tables() {
            if (heap)
                heap->give(first, count * width);
        }

      private:
        friend class EffectContext;
        void swap(Tables& other) noexcept {
            std::swap(heap, other.heap);
            std::swap(first, other.first);
            std::swap(count, other.count);
            std::swap(width, other.width);
            std::swap(reads, other.reads);
            std::swap(words, other.words);
            constants.swap(other.constants);
        }
        [[nodiscard]] UINT at(UINT index, bool written) const { return first + index * width + (written ? reads : 0); }
        std::shared_ptr<Heap> heap;
        UINT first = 0, count = 0, width = 0, reads = 0, words = 0;
        std::vector<UINT> constants;
    };

    class Recorder {
      public:
        // Sets its own descriptor heap and compute root signature. The caller sets its own again afterwards.
        Recorder(List& commands, const EffectContext& effects) : list(commands), heap(*effects.heap) {}
        void begin(const char* label) {
            pass.emplace(list, label);
            ID3D12DescriptorHeap* heaps[] = {heap.views.get()};
            list.SetDescriptorHeaps(1, heaps);
            root = nullptr;
            program = nullptr;
        }
        void dispatch(const Kernel& kernel, const Tables& tables, UINT index, std::span<const Image* const> writes,
                      rhi::Groups groups) {
            for (const auto* image : writes)
                transition(list, *image->resource.Get(), READABLE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            if (std::exchange(root, kernel.root.Get()) != kernel.root.Get())
                list.SetComputeRootSignature(root);
            if (std::exchange(program, kernel.program.Get()) != kernel.program.Get())
                list.SetPipelineState(program);
            UINT parameter = 0;
            if (kernel.words)
                list.SetComputeRoot32BitConstants(parameter++, kernel.words, &tables.constants[index * tables.words], 0);
            if (kernel.reads)
                list.SetComputeRootDescriptorTable(parameter++, heap.views.gpu(tables.at(index, false)));
            if (kernel.writes)
                list.SetComputeRootDescriptorTable(parameter++, heap.views.gpu(tables.at(index, true)));
            list.Dispatch(groups.x, groups.y, groups.z);
            for (const auto* image : writes)
                transition(list, *image->resource.Get(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS, READABLE);
        }
        void end() { pass.reset(); }

      private:
        List& list;
        const Heap& heap;
        std::optional<TimedPass> pass;
        ID3D12RootSignature* root = nullptr;
        ID3D12PipelineState* program = nullptr;
    };

    EffectContext(Context& owner, std::filesystem::path shaders)
        : context(owner), directory(std::move(shaders)), heap(std::make_shared<Heap>()) {
        heap->views.create(*context.gpu.Get(), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, CAPACITY);
    }

    [[nodiscard]] Kernel kernel(const rhi::KernelDesc& desc) {
        using enum rhi::BindingAccess;
        Kernel made{.reads = desc.count(sample), .writes = desc.count(store), .words = desc.constantBytes / 4};
        made.root = shape(desc);
        const Shader code(directory / (std::string(desc.file) + ".dxil"));
        D3D12_COMPUTE_PIPELINE_STATE_DESC compute{};
        compute.pRootSignature = made.root.Get();
        compute.CS = code.code();
        made.program = build(context, compute, "Create " + std::string(desc.label));
        return made;
    }
    [[nodiscard]] Image image(rhi::Extent size, rhi::Format format, const char* label) {
        const std::string_view name(label);
        return {context.create(imageDesc(size.width, size.height, native(format), D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
                               READABLE, D3D12_HEAP_TYPE_DEFAULT, std::wstring(name.begin(), name.end()))};
    }
    [[nodiscard]] Source source(const Image& image) const { return {image.resource}; }
    [[nodiscard]] Tables tables(const rhi::TableBudget& budget) {
        Tables made;
        made.width = budget.reads + budget.writes;
        made.reads = budget.reads;
        made.words = budget.constantBytes / 4;
        made.constants.resize(std::size_t(budget.tables) * made.words);
        made.first = heap->take(budget.tables * made.width);
        made.count = budget.tables;
        made.heap = heap;
        return made;
    }
    void fill(Tables& tables, UINT index, const Kernel& kernel, std::span<const std::byte> constants,
              std::span<const Source> reads, std::span<const Image* const> writes) {
        if (index >= tables.count || reads.size() != kernel.reads || writes.size() != kernel.writes ||
            constants.size() != 4 * kernel.words || kernel.reads > tables.reads ||
            kernel.writes > tables.width - tables.reads || kernel.words > tables.words)
            throw std::invalid_argument("A binding table does not match its kernel");
        if (!constants.empty())
            std::memcpy(&tables.constants[index * tables.words], constants.data(), constants.size());
        for (UINT i = 0; i < reads.size(); ++i)
            context.gpu->CreateShaderResourceView(reads[i].resource.Get(), nullptr, heap->views.cpu(tables.at(index, false) + i));
        for (UINT i = 0; i < writes.size(); ++i)
            context.gpu->CreateUnorderedAccessView(writes[i]->resource.Get(), nullptr, nullptr,
                                                   heap->views.cpu(tables.at(index, true) + i));
    }
    void idle() { context.drain(); }

  private:
    [[nodiscard]] static DXGI_FORMAT native(rhi::Format format) {
        switch (format) {
        case rhi::Format::rgba16f: return DXGI_FORMAT_R16G16B16A16_FLOAT;
        case rhi::Format::none: break;
        }
        throw std::invalid_argument("Unknown image format of an effect");
    }
    struct Shape {
        std::vector<std::pair<rhi::BindingAccess, UINT>> slots;
        UINT words;
        rhi::Edge edge;
        ComPtr<ID3D12RootSignature> root;
    };
    ComPtr<ID3D12RootSignature> shape(const rhi::KernelDesc& desc) {
        using enum rhi::BindingAccess;
        Shape next{.words = desc.constantBytes / 4, .edge = desc.edge};
        for (const auto& slot : desc.slots)
            next.slots.emplace_back(slot.access, slot.place);
        for (const auto& known : shapes)
            if (known.slots == next.slots && known.words == next.words && known.edge == next.edge)
                return known.root;
        // One range for each slot, because a program may skip numbers.
        std::vector<D3D12_DESCRIPTOR_RANGE> reads, writes;
        std::vector<D3D12_STATIC_SAMPLER_DESC> samplers;
        D3D12_ROOT_PARAMETER constants{};
        constants.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        const auto address = desc.edge == rhi::Edge::mirror ? D3D12_TEXTURE_ADDRESS_MODE_MIRROR : D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        for (const auto& [access, place] : next.slots) {
            if (access == sample)
                reads.push_back({D3D12_DESCRIPTOR_RANGE_TYPE_SRV, 1, place, 0, UINT(reads.size())});
            else if (access == store)
                writes.push_back({D3D12_DESCRIPTOR_RANGE_TYPE_UAV, 1, place, 0, UINT(writes.size())});
            else if (access == rhi::BindingAccess::sampler)
                samplers.push_back(d3d12::sampler(place, D3D12_FILTER_MIN_MAG_MIP_LINEAR, address));
            else if (access == uniform)
                constants.Constants = {place, 0, next.words};
            else
                throw std::invalid_argument("Unknown binding of an effect");
        }
        std::vector<D3D12_ROOT_PARAMETER> parameters;
        if (next.words)
            parameters.push_back(constants);
        for (const auto* ranges : {&reads, &writes}) {
            if (ranges->empty())
                continue;
            D3D12_ROOT_PARAMETER views{};
            views.ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
            views.DescriptorTable = {UINT(ranges->size()), ranges->data()};
            parameters.push_back(views);
        }
        next.root = signature(*context.gpu.Get(), parameters, samplers);
        shapes.push_back(std::move(next));
        return shapes.back().root;
    }
    Context& context;
    std::filesystem::path directory;
    std::shared_ptr<Heap> heap;
    std::vector<Shape> shapes;
};

} // namespace engine::gpu::d3d12
