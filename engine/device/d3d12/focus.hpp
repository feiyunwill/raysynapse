// SPDX-License-Identifier: MIT
#pragma once

#include "../passes/focus-graph.hpp"
#include "../rhi/storage.hpp"
#include "pipeline.hpp"
#include <array>
#include <string>
#include <vector>

namespace engine::gpu::d3d12 {
namespace fx = passes::focus;

class FocusPass {
  public:
    void create(Context& context, const std::filesystem::path& directory, UINT slots) {
        const D3D12_DESCRIPTOR_RANGE reads{D3D12_DESCRIPTOR_RANGE_TYPE_SRV, READS, 0, 0, 0};
        const D3D12_DESCRIPTOR_RANGE writes{D3D12_DESCRIPTOR_RANGE_TYPE_UAV, WRITES, 0, 0, 0};
        D3D12_ROOT_PARAMETER constants{};
        constants.ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
        constants.Constants = {0, 0, WORDS};
        const std::array params{constants, table(reads), table(writes)};
        const std::array samplers{sampler(0, D3D12_FILTER_MIN_MAG_MIP_LINEAR, D3D12_TEXTURE_ADDRESS_MODE_CLAMP)};
        root = signature(*context.gpu.Get(), params, samplers);
        native.domain = {reinterpret_cast<std::uintptr_t>(context.gpu.Get()), session.domain().device};
        native.sampler = reinterpret_cast<std::uintptr_t>(root.Get()); // Immutable sampler in the root signature.
        constexpr auto maxGroups = D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
        native.maximum = {maxGroups, maxGroups, maxGroups};
        const auto file = [&](const char* name) { return directory / (std::string(name) + ".dxil"); };
        for (const auto& step : fx::steps) {
            if (step.composite() || step.occurrence)
                continue;
            const Shader code(file(step.program().stem));
            D3D12_COMPUTE_PIPELINE_STATE_DESC desc{};
            desc.pRootSignature = root.Get();
            desc.CS = code.code();
            programs[unsigned(step.kernel)] = build(context, desc, "Create focus blur");
        }
        const Shader vs(file(fx::vertex.stem)), ps(file(fx::programs[unsigned(fx::Kernel::composite)].stem));
        auto desc = graphics(root.Get(), vs, ps.code(), true, true);
        desc.NumRenderTargets = 1;
        desc.RTVFormats[0] = FORMAT;
        auto& blend = desc.BlendState.RenderTarget[0];
        blend.BlendEnable = TRUE;
        blend.SrcBlend = blend.SrcBlendAlpha = D3D12_BLEND_ONE;
        blend.DestBlend = blend.DestBlendAlpha = D3D12_BLEND_INV_SRC_ALPHA;
        blend.BlendOp = blend.BlendOpAlpha = D3D12_BLEND_OP_ADD;
        blend.RenderTargetWriteMask =
            D3D12_COLOR_WRITE_ENABLE_RED | D3D12_COLOR_WRITE_ENABLE_GREEN | D3D12_COLOR_WRITE_ENABLE_BLUE;
        draw = build(context, desc);
        for (const auto& step : fx::steps) {
            const auto index = unsigned(step.kernel);
            native.kernels[index] = {reinterpret_cast<std::uintptr_t>(step.composite() ? draw.Get() : programs[index].Get()),
                                     reinterpret_cast<std::uintptr_t>(root.Get())};
        }
        heap.create(*context.gpu.Get(), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, slots * HISTORIES * PASSES * PER_PASS);
        views.resize(slots);
    }
    [[nodiscard]] bool ready() const { return root != nullptr; }

    // The images of a view and the descriptors for its picture and one of its two histories, before
    // recording. Replacing any of them drains the GPU.
    void prepare(Context& context, UINT slot, UINT turn, ID3D12Resource& picture, ID3D12Resource& depths, UINT width,
                 UINT height) {
        if (turn >= HISTORIES || reinterpret_cast<std::uintptr_t>(context.gpu.Get()) != native.domain.device)
            throw std::invalid_argument("Invalid focus history or D3D12 device");
        auto& v = views.at(slot);
        const bool resized = v.width != width || v.height != height;
        if (!resized && v.generation[turn] && v.picture[turn].Get() == &picture && v.depths[turn].Get() == &depths)
            return;
        if (v.picture[turn] || (resized && v.width))
            context.drain();
        if (resized) {
            const auto sizes = detail::focusSizes(width, height);
            fx::validate(sizes);
            View next;
            for (unsigned i = 0; i < fx::textureCount; ++i) {
                const auto texture = fx::Texture(i);
                if (texture == fx::Texture::picture || texture == fx::Texture::feedback)
                    continue;
                const auto size = fx::extent(texture, sizes, {width, height});
                const auto format = fx::integer(texture) ? DXGI_FORMAT_R16G16B16A16_UINT : FORMAT;
                const std::string name = fx::label(texture);
                next.images[i] = context.create(imageDesc(size.x, size.y, format, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
                                                READABLE, D3D12_HEAP_TYPE_DEFAULT, std::wstring(name.begin(), name.end()));
            }
            next.width = width;
            next.height = height;
            v = std::move(next);
        }
        // Hold both inputs so an address cannot be recycled under a live table.
        // Leave this table invalid until the graph and every descriptor are ready.
        v.generation[turn] = 0;
        v.picture[turn] = &picture;
        v.depths[turn] = &depths;
        const auto generation = session.issue(session.domain());
        v.schedule[turn].prepare(bindings(v, slot, turn, generation));
        for (const auto& step : fx::steps) {
            const auto cpu = [&](UINT k) { return heap.cpu(index(slot, turn, step.index, k)); };
            auto& table = v.tables[turn][step.index];
            table = {heap.gpu(index(slot, turn, step.index, 0)).ptr, reinterpret_cast<std::uintptr_t>(root.Get()), generation};
            table.slots[fx::samplerSlot] = {native.sampler, 1};
            // D3D12 needs valid padding in both descriptor tables. The composite
            // has no storage output. Its unused UAV points at the first level.
            for (UINT k = 0; k < READS; ++k) {
                const auto input = step.reads[k < step.reads.size() ? k : 0];
                auto* image = v.image(input, turn);
                context.gpu->CreateShaderResourceView(image, nullptr, cpu(k));
                if (k < step.reads.size())
                    table.slots[fx::firstRead + k] = {reinterpret_cast<std::uintptr_t>(image), generation};
            }
            for (UINT k = 0; k < WRITES; ++k) {
                const auto output = step.writes.empty() ? fx::Texture::level0 : step.writes[k < step.writes.size() ? k : 0];
                auto* image = v.image(output, turn);
                context.gpu->CreateUnorderedAccessView(image, nullptr, nullptr, cpu(READS + k));
                if (k < step.writes.size())
                    table.slots[fx::firstWrite + k] = {reinterpret_cast<std::uintptr_t>(image), generation};
            }
        }
        v.generation[turn] = generation;
    }
    // Only while no submitted list can read the slot's images.
    void release(UINT slot) { views.at(slot) = {}; }

    // Drop a borrowed input when its owner retires it through the submission fence.
    // The descriptors remain untouched. Keeping picture[turn] makes prepare wait
    // before replacing a table that an earlier focus draw could still read.
    void releaseDepth(UINT slot, ID3D12Resource* source) {
        for (auto& depths : views.at(slot).depths)
            if (depths.Get() == source) depths.Reset();
    }

    // The picture is a render target and the depths are readable by pixel shaders, and both are again
    // afterwards. Sets this pass's descriptor heap: the caller sets its own again.
    [[nodiscard]] fx::Images record(List& list, UINT slot, UINT turn, const detail::FocusFrame& frame,
                                    D3D12_CPU_DESCRIPTOR_HANDLE target, fx::Images previous, fx::Lease& lease) {
        const auto& v = views.at(slot);
        const auto current = bindings(v, slot, turn, v.generation.at(turn));
        fx::Tables tables;
        for (const auto& step : fx::steps)
            tables[step.index] = &v.tables[turn][step.index];
        fx::Recording recording(v.schedule[turn], current, native, tables, previous, lease);
        auto& picture = *v.picture[turn].Get();
        auto& depths = *v.depths[turn].Get();
        constexpr auto PIXEL = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        transition(list, picture, D3D12_RESOURCE_STATE_RENDER_TARGET, READABLE);
        transition(list, depths, PIXEL, READABLE);
        ID3D12DescriptorHeap* heaps[] = {heap.get()};
        list.SetDescriptorHeaps(1, heaps);
        list.SetComputeRootSignature(root.Get());
        list.SetComputeRoot32BitConstants(0, WORDS, &frame, 0);
        const auto dispatch = [&](const rhi::Dispatch& command) {
            const auto barriers = [&](auto from, auto to) {
                for (const auto& bound : command.bindings) {
                    if (bound.access != rhi::BindingAccess::store)
                        continue;
                    const auto& image = std::get<rhi::ImageBinding>(bound.resource);
                    transition(list, *v.images[image.view.handle.id.slot].Get(), from, to);
                }
            };
            barriers(READABLE, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
            list.SetPipelineState(programs[command.pipeline.handle.id.slot].Get());
            list.SetComputeRootDescriptorTable(1, {command.table.object});
            list.SetComputeRootDescriptorTable(2, heap.gpu(index(slot, turn, command.table.handle.id.slot, READS)));
            list.Dispatch(command.groups.x, command.groups.y, command.groups.z);
            barriers(D3D12_RESOURCE_STATE_UNORDERED_ACCESS, READABLE);
        };
        const auto composite = [&](const fx::Composite& command) {
            transition(list, picture, READABLE, D3D12_RESOURCE_STATE_RENDER_TARGET);
            list.SetGraphicsRootSignature(root.Get());
            list.SetGraphicsRoot32BitConstants(0, WORDS, &frame, 0);
            list.SetGraphicsRootDescriptorTable(1, {command.table.table.object});
            list.SetGraphicsRootDescriptorTable(2, heap.gpu(index(slot, turn, command.table.table.handle.id.slot, READS)));
            list.SetPipelineState(draw.Get());
            list.IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            list.OMSetRenderTargets(1, &target, FALSE, nullptr);
            list.DrawInstanced(3, 1, 0, 0);
        };
        recording.encode(dispatch, composite);
        transition(list, depths, READABLE, PIXEL);
        return {reinterpret_cast<std::uintptr_t>(&picture), reinterpret_cast<std::uintptr_t>(&depths)};
    }

  private:
    static constexpr DXGI_FORMAT FORMAT = DXGI_FORMAT_R16G16B16A16_FLOAT;
    static constexpr auto READABLE =
        D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    static constexpr UINT READS = fx::maxReads, WRITES = fx::maxWrites, PER_PASS = READS + WRITES, HISTORIES = 2;
    static constexpr UINT WORDS = sizeof(detail::FocusFrame) / 4, PASSES = UINT(fx::steps.size());
    struct View {
        UINT width = 0, height = 0;
        std::array<Resource, fx::textureCount> images;
        std::array<Resource, HISTORIES> picture, depths;
        std::array<fx::Schedule, HISTORIES> schedule;
        std::array<std::array<fx::Table, PASSES>, HISTORIES> tables{};
        std::array<UINT, HISTORIES> generation{};

        [[nodiscard]] ID3D12Resource* image(fx::Texture texture, UINT turn) const {
            if (texture == fx::Texture::picture) return picture[turn].Get();
            if (texture == fx::Texture::feedback) return depths[turn].Get();
            return images[unsigned(texture)].Get();
        }
    };
    [[nodiscard]] fx::Bindings bindings(const View& v, UINT slot, UINT turn, UINT generation) const {
        fx::Bindings ids{native.domain, slot, {v.width, v.height}};
        // These are dedicated committed resources. One generation covers all
        // descriptors and borrowed inputs for this view's history turn.
        for (unsigned i = 0; i < fx::textureCount; ++i)
            ids.images[i] = {reinterpret_cast<std::uintptr_t>(v.image(fx::Texture(i), turn)), generation};
        return ids;
    }
    [[nodiscard]] static UINT index(UINT slot, UINT turn, UINT pass, UINT k) {
        return ((slot * HISTORIES + turn) * PASSES + pass) * PER_PASS + k;
    }
    ComPtr<ID3D12RootSignature> root;
    rhi::Session session;
    fx::Programs native;
    std::array<Pipeline, fx::programs.size()> programs;
    Pipeline draw;
    Descriptors heap;
    std::vector<View> views;
};

} // namespace engine::gpu::d3d12
