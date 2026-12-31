// SPDX-License-Identifier: MIT
#include "programs.hpp"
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
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace hardware::programs {
namespace {
using Microsoft::WRL::ComPtr;
void check(HRESULT result, const char* action) {
    if (SUCCEEDED(result)) return;
    char code[16]{};
    std::snprintf(code, sizeof(code), "%08lx", static_cast<unsigned long>(result));
    throw std::runtime_error(std::string(action) + " failed with 0x" + code);
}

// Bounds are checked on every read, because a damaged file can point anywhere.
struct Bytes {
    std::span<const std::byte> data;
    template<class T> T at(std::size_t offset) const {
        T value;
        const auto part = slice(offset, sizeof(T));
        std::memcpy(&value, part.data.data(), sizeof(T));
        return value;
    }
    UINT word(std::size_t offset) const { return at<UINT>(offset); }
    Bytes slice(std::size_t offset, std::size_t size) const {
        if (offset > data.size() || size > data.size() - offset) throw std::runtime_error("the container is cut short");
        return {data.subspan(offset, size)};
    }
    std::string text(std::size_t offset) const {
        std::string result;
        while (const char c = at<char>(offset++)) result += c;
        return result;
    }
};
constexpr UINT code(const char (&name)[5]) { return UINT(name[0]) | UINT(name[1]) << 8 | UINT(name[2]) << 16 | UINT(name[3]) << 24; }

std::vector<Link> links(Bytes part, bool& depth) {
    std::vector<Link> result;
    const auto count = part.word(0), first = part.word(4);
    for (UINT i = 0; i < count; ++i) {
        const auto e = part.slice(first + i * 32, 32);
        const auto system = e.word(12), type = e.word(16);
        const auto name = part.text(e.word(4));
        if (name == "SV_Depth" || name == "SV_DepthGreaterEqual" || name == "SV_DepthLessEqual") depth = true;
        // The rest of the system values do not come from a neighbour stage.
        if (system && system != 64) continue;
        result.push_back({name + std::to_string(e.word(8)), e.word(20), e.at<unsigned char>(24), type == 3 ? Number::real : type == 2 ? Number::integer : Number::natural});
    }
    return result;
}

class NativeFactory final : public Factory {
  public:
    NativeFactory() {
        ComPtr<IDXGIFactory6> factory;
        check(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory)), "Create factory");
        ComPtr<IDXGIAdapter1> adapter;
        check(factory->EnumAdapterByGpuPreference(0, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&adapter)), "Find a hardware adapter");
        DXGI_ADAPTER_DESC1 desc{};
        check(adapter->GetDesc1(&desc), "Describe adapter");
        if (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) throw std::runtime_error("No hardware adapter");
        check(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device)), "Create device");
        char text[256]{};
        WideCharToMultiByte(CP_UTF8, 0, desc.Description, -1, text, sizeof(text), nullptr, nullptr);
        name = text;
    }
    std::string adapter() const override { return name; }

    void inspect(Program& program) const override {
        const Bytes file{program.bytes};
        if (file.word(0) != code("DXBC") || file.word(24) != file.data.size()) throw std::runtime_error("no complete DXIL container");
        bool found = false, ignored = false;
        for (UINT i = 0; i < file.word(28); ++i) {
            const auto at = file.word(32 + i * 4);
            const auto kind = file.word(at);
            const auto part = file.slice(at + 8, file.word(at + 4));
            if (kind == code("DXIL")) {
                const auto type = part.word(0) >> 16;
                if (type != 0 && type != 1 && type != 5) throw std::runtime_error("an unknown shader stage");
                program.stage = type == 0 ? Stage::fragment : type == 1 ? Stage::vertex : Stage::compute;
                found = true;
            } else if (kind == code("ISG1")) {
                program.inputs = links(part, ignored);
            } else if (kind == code("OSG1")) {
                program.outputs = links(part, program.depth);
            } else if (kind == code("PSV0")) {
                const std::size_t info = part.word(0), count = part.word(4 + info);
                const auto stride = count ? part.word(8 + info) : 0;
                for (std::size_t r = 0; r < count; ++r) {
                    const auto entry = part.slice(12 + info + r * stride, 16);
                    const auto type = entry.word(0), last = entry.word(12);
                    const auto range = type == 1 ? D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER : type == 2 ? D3D12_DESCRIPTOR_RANGE_TYPE_CBV
                        : type <= 5 ? D3D12_DESCRIPTOR_RANGE_TYPE_SRV : D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
                    program.slots.push_back({entry.word(4), entry.word(8), UINT(range), last == UINT_MAX ? UINT_MAX : last - entry.word(8) + 1});
                }
            }
        }
        if (!found) throw std::runtime_error("no program in the container");
    }

    void create(const Program& first, const Program* fragment) override {
        std::vector<Slot> slots = first.slots;
        if (fragment)
            for (const auto& slot : fragment->slots) {
                const auto same = std::ranges::find_if(slots, [&](const Slot& s) { return s.set == slot.set && s.binding == slot.binding && s.type == slot.type; });
                if (same == slots.end()) slots.push_back(slot);
                else same->count = std::max(same->count, slot.count);
            }
        std::vector<D3D12_DESCRIPTOR_RANGE> ranges;
        for (const auto& slot : slots) ranges.push_back({D3D12_DESCRIPTOR_RANGE_TYPE(slot.type), slot.count, slot.binding, slot.set, 0});
        std::vector<D3D12_ROOT_PARAMETER> parameters(ranges.size());
        for (std::size_t i = 0; i < ranges.size(); ++i) parameters[i].DescriptorTable = {1, &ranges[i]};
        const D3D12_ROOT_SIGNATURE_DESC desc{UINT(parameters.size()), parameters.data(), 0, nullptr, D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT};
        ComPtr<ID3DBlob> blob, message;
        if (FAILED(D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &message)))
            throw std::runtime_error(message ? static_cast<const char*>(message->GetBufferPointer()) : "Cannot serialize the layout");
        ComPtr<ID3D12RootSignature> root;
        check(device->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&root)), "CreateRootSignature");
        ComPtr<ID3D12PipelineState> pipeline;
        if (first.stage == Stage::compute) {
            D3D12_COMPUTE_PIPELINE_STATE_DESC info{};
            info.pRootSignature = root.Get();
            info.CS = {first.bytes.data(), first.bytes.size()};
            check(device->CreateComputePipelineState(&info, IID_PPV_ARGS(&pipeline)), "CreateComputePipelineState");
            return;
        }
        std::vector<D3D12_INPUT_ELEMENT_DESC> inputs;
        std::vector<std::string> names;
        for (const auto& link : first.inputs) names.push_back(link.name.substr(0, link.name.find_last_not_of("0123456789") + 1));
        for (std::size_t i = 0; i < names.size(); ++i) {
            const auto number = first.inputs[i].number;
            const auto format = number == Number::real ? DXGI_FORMAT_R32G32B32A32_FLOAT : number == Number::integer ? DXGI_FORMAT_R32G32B32A32_SINT : DXGI_FORMAT_R32G32B32A32_UINT;
            const auto index = UINT(std::stoul(first.inputs[i].name.substr(names[i].size())));
            inputs.push_back({names[i].c_str(), index, format, UINT(i), 0, D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0});
        }
        D3D12_GRAPHICS_PIPELINE_STATE_DESC info{};
        info.pRootSignature = root.Get();
        info.VS = {first.bytes.data(), first.bytes.size()};
        info.InputLayout = {inputs.data(), UINT(inputs.size())};
        info.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
        info.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
        info.SampleMask = UINT_MAX;
        info.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        info.SampleDesc.Count = 1;
        info.DepthStencilState = {!fragment || fragment->depth, D3D12_DEPTH_WRITE_MASK_ALL, D3D12_COMPARISON_FUNC_ALWAYS, FALSE, 0, 0, {}, {}};
        if (info.DepthStencilState.DepthEnable) info.DSVFormat = DXGI_FORMAT_D32_FLOAT;
        for (auto& target : info.BlendState.RenderTarget) target.RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
        if (fragment) {
            info.PS = {fragment->bytes.data(), fragment->bytes.size()};
            for (const auto& link : fragment->outputs) {
                info.NumRenderTargets = std::max(info.NumRenderTargets, link.location + 1);
                info.RTVFormats[link.location] = link.number == Number::real ? DXGI_FORMAT_R16G16B16A16_FLOAT
                    : link.number == Number::integer ? DXGI_FORMAT_R32G32B32A32_SINT : DXGI_FORMAT_R32G32B32A32_UINT;
            }
        }
        check(device->CreateGraphicsPipelineState(&info, IID_PPV_ARGS(&pipeline)), "CreateGraphicsPipelineState");
    }

  private:
    ComPtr<ID3D12Device> device;
    std::string name;
};
} // namespace
std::unique_ptr<Factory> Factory::open() { return std::make_unique<NativeFactory>(); }
} // namespace hardware::programs
