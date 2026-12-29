// SPDX-License-Identifier: MIT
#include "capture.hpp"
#include "resources.hpp"
#include "../output.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <glm/gtc/packing.hpp>
#include <fstream>
#include <span>
#include <stdexcept>
#include <vector>

namespace engine::gpu::vk {
namespace {
// PNG (W3C, sections 10 and 11.2) with the stored blocks of RFC 1951 section 3.2.4.
// Capture is a diagnostic path. Keep a single row of CPU pixels and no extra runtime.
constexpr auto crcTable = [] {
    std::array<uint32_t, 256> table{};
    for (uint32_t i = 0; i < table.size(); ++i) {
        uint32_t n = i;
        for (int bit = 0; bit < 8; ++bit)
            n = (n >> 1) ^ ((n & 1u) ? 0xedb88320u : 0u);
        table[i] = n;
    }
    return table;
}();

void append(std::vector<uint8_t>& bytes, uint32_t value) {
    for (int shift = 24; shift >= 0; shift -= 8)
        bytes.push_back(uint8_t(value >> shift));
}

void chunk(std::ostream& out, const char (&type)[5], std::span<const uint8_t> body) {
    auto word = [&](uint32_t value) {
        for (int shift = 24; shift >= 0; shift -= 8)
            out.put(static_cast<char>(uint8_t(value >> shift)));
    };
    word(static_cast<uint32_t>(body.size()));
    out.write(type, 4);
    if (!body.empty())
        out.write(reinterpret_cast<const char*>(body.data()), std::streamsize(body.size()));
    uint32_t crc = UINT32_MAX;
    auto next = [&](uint8_t byte) { crc = (crc >> 8) ^ crcTable[(crc ^ byte) & 255]; };
    for (unsigned i = 0; i < 4; ++i)
        next(uint8_t(type[i]));
    for (uint8_t byte : body)
        next(byte);
    word(~crc);
}

// HDR surfaces store linear scRGB. A PFM preserves negative values and
// highlights above diffuse white. Rows start at the bottom of the picture.
void pfm(std::ostream& out, const Buffer& pixels, VkExtent2D extent) {
    out << "PF\n" << extent.width << ' ' << extent.height
        << (std::endian::native == std::endian::little ? "\n-1\n" : "\n1\n");
    std::vector<uint16_t> source(size_t(extent.width) * 4);
    std::vector<float> row(size_t(extent.width) * 3);
    const auto pitch = source.size() * sizeof(uint16_t);
    for (uint32_t y = extent.height; y-- > 0;) {
        pixels.read(source.data(), pitch, size_t(y) * pitch);
        for (size_t x = 0; x < extent.width; ++x)
            for (size_t c = 0; c < 3; ++c)
                row[x * 3 + c] = glm::unpackHalf1x16(source[x * 4 + c]);
        out.write(reinterpret_cast<const char*>(row.data()), std::streamsize(row.size() * sizeof(float)));
    }
}

uint8_t srgbByte(float linear) {
    if (!(linear > 0))
        return 0;
    const auto x = (std::min)(linear, 1.f);
    const auto encoded = x <= .0031308f ? 12.92f * x : 1.055f * std::pow(x, 1.f / 2.4f) - .055f;
    return uint8_t(std::lround(encoded * 255.f));
}

void png(std::ostream& out, const Buffer& pixels, VkExtent2D extent, float paperWhite) {
    constexpr uint8_t signature[]{137, 80, 78, 71, 13, 10, 26, 10};
    out.write(reinterpret_cast<const char*>(signature), sizeof(signature));
    std::vector<uint8_t> block;
    append(block, extent.width);
    append(block, extent.height);
    block.insert(block.end(), {8, 6, 0, 0, 0}); // RGBA8, non-interlaced
    chunk(out, "IHDR", block);

    // Consecutive IDAT payloads form one zlib stream, with one Adler-32
    // checksum across all filtered bytes, including each row's filter byte.
    const size_t pitch = size_t(extent.width) * 4;
    std::vector<uint8_t> row(pitch + 1, 0); // Filter type 0, followed by the raw row.
    std::vector<uint16_t> source(paperWhite > 0 ? pitch : 0);
    const float scale = paperWhite > 0 ? detail::scRgbWhite / paperWhite : 0.f;
    uint32_t a = 1, b = 0;
    for (uint32_t y = 0; y < extent.height; ++y) {
        if (source.empty()) {
            pixels.read(row.data() + 1, pitch, size_t(y) * pitch);
        } else {
            const auto bytes = source.size() * sizeof(uint16_t);
            pixels.read(source.data(), bytes, size_t(y) * bytes);
            for (size_t x = 0; x < pitch; x += 4) {
                for (size_t c = 0; c < 3; ++c)
                    row[x + 1 + c] = srgbByte(glm::unpackHalf1x16(source[x + c]) * scale);
                row[x + 4] = 255;
            }
        }
        for (size_t start = 0; start < row.size();) {
            const auto count = (std::min)(row.size() - start, size_t(UINT16_MAX));
            const auto part = std::span(row).subspan(start, count);
            block.clear();
            if (!y && !start)
                block.insert(block.end(), {0x78, 0x01}); // zlib, no dictionary, fastest level
            start += count;
            const bool last = y + 1 == extent.height && start == row.size();
            block.insert(block.end(), {uint8_t(last), uint8_t(count), uint8_t(count >> 8), uint8_t(~count),
                                       uint8_t(~count >> 8)});
            block.insert(block.end(), part.begin(), part.end());
            for (const auto byte : part) {
                a = (a + byte) % 65521;
                b = (b + a) % 65521;
            }
            if (last)
                append(block, (b << 16) | a);
            chunk(out, "IDAT", block);
        }
    }
    chunk(out, "IEND", {});
}
} // namespace

void capture(Context& context, const Image& color, const std::filesystem::path& path, float paperWhite) {
    const bool hdr = color.format == VK_FORMAT_R16G16B16A16_SFLOAT;
    const bool raw = hdr && path.extension() == ".pfm";
    const auto stride = hdr ? 8u : 4u;
    if (!color.image || (!hdr && color.format != VK_FORMAT_R8G8B8A8_UNORM) || !color.extent.width ||
        !color.extent.height || uint64_t(color.extent.width) * color.extent.height > SIZE_MAX / stride ||
        (raw && color.extent.width > SIZE_MAX / (3 * sizeof(float))) || path.empty())
        throw std::invalid_argument("Vulkan capture needs an RGBA8 or scRGB surface and output path");
    if (hdr && !raw && (!(paperWhite > 0) || !std::isfinite(paperWhite)))
        throw std::logic_error("An HDR capture needs the paper white");
    const auto size = VkDeviceSize(color.extent.width) * color.extent.height * stride;
    Buffer pixels(context, size, VK_BUFFER_USAGE_TRANSFER_DST_BIT);
    const auto commands = context.begin();
    const VkImageMemoryBarrier source{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                                      nullptr,
                                      VK_ACCESS_MEMORY_WRITE_BIT,
                                      VK_ACCESS_TRANSFER_READ_BIT,
                                      VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                      VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                      VK_QUEUE_FAMILY_IGNORED,
                                      VK_QUEUE_FAMILY_IGNORED,
                                      color.image,
                                      {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0,
                         nullptr, 0, nullptr, 1, &source);
    const VkBufferImageCopy copy{
        0, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {}, {color.extent.width, color.extent.height, 1}};
    vkCmdCopyImageToBuffer(commands, color.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, pixels.buffer, 1,
                           &copy);
    const VkBufferMemoryBarrier ready{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
                                      nullptr,
                                      VK_ACCESS_TRANSFER_WRITE_BIT,
                                      VK_ACCESS_HOST_READ_BIT,
                                      VK_QUEUE_FAMILY_IGNORED,
                                      VK_QUEUE_FAMILY_IGNORED,
                                      pixels.buffer,
                                      0,
                                      size};
    vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr,
                         1, &ready, 0, nullptr);
    context.submit();
    context.wait();

    if (path.has_parent_path())
        std::filesystem::create_directories(path.parent_path());
    std::ofstream out(path, std::ios::binary);
    if (!out)
        throw std::runtime_error("Cannot open Vulkan capture " + path.string());
    if (raw)
        pfm(out, pixels, color.extent);
    else
        png(out, pixels, color.extent, hdr ? paperWhite : 0.f);
    out.close();
    if (!out)
        throw std::runtime_error("Cannot write Vulkan capture " + path.string());
}
} // namespace engine::gpu::vk
