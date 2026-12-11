#pragma once
// Writing images to disk.
//
// PNG/PPM are *display* formats: linear values are clamped to [0,1] and
// encoded with the sRGB transfer curve to 8 bits. No tone mapping is applied;
// that is an artistic step and belongs elsewhere (PLAN.md §8.3).
// TODO(later): EXR output for radiometric data.

#include <cstdint>
#include <filesystem>
#include <vector>

#include "bh/image/image.hpp"

namespace bh {

/// Linear [0,1] -> sRGB-encoded [0,1] (IEC 61966-2-1). Input is clamped.
[[nodiscard]] float linear_to_srgb(float linear) noexcept;

/// Image -> interleaved 8-bit sRGB (RGBRGB..., row-major, top row first).
[[nodiscard]] std::vector<std::uint8_t> to_srgb8(const Image& image);

/// Throws std::runtime_error on failure.
void write_ppm(const Image& image, const std::filesystem::path& path);
void write_png(const Image& image, const std::filesystem::path& path);

/// Picks the format from the extension (.png or .ppm).
void write_image(const Image& image, const std::filesystem::path& path);

} // namespace bh
