#include "bh/image/image_io.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <stdexcept>
#include <string>

#include <stb_image_write.h>

namespace bh {

float linear_to_srgb(float linear) noexcept {
    // NaN -> 0 so a single bad pixel doesn't poison the output silently;
    // physics code should catch NaNs long before this point.
    if (!(linear > 0.0f)) return 0.0f;
    if (linear >= 1.0f) return 1.0f;
    if (linear <= 0.0031308f) return 12.92f * linear;
    return 1.055f * std::pow(linear, 1.0f / 2.4f) - 0.055f;
}

std::vector<std::uint8_t> to_srgb8(const Image& image) {
    std::vector<std::uint8_t> out;
    out.reserve(image.pixels().size() * 3);
    auto encode = [](float v) {
        return static_cast<std::uint8_t>(std::lround(linear_to_srgb(v) * 255.0f));
    };
    for (const Rgb& p : image.pixels()) {
        out.push_back(encode(p.r));
        out.push_back(encode(p.g));
        out.push_back(encode(p.b));
    }
    return out;
}

void write_ppm(const Image& image, const std::filesystem::path& path) {
    if (image.empty()) throw std::runtime_error("write_ppm: image is empty");
    std::ofstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("write_ppm: cannot open " + path.string());

    file << "P6\n" << image.width() << ' ' << image.height() << "\n255\n";
    const auto bytes = to_srgb8(image);
    file.write(reinterpret_cast<const char*>(bytes.data()),
               static_cast<std::streamsize>(bytes.size()));
    if (!file) throw std::runtime_error("write_ppm: write failed for " + path.string());
}

void write_png(const Image& image, const std::filesystem::path& path) {
    if (image.empty()) throw std::runtime_error("write_png: image is empty");
    const auto bytes = to_srgb8(image);
    const int ok = stbi_write_png(path.string().c_str(), image.width(), image.height(),
                                  3, bytes.data(), image.width() * 3);
    if (ok == 0) throw std::runtime_error("write_png: failed to write " + path.string());
}

void write_image(const Image& image, const std::filesystem::path& path) {
    std::string ext = path.extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (ext == ".png") {
        write_png(image, path);
    } else if (ext == ".ppm") {
        write_ppm(image, path);
    } else {
        throw std::runtime_error("write_image: unsupported extension '" + ext +
                                 "' (use .png or .ppm)");
    }
}

} // namespace bh
