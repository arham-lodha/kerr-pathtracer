#pragma once
// A simple linear-RGB float image buffer. Pixel (0,0) is the top-left corner.
//
// Values are *linear* radiance-like quantities (not sRGB-encoded). Encoding to
// 8-bit sRGB happens only when writing PNG/PPM (see image_io.hpp).

#include <cstddef>
#include <vector>

#include "bh/config.hpp"

namespace bh {

struct Rgb {
    float r = 0.0f;
    float g = 0.0f;
    float b = 0.0f;

    friend bool operator==(const Rgb&, const Rgb&) = default;
};

class Image {
public:
    Image() = default;
    Image(int width, int height, Rgb fill = {});

    [[nodiscard]] int width() const noexcept { return width_; }
    [[nodiscard]] int height() const noexcept { return height_; }
    [[nodiscard]] bool empty() const noexcept { return pixels_.empty(); }

    /// Bounds-checked in debug builds (assert).
    [[nodiscard]] Rgb& at(int x, int y);
    [[nodiscard]] const Rgb& at(int x, int y) const;

    [[nodiscard]] const std::vector<Rgb>& pixels() const noexcept { return pixels_; }

private:
    [[nodiscard]] std::size_t index(int x, int y) const;

    int width_ = 0;
    int height_ = 0;
    std::vector<Rgb> pixels_;
};

} // namespace bh
