#include "bh/image/image.hpp"

#include <cassert>
#include <stdexcept>

namespace bh {

Image::Image(int width, int height, Rgb fill) : width_(width), height_(height) {
    if (width <= 0 || height <= 0) {
        throw std::invalid_argument("Image dimensions must be positive");
    }
    pixels_.assign(static_cast<std::size_t>(width) * static_cast<std::size_t>(height), fill);
}

std::size_t Image::index(int x, int y) const {
    assert(x >= 0 && x < width_ && y >= 0 && y < height_);
    return static_cast<std::size_t>(y) * static_cast<std::size_t>(width_) +
           static_cast<std::size_t>(x);
}

Rgb& Image::at(int x, int y) { return pixels_[index(x, y)]; }
const Rgb& Image::at(int x, int y) const { return pixels_[index(x, y)]; }

} // namespace bh
