// hello_render: smoke test for the build + image pipeline.
// Writes a gradient image; no physics involved.
//
// Usage: hello_render [output.png|output.ppm] [width] [height]

#include <cstdlib>
#include <exception>
#include <iostream>
#include <string>

#include "bh/image/image.hpp"
#include "bh/image/image_io.hpp"

int main(int argc, char** argv) {
    try {
        const std::string out = argc > 1 ? argv[1] : "hello.png";
        const int width = argc > 2 ? std::stoi(argv[2]) : 640;
        const int height = argc > 3 ? std::stoi(argv[3]) : 360;

        bh::Image image(width, height);
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                // Pixel centres, normalised to [0,1].
                const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(width);
                const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(height);
                image.at(x, y) = {u, v, 0.25f};
            }
        }

        bh::write_image(image, out);
        std::cout << "Wrote " << width << "x" << height << " image to " << out << '\n';
        return EXIT_SUCCESS;
    } catch (const std::exception& e) {
        std::cerr << "hello_render: " << e.what() << '\n';
        return EXIT_FAILURE;
    }
}
