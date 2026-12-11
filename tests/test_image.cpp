#include <doctest/doctest.h>

#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

#include "bh/image/image.hpp"
#include "bh/image/image_io.hpp"

TEST_CASE("Image construction and pixel access") {
    bh::Image img(4, 3, {0.1f, 0.2f, 0.3f});
    CHECK(img.width() == 4);
    CHECK(img.height() == 3);
    CHECK(img.pixels().size() == 12);
    CHECK(img.at(3, 2) == bh::Rgb{0.1f, 0.2f, 0.3f});

    img.at(1, 2) = {1.0f, 0.0f, 0.0f};
    CHECK(img.at(1, 2).r == 1.0f);
    CHECK(img.pixels()[2 * 4 + 1].r == 1.0f); // row-major, top row first

    CHECK_THROWS_AS(bh::Image(0, 5), std::invalid_argument);
}

TEST_CASE("sRGB encoding") {
    CHECK(bh::linear_to_srgb(0.0f) == 0.0f);
    CHECK(bh::linear_to_srgb(1.0f) == 1.0f);
    CHECK(bh::linear_to_srgb(-1.0f) == 0.0f); // clamped
    CHECK(bh::linear_to_srgb(5.0f) == 1.0f);  // clamped
    // Linear 0.5 is about 0.7354 in sRGB.
    CHECK(static_cast<double>(bh::linear_to_srgb(0.5f)) == doctest::Approx(0.7353569).epsilon(1e-5));

    bh::Image img(1, 1, {0.0f, 0.5f, 1.0f});
    const auto bytes = bh::to_srgb8(img);
    REQUIRE(bytes.size() == 3);
    CHECK(bytes[0] == 0);
    CHECK(bytes[1] == 188);
    CHECK(bytes[2] == 255);
}

TEST_CASE("Writing PPM and PNG") {
    const auto dir = std::filesystem::temp_directory_path();
    bh::Image img(8, 4, {0.25f, 0.5f, 0.75f});

    SUBCASE("PPM header and size") {
        const auto path = dir / "bh_test_image.ppm";
        bh::write_image(img, path);
        std::ifstream f(path, std::ios::binary);
        std::string magic;
        int w = 0, h = 0, maxval = 0;
        f >> magic >> w >> h >> maxval;
        CHECK(magic == "P6");
        CHECK(w == 8);
        CHECK(h == 4);
        CHECK(maxval == 255);
        f.close();
        // Header "P6\n8 4\n255\n" is 11 bytes, + 8*4*3 bytes of data.
        CHECK(std::filesystem::file_size(path) == 11 + 8 * 4 * 3);
        std::filesystem::remove(path);
    }

    SUBCASE("PNG signature") {
        const auto path = dir / "bh_test_image.png";
        bh::write_image(img, path);
        std::ifstream f(path, std::ios::binary);
        unsigned char sig[8] = {};
        f.read(reinterpret_cast<char*>(sig), 8);
        const unsigned char expected[8] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
        for (int i = 0; i < 8; ++i) CHECK(sig[i] == expected[i]);
        f.close();
        std::filesystem::remove(path);
    }

    SUBCASE("Unknown extension throws") {
        CHECK_THROWS_AS(bh::write_image(img, dir / "x.jpg"), std::runtime_error);
    }
}
