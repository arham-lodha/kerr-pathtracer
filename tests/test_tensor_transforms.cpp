// Change-of-chart transforms: a vector and a covector carried to another chart must still pair
// to the same number, since p_mu v^mu is a scalar.
#include <doctest/doctest.h>

#include <array>
#include <cstddef>

#include "bh/spacetime/spacetime.hpp"

namespace {

using bh::Covec4;
using bh::Jacobian4;
using bh::Real;
using bh::Vec4;
using std::size_t;

using Mat = std::array<std::array<Real, 4>, 4>;

Mat multiply(const Mat& a, const Mat& b) {
    Mat c{};
    for (size_t i = 0; i < 4; ++i)
        for (size_t j = 0; j < 4; ++j)
            for (size_t k = 0; k < 4; ++k) c[i][j] += a[i][k] * b[k][j];
    return c;
}

/// A non-symmetric Jacobian with an exactly known inverse: J = I + N with N strictly upper
/// triangular (nilpotent, N^4 = 0), so J^{-1} = I - N + N^2 - N^3.
Jacobian4<Real> test_jacobian() {
    Mat id{}, n{};
    for (size_t i = 0; i < 4; ++i) id[i][i] = 1.0;
    n[0][1] = 2.0;
    n[1][2] = -3.0;
    n[2][3] = 0.5;
    n[0][3] = 1.5;
    const Mat n2 = multiply(n, n);
    const Mat n3 = multiply(n2, n);
    Jacobian4<Real> j;
    for (size_t r = 0; r < 4; ++r) {
        for (size_t c = 0; c < 4; ++c) {
            j.m[r][c] = id[r][c] + n[r][c];
            j.inverse_m[r][c] = id[r][c] - n[r][c] + n2[r][c] - n3[r][c];
        }
    }
    return j;
}

} // namespace

TEST_CASE("Transforms: the test Jacobian's inverse really is its inverse") {
    const auto j = test_jacobian();
    const Mat prod = multiply(j.m, j.inverse_m);
    for (size_t r = 0; r < 4; ++r)
        for (size_t c = 0; c < 4; ++c) CHECK(prod[r][c] == doctest::Approx(r == c ? 1.0 : 0.0));
}

TEST_CASE("Transforms: pushing a vector and a covector forward preserves contract(p, v)") {
    const auto j = test_jacobian();
    const Vec4<Real> v{{0.7, -1.2, 2.5, 0.3}};
    const Covec4<Real> p{{-1.0, 0.4, 0.9, -2.2}};
    const Real before = bh::contract(p, v);
    const Real after = bh::contract(bh::pushforward(j, p), bh::pushforward(j, v));
    CHECK(after == doctest::Approx(before).epsilon(1e-14));
}

TEST_CASE("Transforms: inverted() swaps the Jacobians, so a round trip is the identity") {
    const auto j = test_jacobian();
    const auto back = j.inverted();
    for (size_t r = 0; r < 4; ++r) {
        for (size_t c = 0; c < 4; ++c) {
            CHECK(back.m[r][c] == j.inverse_m[r][c]);
            CHECK(back.inverse_m[r][c] == j.m[r][c]);
        }
    }

    const Vec4<Real> v{{0.7, -1.2, 2.5, 0.3}};
    const Covec4<Real> p{{-1.0, 0.4, 0.9, -2.2}};
    const auto v2 = bh::pushforward(back, bh::pushforward(j, v));
    const auto p2 = bh::pushforward(back, bh::pushforward(j, p));
    for (size_t mu = 0; mu < 4; ++mu) {
        CHECK(v2[mu] == doctest::Approx(v[mu]).epsilon(1e-14));
        CHECK(p2[mu] == doctest::Approx(p[mu]).epsilon(1e-14));
    }
}
