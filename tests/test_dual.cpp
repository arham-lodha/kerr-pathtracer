// Dual numbers (forward-mode AD): check against analytic and finite-difference derivatives.
#include <doctest/doctest.h>

#include <cmath>
#include <initializer_list>

#include "bh/math/dual.hpp"

namespace {

using bh::Dual;
using bh::Real;

// f is a generic callable usable on both Dual<> and Real: `using std::sin; return sin(x);` picks
// std::sin for Real and (via ADL) bh::sin for Dual.
template <class F> void check_against_finite_difference(F f, Real x) {
    const Real h = 1e-6;
    const Dual<> result = f(Dual<>::variable(x));
    const Real fd = (f(x + h) - f(x - h)) / (2 * h);
    CHECK(result.value == doctest::Approx(f(x)).epsilon(1e-14));
    CHECK(result.derivative == doctest::Approx(fd).epsilon(1e-7));
}

} // namespace

TEST_CASE("Dual: elementary functions match finite differences") {
    for (const Real x : {0.2, 0.5, 0.8}) {
        check_against_finite_difference([](auto v) { using std::sin; return sin(v); }, x);
        check_against_finite_difference([](auto v) { using std::cos; return cos(v); }, x);
        check_against_finite_difference([](auto v) { using std::tan; return tan(v); }, x);
        check_against_finite_difference([](auto v) { using std::asin; return asin(v); }, x);
        check_against_finite_difference([](auto v) { using std::acos; return acos(v); }, x);
        check_against_finite_difference([](auto v) { using std::atan; return atan(v); }, x);
        check_against_finite_difference([](auto v) { using std::sinh; return sinh(v); }, x);
        check_against_finite_difference([](auto v) { using std::cosh; return cosh(v); }, x);
        check_against_finite_difference([](auto v) { using std::tanh; return tanh(v); }, x);
        check_against_finite_difference([](auto v) { using std::exp; return exp(v); }, x);
        check_against_finite_difference([](auto v) { using std::log; return log(v); }, x);
        check_against_finite_difference([](auto v) { using std::sqrt; return sqrt(v); }, x);
        check_against_finite_difference([](auto v) { using std::pow; return pow(v, 2.5); }, x);
        check_against_finite_difference([](auto v) { using std::abs; return abs(v); }, x);
        check_against_finite_difference([](auto v) { using std::abs; return abs(v); }, -x);
    }
}

TEST_CASE("Dual: chain rule through a composite expression") {
    auto f = [](auto x) {
        using std::exp;
        using std::sin;
        using std::sqrt;
        return sin(x * x) * exp(x) / (sqrt(x) + 1.0);
    };
    for (const Real x : {0.3, 1.1, 2.0}) {
        check_against_finite_difference(f, x);
    }
}

TEST_CASE("Dual: atan2 partial derivatives") {
    const Real y = 0.7, x = -1.3; // second quadrant: checks quadrant handling
    const Real r2 = x * x + y * y;
    const auto dy = bh::atan2(Dual<>::variable(y), Dual<>::constant(x));
    const auto dx = bh::atan2(Dual<>::constant(y), Dual<>::variable(x));
    CHECK(dy.value == doctest::Approx(std::atan2(y, x)).epsilon(1e-14));
    CHECK(dy.derivative == doctest::Approx(x / r2).epsilon(1e-14));
    CHECK(dx.derivative == doctest::Approx(-y / r2).epsilon(1e-14));
}

TEST_CASE("Dual: pow edge cases") {
    // x^0 is the constant 1: derivative 0, not NaN from 0 * pow(0, -1).
    const auto zero = bh::pow(Dual<>::variable(0.0), 0.0);
    CHECK(zero.value == 1.0);
    CHECK(zero.derivative == 0.0);
    // Integer exponent deduces (T comes from the base only).
    const auto cube = bh::pow(Dual<>::variable(2.0), 3);
    CHECK(cube.value == doctest::Approx(8.0));
    CHECK(cube.derivative == doctest::Approx(12.0));
}

TEST_CASE("Dual: abs picks the correct branch") {
    CHECK(bh::abs(Dual<>::variable(-2.0)).derivative == -1.0);
    CHECK(bh::abs(Dual<>::variable(2.0)).derivative == 1.0);
}

TEST_CASE("Dual: arithmetic with scalars on either side") {
    const auto x = Dual<>::variable(2.0);
    CHECK((x + 1.0) == Dual<>(3.0, 1.0));
    CHECK((1.0 + x) == Dual<>(3.0, 1.0));
    CHECK((x - 1.0) == Dual<>(1.0, 1.0));
    CHECK((1.0 - x) == Dual<>(-1.0, -1.0));
    CHECK((x * 3.0) == Dual<>(6.0, 3.0));
    CHECK((3.0 * x) == Dual<>(6.0, 3.0));
    CHECK((x / 2.0) == Dual<>(1.0, 0.5));
    CHECK((1.0 / x) == Dual<>(0.5, -0.25)); // d/dx (1/x) = -1/x^2
    CHECK((-x) == Dual<>(-2.0, -1.0));
}

TEST_CASE("Dual: compound assignment matches the binary operators") {
    const auto x = Dual<>::variable(2.0);
    const auto y = Dual<>(3.0, -0.5);

    auto a = x;
    a += y;
    CHECK(a == x + y);
    a = x;
    a -= y;
    CHECK(a == x - y);
    a = x;
    a *= y;
    CHECK(a == x * y);
    a = x;
    a /= y;
    CHECK(a == x / y);
    a = x;
    a += 1.5;
    CHECK(a == x + 1.5);
    a = x;
    a -= 1.5;
    CHECK(a == x - 1.5);
    a = x;
    a *= 1.5;
    CHECK(a == x * 1.5);
    a = x;
    a /= 1.5;
    CHECK(a == x / 1.5);

    a = x;
    a *= a; // aliasing: x^2
    CHECK(a == Dual<>(4.0, 4.0));
}

TEST_CASE("Dual: arithmetic is usable in constant expressions") {
    constexpr Dual<> x = Dual<>::variable(2.0);
    constexpr Dual<> f = x * x + 3.0 * x - 1.0; // f' = 2x + 3
    static_assert(f.value == 9.0);
    static_assert(f.derivative == 7.0);
    CHECK(f.derivative == 7.0);
}

TEST_CASE("Dual: ordering compares values, and every NaN comparison is false") {
    const Dual<> a(1.0, 5.0), b(2.0, -5.0);
    CHECK(a < b);
    CHECK(a <= b);
    CHECK(b > a);
    CHECK(b >= a);
    CHECK_FALSE(b < a);
    CHECK(a < 1.5);
    CHECK(1.5 < b);
    CHECK(a <= 1.0);
    CHECK(a >= 1.0);

    const Dual<> nan(std::nan(""), 0.0);
    CHECK_FALSE(nan < a);
    CHECK_FALSE(nan <= a);
    CHECK_FALSE(nan > a);
    CHECK_FALSE(nan >= a);
    CHECK_FALSE(a <= nan);
    CHECK_FALSE(a >= nan);
    CHECK_FALSE(nan <= 1.0);
    CHECK_FALSE(nan >= 1.0);
}

TEST_CASE("Dual: division does not square the denominator") {
    // (1 + 2e) / (1e200 (1 + e)) has derivative (2 - 1) / 1e200 = 1e-200. The textbook quotient
    // rule forms b^2 = inf and returns 0.
    const Dual<> q = Dual<>(1.0, 2.0) / Dual<>(1e200, 1e200);
    CHECK(q.value == 1e-200);
    CHECK(std::abs(q.derivative - 1e-200) < 1e-212);
    // Scalar on the left, same idea: d/dx (1 / (1e200 x)) at x = 1.
    const Dual<> r = 1.0 / Dual<>(1e200, 1e200);
    CHECK(std::abs(r.derivative + 1e-200) < 1e-212);
}
