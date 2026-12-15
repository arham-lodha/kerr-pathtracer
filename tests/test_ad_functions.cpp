// The less common functions of Dual and Jet (hypot, fmod, copysign, cbrt, log10, pow with a
// variable exponent, floor & co, fmin/fmax, isnan & co), and plain constants as arguments
// (atan2(y, 1.0)). Each is checked on both Dual and Jet, against finite differences.
#include <doctest/doctest.h>

#include <algorithm>
#include <cmath>
#include <limits>

#include "bh/math/dual.hpp"
#include "bh/math/jets.hpp"

namespace {

using bh::Dual;
using bh::Jet;
using bh::Real;

using J1 = Jet<Real, 1>;
using J4 = Jet<Real, 4>;

Real derivative_of(const Dual<>& d) {
    return d.derivative;
}
template <std::size_t K> Real derivative_of(const Jet<Real, K>& j) {
    return j.derivative(1);
}
Real value_of(const Dual<>& d) {
    return d.value;
}
template <std::size_t K> Real value_of(const Jet<Real, K>& j) {
    return j.value();
}

/// f(AD) must match f(Real) in value and a central difference in derivative, on both AD types.
template <class F> void check(F f, Real x) {
    const Real h = 1e-6;
    const Real fd = (f(x + h) - f(x - h)) / (2 * h);
    const Dual<> d = f(Dual<>::variable(x));
    const J1 j = f(J1::variable(x));
    CHECK(value_of(d) == doctest::Approx(f(x)).epsilon(1e-13));
    CHECK(value_of(j) == doctest::Approx(f(x)).epsilon(1e-13));
    CHECK(derivative_of(d) == doctest::Approx(fd).epsilon(1e-7));
    CHECK(derivative_of(j) == doctest::Approx(fd).epsilon(1e-7));
}

} // namespace

TEST_CASE("AD: plain constants as arguments, on either side") {
    for (const Real x : {0.4, 1.7}) {
        check(
            [](auto v) {
                using std::atan2;
                return atan2(v, 1.3);
            },
            x);
        check(
            [](auto v) {
                using std::atan2;
                return atan2(0.7, v);
            },
            x);
        check(
            [](auto v) {
                using std::atan2;
                return atan2(-v, -2.0);
            },
            x); // 3rd quadrant
        check(
            [](auto v) {
                using std::hypot;
                return hypot(v, 2.0);
            },
            x);
        check(
            [](auto v) {
                using std::hypot;
                return hypot(1.5, v);
            },
            x);
        check(
            [](auto v) {
                using std::hypot;
                return hypot(v, v * 0.5 + 1.0);
            },
            x);
        check(
            [](auto v) {
                using std::pow;
                return pow(2.0, v);
            },
            x);
        check(
            [](auto v) {
                using std::pow;
                return pow(v, v);
            },
            x);
        check(
            [](auto v) {
                using std::pow;
                return pow(v, v * 0.5 + 1.0);
            },
            x);
        check(
            [](auto v) {
                using std::fmod;
                return fmod(v + 5.05, 0.9);
            },
            x);
        check(
            [](auto v) {
                using std::fmod;
                return fmod(7.3, v + 0.5);
            },
            x);
        check(
            [](auto v) {
                using std::fmod;
                return fmod(-v - 5.05, 0.9);
            },
            x);
        check(
            [](auto v) {
                using std::copysign;
                return copysign(v, -1.0);
            },
            x);
        check(
            [](auto v) {
                using std::copysign;
                return copysign(-v, 1.0);
            },
            x);
        check(
            [](auto v) {
                using std::copysign;
                return copysign(2.0, -v);
            },
            x);
    }
}

TEST_CASE("AD: cbrt, log10, fabs") {
    for (const Real x : {0.3, 1.1, 8.0}) {
        check(
            [](auto v) {
                using std::cbrt;
                return cbrt(v);
            },
            x);
        check(
            [](auto v) {
                using std::cbrt;
                return cbrt(-v);
            },
            x); // negative argument
        check(
            [](auto v) {
                using std::log10;
                return log10(v);
            },
            x);
        check(
            [](auto v) {
                using std::fabs;
                return fabs(-v);
            },
            x);
    }
    CHECK(bh::cbrt(Dual<>::variable(-8.0)).value == -2.0);
    CHECK(bh::cbrt(Dual<>::variable(-8.0)).derivative == doctest::Approx(1.0 / 12.0));
    CHECK(bh::cbrt(J4::variable(-8.0)).value() == doctest::Approx(-2.0).epsilon(1e-14));
}

TEST_CASE("AD: pow with a variable exponent") {
    // A constant exponent given as a Dual/Jet is routed to the Real-exponent version: exact, and
    // valid for a negative base.
    const auto d = bh::pow(Dual<>::variable(-2.0), Dual<>::constant(3.0));
    CHECK(d.value == -8.0);
    CHECK(d.derivative == 12.0);
    const auto j = bh::pow(J4::variable(-2.0), J4::constant(3.0));
    CHECK(j.derivative(0) == -8.0);
    CHECK(j.derivative(1) == 12.0);
    CHECK(j.derivative(3) == 6.0);

    // Both variable: d/dx x^x = x^x (1 + log x); Jet to 4th order equals exp(x log x).
    const Real x0 = 1.3;
    const auto dd = bh::pow(Dual<>::variable(x0), Dual<>::variable(x0));
    CHECK(dd.derivative == doctest::Approx(std::pow(x0, x0) * (1.0 + std::log(x0))).epsilon(1e-14));
    const J4 x = J4::variable(x0);
    const J4 a = bh::pow(x, x), b = bh::exp(x * bh::log(x));
    for (std::size_t n = 0; n <= 4; ++n)
        CHECK(a.taylor[n] == doctest::Approx(b.taylor[n]).epsilon(1e-12));

    // Plain base: d^n/dx^n 2^x = 2^x (ln 2)^n; a constant exponent has derivative 0.
    const J4 p = bh::pow(2.0, x);
    for (std::size_t n = 0; n <= 4; ++n)
        CHECK(p.derivative(n) ==
              doctest::Approx(std::pow(2.0, x0) * std::pow(std::log(2.0), n)).epsilon(1e-13));
    CHECK(bh::pow(0.0, Dual<>::constant(2.0)).derivative == 0.0); // not 0 * log(0) = NaN
}

TEST_CASE("AD: Jet fmod, hypot and log10 to higher order") {
    const Real x0 = 4.3;
    const J4 x = J4::variable(x0);

    const J4 m = bh::fmod(x, 0.9); // x minus a constant: value fmod, slope 1, rest 0
    CHECK(m.value() == std::fmod(x0, 0.9));
    CHECK(m.taylor[1] == 1.0);
    for (std::size_t n = 2; n <= 4; ++n)
        CHECK(m.taylor[n] == 0.0);

    // fmod(a, b) with b variable: a - b trunc(a/b). a = 7.5 + e, b = 2 + 0.5 e: trunc = 3.
    const Dual<> f = bh::fmod(Dual<>(7.5, 1.0), Dual<>(2.0, 0.5));
    CHECK(f.value == 1.5);
    CHECK(f.derivative == doctest::Approx(1.0 - 0.5 * 3.0));
    const Dual<> g = bh::fmod(Dual<>(-7.5, 1.0), Dual<>(2.0, 0.5)); // trunc = -3
    CHECK(g.value == -1.5);
    CHECK(g.derivative == doctest::Approx(1.0 + 0.5 * 3.0));

    const J4 h = bh::hypot(x, 2.0), ref = bh::sqrt(x * x + 4.0);
    for (std::size_t n = 0; n <= 4; ++n)
        CHECK(h.taylor[n] == doctest::Approx(ref.taylor[n]).epsilon(1e-13));
    const J4 l = bh::log10(x), lref = bh::log(x) / std::log(10.0);
    for (std::size_t n = 0; n <= 4; ++n)
        CHECK(l.taylor[n] == doctest::Approx(lref.taylor[n]).epsilon(1e-13));
}

TEST_CASE("AD: floor, ceil, trunc, round are locally constant") {
    for (const Real x : {2.7, -2.7, 3.5}) {
        const Dual<> d = Dual<>::variable(x);
        const J4 j = J4::variable(x);
        CHECK(bh::floor(d).value == std::floor(x));
        CHECK(bh::ceil(d).value == std::ceil(x));
        CHECK(bh::trunc(d).value == std::trunc(x));
        CHECK(bh::round(d).value == std::round(x));
        CHECK(bh::floor(d).derivative == 0.0);
        CHECK(bh::ceil(d).derivative == 0.0);
        CHECK(bh::trunc(d).derivative == 0.0);
        CHECK(bh::round(d).derivative == 0.0);
        for (std::size_t n = 1; n <= 4; ++n) {
            CHECK(bh::floor(j).taylor[n] == 0.0);
            CHECK(bh::round(j).taylor[n] == 0.0);
        }
        CHECK(bh::floor(j).value() == std::floor(x));
    }
}

TEST_CASE("AD: copysign follows the first argument's derivative, the second's sign") {
    CHECK(bh::copysign(Dual<>::variable(2.0), -1.0) == Dual<>(-2.0, -1.0));
    CHECK(bh::copysign(Dual<>::variable(2.0), 1.0) == Dual<>(2.0, 1.0));
    CHECK(bh::copysign(Dual<>::variable(-2.0), 1.0) == Dual<>(2.0, -1.0));
    CHECK(bh::copysign(Dual<>::variable(-2.0), -1.0) == Dual<>(-2.0, 1.0));
    CHECK(bh::copysign(3.0, Dual<>::variable(-2.0)) == Dual<>(-3.0, 0.0));
    CHECK(bh::copysign(J4::variable(-2.0), 1.0).derivative(1) == -1.0);
}

TEST_CASE("AD: fmin, fmax, and std::min / std::max") {
    const Dual<> a = Dual<>::variable(1.0), b(2.0, 5.0);
    CHECK(bh::fmin(a, b) == a);
    CHECK(bh::fmax(a, b) == b);
    CHECK(bh::fmin(a, 3.0) == a);
    CHECK(bh::fmax(a, 3.0) == Dual<>(3.0, 0.0));
    CHECK(bh::fmin(0.5, a) == Dual<>(0.5, 0.0));
    CHECK(bh::fmax(0.5, a) == a);
    CHECK(bh::fmin(a, a) == a); // tie returns the first

    // A NaN value loses to a number.
    const Dual<> nan(std::numeric_limits<Real>::quiet_NaN(), 1.0);
    CHECK(bh::fmin(nan, b) == b);
    CHECK(bh::fmax(nan, b) == b);
    CHECK(bh::fmin(b, nan) == b);
    CHECK(bh::fmax(b, nan) == b);

    // std::min/max work through the ordering operators and keep the derivative.
    using std::max;
    using std::min;
    CHECK(min(a, b) == a);
    CHECK(max(a, b) == b);
    CHECK(min(J4::variable(1.0), J4::constant(2.0)).derivative(1) == 1.0);
    CHECK(bh::fmax(J4::variable(1.0), 2.0).derivative(1) == 0.0);
    CHECK(bh::fmax(J4::variable(3.0), 2.0).derivative(1) == 1.0);
}

TEST_CASE("AD: isnan / isinf / isfinite look at every part, signbit at the value") {
    const Real inf = std::numeric_limits<Real>::infinity();
    const Real nan = std::numeric_limits<Real>::quiet_NaN();

    CHECK(bh::isfinite(Dual<>(1.0, 2.0)));
    CHECK_FALSE(bh::isnan(Dual<>(1.0, 2.0)));
    CHECK_FALSE(bh::isinf(Dual<>(1.0, 2.0)));
    CHECK(bh::isnan(Dual<>(1.0, nan)));
    CHECK(bh::isnan(Dual<>(nan, 1.0)));
    CHECK(bh::isinf(Dual<>(1.0, inf)));
    CHECK_FALSE(bh::isfinite(Dual<>(1.0, inf)));
    CHECK_FALSE(bh::isfinite(Dual<>(1.0, nan)));

    // The case this exists for: finite value, infinite derivative.
    CHECK(bh::isinf(bh::sqrt(Dual<>::variable(0.0))));
    CHECK_FALSE(bh::isfinite(bh::sqrt(J4::variable(0.0))));
    CHECK(bh::isfinite(bh::sqrt(J4::variable(2.0))));

    J4 j = J4::variable(1.0);
    CHECK(bh::isfinite(j));
    j.taylor[3] = nan;
    CHECK(bh::isnan(j));
    CHECK_FALSE(bh::isfinite(j));
    j.taylor[3] = -inf;
    CHECK(bh::isinf(j));

    CHECK(bh::signbit(Dual<>(-1.0, 2.0)));
    CHECK_FALSE(bh::signbit(Dual<>(1.0, -2.0)));
    CHECK(bh::signbit(J4::variable(-1.0)));
}

TEST_CASE("AD: plain-constant arguments also work for nested scalars") {
    // Jet<Jet<Real,1>,1> and Dual<Dual<>> take a plain Real, which has to reach the inner type.
    using Inner = Jet<Real, 1>;
    using Outer = Jet<Inner, 1>;
    const Outer x = Outer::variable(Inner::constant(0.8));
    CHECK(bh::atan2(x, 1.3).value().value() == doctest::Approx(std::atan2(0.8, 1.3)));
    CHECK(bh::atan2(0.7, x).value().value() == doctest::Approx(std::atan2(0.7, 0.8)));
    CHECK(bh::hypot(x, 2.0).value().value() == doctest::Approx(std::hypot(0.8, 2.0)));
    CHECK(bh::fmod(x + 5.0, 0.9).value().value() == doctest::Approx(std::fmod(5.8, 0.9)));
    CHECK(bh::copysign(x, -1.0).value().value() == -0.8);
    CHECK(bh::fmax(x, 1.0).value().value() == 1.0);
    CHECK(bh::pow(2.0, x).value().value() == doctest::Approx(std::pow(2.0, 0.8)));
    CHECK(bh::floor(x).value().value() == 0.0);
    CHECK(bh::isfinite(x));

    using DD = Dual<Dual<>>;
    const DD y = DD::variable(Dual<>::variable(0.8));
    CHECK(bh::atan2(y, 1.3).value.value == doctest::Approx(std::atan2(0.8, 1.3)));
    CHECK(bh::hypot(1.5, y).value.value == doctest::Approx(std::hypot(1.5, 0.8)));
    CHECK(bh::pow(2.0, y).value.value == doctest::Approx(std::pow(2.0, 0.8)));
    CHECK(bh::fmod(y + 5.0, 0.9).value.value == doctest::Approx(std::fmod(5.8, 0.9)));
    CHECK(bh::isfinite(y));

    // Second derivative of hypot(x, 2) via Dual<Dual<>>: d²/dx² sqrt(x² + 4) = 4 / (x² + 4)^{3/2}.
    const DD h = bh::hypot(y, 2.0);
    CHECK(h.derivative.derivative ==
          doctest::Approx(4.0 / std::pow(0.8 * 0.8 + 4.0, 1.5)).epsilon(1e-12));
}
