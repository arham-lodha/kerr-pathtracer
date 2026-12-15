// K-jets (truncated Taylor series): first order against Dual, higher orders against closed-form
// derivatives, identities and finite differences; nesting for mixed partials.
#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <initializer_list>

#include "bh/math/dual.hpp"
#include "bh/math/jets.hpp"

namespace {

using bh::Dual;
using bh::Jet;
using bh::Real;
using std::size_t;

constexpr size_t kOrder = 6;
using J1 = Jet<Real, 1>;
using J6 = Jet<Real, kOrder>;

/// Every coefficient of order >= 1 must vanish, and the value must match.
template <size_t K>
void check_constant(const Jet<Real, K>& j, Real value, Real tol = 1e-13) {
    CHECK(j.value() == doctest::Approx(value).epsilon(tol));
    for (size_t n = 1; n <= K; ++n) CHECK(j.taylor[n] == doctest::Approx(0.0).scale(1.0).epsilon(tol));
}

/// j must be the identity seed x0 + ε exactly, up to rounding. The default tolerance allows for
/// round-off growth through large intermediate series (e.g. tan(1.4) ~ 5.8, order-6 terms).
template <size_t K> void check_identity(const Jet<Real, K>& j, Real x0, Real tol = 1e-10) {
    CHECK(j.value() == doctest::Approx(x0).epsilon(tol));
    CHECK(j.taylor[1] == doctest::Approx(1.0).epsilon(tol));
    for (size_t n = 2; n <= K; ++n) CHECK(j.taylor[n] == doctest::Approx(0.0).scale(1.0).epsilon(tol));
}

/// First-order Jet must agree with Dual on value and derivative.
template <class F> void check_against_dual(F f, Real x) {
    const J1 j = f(J1::variable(x));
    const Dual<> d = f(Dual<>::variable(x));
    CHECK(j.value() == doctest::Approx(d.value).epsilon(1e-14));
    CHECK(j.derivative(1) == doctest::Approx(d.derivative).epsilon(1e-13));
}

} // namespace

TEST_CASE("Jet: layout, seeding and derivative()") {
    static_assert(sizeof(Jet<Real, 3>) == 4 * sizeof(Real));
    const J6 x = J6::variable(2.0);
    check_identity(x, 2.0);
    const J6 c = J6::constant(2.0);
    check_constant(c, 2.0);
    CHECK_FALSE(x == c);

    // x^3 at 2: derivatives 8, 12, 12, 6, 0, ...
    const J6 cube = x * x * x;
    CHECK(cube.derivative(0) == 8.0);
    CHECK(cube.derivative(1) == 12.0);
    CHECK(cube.derivative(2) == 12.0);
    CHECK(cube.derivative(3) == 6.0);
    CHECK(cube.derivative(4) == 0.0);
}

TEST_CASE("Jet: first order agrees with Dual") {
    for (const Real x : {0.2, 0.5, 0.8}) {
        check_against_dual([](auto v) { using std::sin; return sin(v); }, x);
        check_against_dual([](auto v) { using std::cos; return cos(v); }, x);
        check_against_dual([](auto v) { using std::tan; return tan(v); }, x);
        check_against_dual([](auto v) { using std::asin; return asin(v); }, x);
        check_against_dual([](auto v) { using std::acos; return acos(v); }, x);
        check_against_dual([](auto v) { using std::atan; return atan(v); }, x);
        check_against_dual([](auto v) { using std::sinh; return sinh(v); }, x);
        check_against_dual([](auto v) { using std::cosh; return cosh(v); }, x);
        check_against_dual([](auto v) { using std::tanh; return tanh(v); }, x);
        check_against_dual([](auto v) { using std::exp; return exp(v); }, x);
        check_against_dual([](auto v) { using std::log; return log(v); }, x);
        check_against_dual([](auto v) { using std::sqrt; return sqrt(v); }, x);
        check_against_dual([](auto v) { using std::pow; return pow(v, 2.5); }, x);
        check_against_dual([](auto v) { using std::abs; return abs(v); }, x);
        check_against_dual([](auto v) { using std::abs; return abs(-v); }, x);
        check_against_dual([](auto v) { return v * v + 3.0 * v - 1.0 / v; }, x);
        check_against_dual([](auto v) { return (2.0 - v) / (v + 1.5) * 0.5 + v / 4.0 - (-v); }, x);
    }
}

TEST_CASE("Jet: higher derivatives match closed forms") {
    const Real x0 = 0.7;
    const J6 x = J6::variable(x0);

    const J6 e = bh::exp(x); // every derivative is e^x0
    for (size_t n = 0; n <= kOrder; ++n) CHECK(e.derivative(n) == doctest::Approx(std::exp(x0)));

    const J6 s = bh::sin(x); // sin, cos, -sin, -cos, ...
    const J6 c = bh::cos(x);
    for (size_t n = 0; n <= kOrder; ++n) {
        const Real sign = (n % 4 < 2) ? 1.0 : -1.0;
        const Real sin_n = sign * ((n % 2 == 0) ? std::sin(x0) : std::cos(x0));
        const Real cos_n = (n % 2 == 0) ? sign * std::cos(x0) : -sign * std::sin(x0);
        CHECK(s.derivative(n) == doctest::Approx(sin_n).epsilon(1e-13));
        CHECK(c.derivative(n) == doctest::Approx(cos_n).epsilon(1e-13));
    }

    const J6 l = bh::log(x); // (-1)^{n+1} (n-1)! / x^n
    Real fact = 1.0;
    for (size_t n = 1; n <= kOrder; ++n) {
        if (n > 1) fact *= static_cast<Real>(n - 1);
        const Real sign = (n % 2 == 1) ? 1.0 : -1.0;
        CHECK(l.derivative(n) == doctest::Approx(sign * fact / std::pow(x0, n)).epsilon(1e-12));
    }

    const Real r = -1.5; // falling factorial r (r-1) ... (r-n+1) x^{r-n}
    const J6 p = bh::pow(x, r);
    Real falling = 1.0;
    for (size_t n = 0; n <= kOrder; ++n) {
        CHECK(p.derivative(n) ==
              doctest::Approx(falling * std::pow(x0, r - static_cast<Real>(n))).epsilon(1e-12));
        falling *= r - static_cast<Real>(n);
    }

    const J6 sq = bh::sqrt(x); // compare with pow(x, 0.5)
    const J6 half = bh::pow(x, 0.5);
    for (size_t n = 0; n <= kOrder; ++n)
        CHECK(sq.taylor[n] == doctest::Approx(half.taylor[n]).epsilon(1e-12));
}

TEST_CASE("Jet: identities hold to all orders") {
    for (const Real x0 : {0.3, 0.9, 1.4}) {
        const J6 x = J6::variable(x0);
        check_constant(bh::sin(x) * bh::sin(x) + bh::cos(x) * bh::cos(x), 1.0);
        check_constant(bh::cosh(x) * bh::cosh(x) - bh::sinh(x) * bh::sinh(x), 1.0);
        check_identity(bh::exp(bh::log(x)), x0);
        check_identity(bh::log(bh::exp(x)), x0);
        check_identity(bh::sqrt(x) * bh::sqrt(x), x0);
        check_identity(bh::pow(bh::pow(x, 2.5), 0.4), x0);
        check_identity(bh::asin(bh::sin(x)), x0); // x0 in (-pi/2, pi/2)
        check_identity(bh::acos(bh::cos(x)), x0); // x0 in (0, pi)
        check_identity(bh::atan(bh::tan(x)), x0);
        check_identity(bh::atan2(bh::sin(x), bh::cos(x)), x0);
        check_identity(bh::atan2(-bh::sin(x) * 2.0, -bh::cos(x) * 2.0) + std::acos(-1.0), x0);
        const J6 t = bh::tanh(x) - bh::sinh(x) / bh::cosh(x);
        check_constant(t, 0.0);
    }
}

TEST_CASE("Jet: second derivative matches finite differences") {
    auto f = [](auto x) {
        using std::exp;
        using std::sin;
        using std::sqrt;
        return sin(x * x) * exp(x) / (sqrt(x) + 1.0);
    };
    for (const Real x0 : {0.3, 1.1, 2.0}) {
        const Real h = 1e-4;
        const Real fd2 = (f(x0 + h) - 2.0 * f(x0) + f(x0 - h)) / (h * h);
        const Jet<Real, 2> j = f(Jet<Real, 2>::variable(x0));
        CHECK(j.value() == doctest::Approx(f(x0)).epsilon(1e-14));
        CHECK(j.derivative(2) == doctest::Approx(fd2).epsilon(1e-6));
    }
}

TEST_CASE("Jet: Taylor polynomial approximates f to order K+1") {
    auto f = [](auto x) {
        using std::atan;
        using std::cosh;
        return atan(x) * cosh(x);
    };
    const Real x0 = 0.4, delta = 1e-2;
    const J6 j = f(J6::variable(x0));
    Real taylor_sum = 0.0;
    for (size_t n = kOrder + 1; n-- > 0;) taylor_sum = taylor_sum * delta + j.taylor[n];
    // Remainder ~ delta^7 ~ 1e-14 times a modest constant.
    CHECK(taylor_sum == doctest::Approx(f(x0 + delta)).epsilon(1e-13));
}

TEST_CASE("Jet: pow edge cases") {
    const auto zero = bh::pow(J6::variable(0.0), 0.0); // x^0 is the constant 1, no NaN
    check_constant(zero, 1.0);
    const auto cube = bh::pow(J6::variable(0.0), 3); // integer exponent: exact at 0
    CHECK(cube.derivative(0) == 0.0);
    CHECK(cube.derivative(1) == 0.0);
    CHECK(cube.derivative(2) == 0.0);
    CHECK(cube.derivative(3) == 6.0);
    CHECK(cube.derivative(4) == 0.0);
    const auto neg = bh::pow(J6::variable(-2.0), -2); // integer exponent, negative base
    CHECK(neg.derivative(0) == doctest::Approx(0.25));
    CHECK(neg.derivative(1) == doctest::Approx(0.25)); // -2 x^-3 at -2
    CHECK(neg.derivative(2) == doctest::Approx(6.0 / 16.0)); // 6 x^-4
}

TEST_CASE("Jet: compound assignment matches the binary operators, including aliasing") {
    const J6 x = J6::variable(0.8);
    const J6 y = bh::exp(x) + 1.0;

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
    a *= 1.5;
    CHECK(a == x * 1.5);
    a = x;
    a /= 1.5;
    CHECK(a == x / 1.5);

    a = x;
    a *= a; // x^2: 0.64, 1.6, 2, 0...
    CHECK(a.derivative(1) == doctest::Approx(1.6));
    CHECK(a.derivative(2) == doctest::Approx(2.0));
    CHECK(a.derivative(3) == 0.0);
    a = x;
    a /= a;
    check_constant(a, 1.0);
}

TEST_CASE("Jet: nesting gives mixed partials") {
    // f(x, y) = x*y + sin(x)/y. Outer level seeds x, inner level seeds y.
    using Inner = Jet<Real, 1>;
    using Outer = Jet<Inner, 1>;
    for (const auto& [x0, y0] : {std::array<Real, 2>{0.3, 1.1}, std::array<Real, 2>{1.4, 0.7}}) {
        const Outer x = Outer::variable(Inner::constant(x0));
        const Outer y = Outer::constant(Inner::variable(y0));
        const Outer f = x * y + bh::sin(x) / y;

        const Inner f_and_dy = f.taylor[0];  // (f, df/dy)
        const Inner dx_and_dxy = f.taylor[1]; // (df/dx, d2f/dxdy)
        CHECK(f_and_dy.value() == doctest::Approx(x0 * y0 + std::sin(x0) / y0));
        CHECK(f_and_dy.derivative(1) == doctest::Approx(x0 - std::sin(x0) / (y0 * y0)));
        CHECK(dx_and_dxy.value() == doctest::Approx(y0 + std::cos(x0) / y0));
        CHECK(dx_and_dxy.derivative(1) == doctest::Approx(1.0 - std::cos(x0) / (y0 * y0)));
    }
}

TEST_CASE("Jet: arithmetic is usable in constant expressions") {
    constexpr auto x = Jet<Real, 3>::variable(2.0);
    constexpr auto f = x * x + 3.0 * x - 1.0; // f' = 2x + 3, f'' = 2
    static_assert(f.value() == 9.0);
    static_assert(f.derivative(1) == 7.0);
    static_assert(f.derivative(2) == 2.0);
    static_assert(f.derivative(3) == 0.0);
    CHECK(f.derivative(1) == 7.0);
}

TEST_CASE("Jet: ordering compares values, and every NaN comparison is false") {
    const J1 a(1.0), b(2.0);
    CHECK(a < b);
    CHECK(a <= b);
    CHECK(b > a);
    CHECK(b >= a);
    CHECK(a < 1.5);
    CHECK(1.5 < b);
    CHECK(a <= 1.0);
    CHECK(a >= 1.0);

    const J1 nan(std::nan(""));
    CHECK_FALSE(nan < a);
    CHECK_FALSE(nan <= a);
    CHECK_FALSE(nan > a);
    CHECK_FALSE(nan >= a);
    CHECK_FALSE(a <= nan);
    CHECK_FALSE(a >= nan);
    CHECK_FALSE(nan <= 1.0);
    CHECK_FALSE(nan >= 1.0);

    // Nested: a plain Real compares against the outer jet through the inner type.
    using Outer = Jet<J1, 1>;
    const Outer x = Outer::variable(J1::constant(2.0));
    CHECK(x < 3.0);
    CHECK(x >= 2.0);
    CHECK(1.0 < x);
}

TEST_CASE("Jet: tanh has its own recurrence (finite for huge arguments, closed-form derivatives)") {
    // sinh/cosh would be inf/inf here.
    for (const Real x0 : {800.0, -800.0}) {
        const J6 t = bh::tanh(J6::variable(x0));
        CHECK(t.value() == (x0 > 0 ? 1.0 : -1.0));
        for (size_t n = 1; n <= kOrder; ++n) CHECK(t.taylor[n] == 0.0);
    }

    // With u = 1 - t^2: tanh' = u, tanh'' = -2 t u, tanh''' = -2 u (1 - 3 t^2).
    const Real x0 = 0.4;
    const Real t0 = std::tanh(x0), u = 1.0 - t0 * t0;
    const J6 t = bh::tanh(J6::variable(x0));
    CHECK(t.derivative(0) == doctest::Approx(t0).epsilon(1e-14));
    CHECK(t.derivative(1) == doctest::Approx(u).epsilon(1e-13));
    CHECK(t.derivative(2) == doctest::Approx(-2.0 * t0 * u).epsilon(1e-13));
    CHECK(t.derivative(3) == doctest::Approx(-2.0 * u * (1.0 - 3.0 * t0 * t0)).epsilon(1e-12));
}

TEST_CASE("Jet: first-order division and multiplication agree with Dual bit for bit") {
    const Dual<> da(0.7, 1.3), db(-1.9, 0.4);
    const J1 ja = J1::constant(0.7) + (J1::variable(0.0) * 1.3);
    const J1 jb = J1::constant(-1.9) + (J1::variable(0.0) * 0.4);
    const Dual<> dq = da / db, dp = da * db;
    const J1 jq = ja / jb, jp = ja * jb;
    CHECK(jq.value() == dq.value);
    CHECK(jq.taylor[1] == dq.derivative);
    CHECK(jp.value() == dp.value);
    CHECK(jp.taylor[1] == dp.derivative);
}
