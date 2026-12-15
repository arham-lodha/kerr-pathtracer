// DualN<T, N>: N derivative directions in one evaluation. The reference is always bh::Dual seeded
// once per direction (which test_dual.cpp already checks against finite differences), plus central
// finite differences where an independent check is wanted.
//
// Groups: (1) one-argument functions, (2) arithmetic and two-argument functions against four
// separate Dual passes, (3) SchwarzschildKS inverse metric, (4) DualN nested under a Dual / Jet
// (the second AD layer geodesic_rhs wants), (5) NaN/inf detection and edge cases.
#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <type_traits>

#include "bh/math/dual.hpp"
#include "bh/math/dual_n.hpp"
#include "bh/math/jets.hpp"
#include "bh/spacetime/schwarzschild_ks.hpp"

namespace {

using bh::Dual;
using bh::DualN;
using bh::InverseMetricComponents;
using bh::Jet;
using bh::Point4;
using bh::Real;
using bh::SchwarzschildKS;
using std::size_t;

using D4 = DualN<Real, 4>;
using J1 = Jet<Real, 1>;

// ---- one-argument functions ---------------------------------------------------------------

/// f(x + eps_i seed_i) for all i at once: grad[i] must be seed_i * f'(x), with f' from Dual.
template <class F> void check_unary(F f, Real x) {
    const std::array<Real, 4> seed{1.0, -2.0, 0.5, 3.0};
    const D4 out = f(D4(x, seed));
    const Dual<> ref = f(Dual<>::variable(x));
    CHECK(out.value == ref.value); // bit-identical: same std:: call
    for (size_t i = 0; i < 4; ++i) {
        CHECK(out.grad[i] == doctest::Approx(seed[i] * ref.derivative).epsilon(1e-14));
    }
}

} // namespace

TEST_CASE("DualN: one-argument functions match Dual in every direction") {
    for (const Real x : {0.2, 0.5, 0.8}) {
        check_unary([](auto v) { using std::sin; return sin(v); }, x);
        check_unary([](auto v) { using std::cos; return cos(v); }, x);
        check_unary([](auto v) { using std::tan; return tan(v); }, x);
        check_unary([](auto v) { using std::asin; return asin(v); }, x);
        check_unary([](auto v) { using std::acos; return acos(v); }, x);
        check_unary([](auto v) { using std::atan; return atan(v); }, x);
        check_unary([](auto v) { using std::sinh; return sinh(v); }, x);
        check_unary([](auto v) { using std::cosh; return cosh(v); }, x);
        check_unary([](auto v) { using std::tanh; return tanh(v); }, x);
        check_unary([](auto v) { using std::exp; return exp(v); }, x);
        check_unary([](auto v) { using std::log; return log(v); }, x);
        check_unary([](auto v) { using std::log10; return log10(v); }, x);
        check_unary([](auto v) { using std::sqrt; return sqrt(v); }, x);
        check_unary([](auto v) { using std::cbrt; return cbrt(v); }, x);
        check_unary([](auto v) { using std::pow; return pow(v, 2.5); }, x);
        check_unary([](auto v) { using std::pow; return pow(v, -3.0); }, x);
        check_unary([](auto v) { using std::abs; return abs(v); }, x);
        check_unary([](auto v) { using std::abs; return abs(v); }, -x);
        check_unary([](auto v) { using std::fabs; return fabs(v); }, -x);
    }
}

TEST_CASE("DualN: pow with exponent zero is the constant 1") {
    const D4 r = pow(D4::variable(0.0, 1), 0.0); // 0^0 must not produce 0 * inf = NaN
    CHECK(r.value == 1.0);
    for (size_t i = 0; i < 4; ++i) CHECK(r.grad[i] == 0.0);
}

TEST_CASE("DualN: piecewise-constant functions have zero tangents") {
    const D4 x = D4::variable(2.7, 2);
    CHECK(floor(x).value == 2.0);
    CHECK(ceil(x).value == 3.0);
    CHECK(trunc(x).value == 2.0);
    CHECK(round(x).value == 3.0);
    for (size_t i = 0; i < 4; ++i) {
        CHECK(floor(x).grad[i] == 0.0);
        CHECK(ceil(x).grad[i] == 0.0);
        CHECK(trunc(x).grad[i] == 0.0);
        CHECK(round(x).grad[i] == 0.0);
    }
}

namespace {

// ---- four coordinates: one DualN pass versus four Dual passes ------------------------------

/// f(x0, x1, x2, x3) written once for any scalar. One DualN pass must give the same value and the
/// same four derivatives as four separate Dual passes (bit for bit when only +-*/ are involved,
/// to rounding otherwise).
template <class F> void check_matches_dual(F f, const std::array<Real, 4>& x, Real tol) {
    std::array<D4, 4> xn;
    for (size_t mu = 0; mu < 4; ++mu) xn[mu] = D4::variable(x[mu], mu);
    const D4 fn = f(xn[0], xn[1], xn[2], xn[3]);

    for (size_t a = 0; a < 4; ++a) {
        std::array<Dual<>, 4> xd;
        for (size_t mu = 0; mu < 4; ++mu)
            xd[mu] = (mu == a) ? Dual<>::variable(x[mu]) : Dual<>::constant(x[mu]);
        const Dual<> fd = f(xd[0], xd[1], xd[2], xd[3]);

        CHECK(fn.value == fd.value);
        if (tol == 0.0) {
            CHECK(fn.grad[a] == fd.derivative);
        } else {
            CHECK(fn.grad[a] == doctest::Approx(fd.derivative).epsilon(tol));
        }
    }
}

constexpr std::array<std::array<Real, 4>, 3> kX = {{
    {0.3, 1.7, -0.9, 2.2},
    {4.0, -2.5, 0.6, 1.1},
    {-1.0, 0.4, 3.3, -2.7},
}};

} // namespace

TEST_CASE("DualN: +, -, *, / with scalars and DualN, in all orders, are bit-identical to Dual") {
    auto f = [](auto a, auto b, auto c, auto d) {
        auto u = (a * b - c) / (d * d + 1.5);
        auto v = 2.0 * a + b / 3.0 - (1.0 - c) + (0.5 / d);
        auto w = -u * v + a - 7.0;
        w += b;
        w -= c * 0.25;
        w *= d;
        w /= (a + 10.0);
        w *= w; // aliasing: a *= a
        return w / u + (v * 4.0);
    };
    for (const auto& x : kX) check_matches_dual(f, x, 0.0);
}

TEST_CASE("DualN: composite expression with transcendental functions matches Dual") {
    auto f = [](auto a, auto b, auto c, auto d) {
        using std::atan2;
        using std::exp;
        using std::hypot;
        using std::log;
        using std::pow;
        using std::sin;
        using std::sqrt;
        const auto r = hypot(a, b);
        return sin(a * b) * exp(-c * c) / (sqrt(d * d + 1.0) + 1.0) + atan2(b, a) * log(r + 2.0) +
               pow(r, 1.5) + pow(r + 1.0, 2.0);
    };
    for (const auto& x : kX) check_matches_dual(f, x, 1e-14);
}

TEST_CASE("DualN: atan2, hypot, fmod, copysign, fmin/fmax, pow(a, b) with plain-number overloads") {
    auto f = [](auto a, auto b, auto c, auto d) {
        using std::atan2;
        using std::copysign;
        using std::fmax;
        using std::fmin;
        using std::fmod;
        using std::hypot;
        using std::pow;
        return atan2(a, 1.5) + atan2(0.5, b) + hypot(c, 2.0) + hypot(1.0, d) + fmod(a, 0.7) +
               fmod(5.0, c * c + 1.0) + copysign(b, -1.0) + fmin(a, c) + fmax(b, 0.1) +
               pow(a * a + 1.0, d) + pow(2.0, b);
    };
    for (const auto& x : kX) check_matches_dual(f, x, 1e-14);
}

TEST_CASE("DualN: comparisons look at the value only; == compares the tangents too") {
    const D4 a = D4::variable(1.0, 0);
    const D4 b = D4::variable(1.0, 1);
    CHECK_FALSE(a == b);
    CHECK_FALSE(a < b);
    CHECK_FALSE(a > b);
    CHECK(a <= b);
    CHECK(a < 2.0);
    CHECK(0.5 < a);
    CHECK(a == a);
}

namespace {

// ---- SchwarzschildKS ----------------------------------------------------------------------

using Grad = std::array<InverseMetricComponents<Real>, 4>; // Grad[a](m, n) = d_a g^{mn}

/// One DualN pass.
Grad gradient_dual_n(const SchwarzschildKS& s, const Point4<Real>& x) {
    Point4<D4> xn;
    for (size_t mu = 0; mu < 4; ++mu) xn[mu] = D4::variable(x[mu], mu);
    const auto g = s.inverse_metric(xn);
    Grad grad{};
    for (size_t a = 0; a < 4; ++a)
        for (size_t m = 0; m < 4; ++m)
            for (size_t n = 0; n < 4; ++n) grad[a](m, n) = g(m, n).grad[a];
    return grad;
}

/// Four Dual passes (what geodesic_rhs does today).
Grad gradient_dual(const SchwarzschildKS& s, const Point4<Real>& x) {
    Grad grad{};
    for (size_t a = 0; a < 4; ++a) {
        Point4<Dual<>> xd;
        for (size_t mu = 0; mu < 4; ++mu)
            xd[mu] = (mu == a) ? Dual<>::variable(x[mu]) : Dual<>::constant(x[mu]);
        const auto g = s.inverse_metric(xd);
        for (size_t m = 0; m < 4; ++m)
            for (size_t n = 0; n < 4; ++n) grad[a](m, n) = g(m, n).derivative;
    }
    return grad;
}

Grad gradient_fd(const SchwarzschildKS& s, const Point4<Real>& x, Real h = 1e-5) {
    Grad grad{};
    for (size_t a = 0; a < 4; ++a) {
        Point4<Real> xp = x, xm = x;
        xp[a] += h;
        xm[a] -= h;
        const auto gp = s.inverse_metric(xp);
        const auto gm = s.inverse_metric(xm);
        for (size_t m = 0; m < 4; ++m)
            for (size_t n = 0; n < 4; ++n) grad[a](m, n) = (gp(m, n) - gm(m, n)) / (2 * h);
    }
    return grad;
}

// Outside the horizon, inside it (r = sqrt(3) < 2; Kerr-Schild is regular there), and off-axis.
constexpr std::array<Point4<Real>, 5> kPoints = {{
    {{0.0, 6.0, 0.0, 0.0}},
    {{0.0, 3.0, 4.0, 1.0}},
    {{2.0, -1.0, 1.0, 1.0}},
    {{-5.0, 0.2, -9.0, 11.0}},
    {{1.0, 12.0, 7.0, -3.5}},
}};

} // namespace

TEST_CASE("DualN: SchwarzschildKS inverse metric, value and gradient") {
    const SchwarzschildKS s(1.0);
    for (const auto& x : kPoints) {
        Point4<D4> xn;
        for (size_t mu = 0; mu < 4; ++mu) xn[mu] = D4::variable(x[mu], mu);
        const auto g_n = s.inverse_metric(xn);
        const auto g_r = s.inverse_metric(x);

        const Grad via_n = gradient_dual_n(s, x);
        const Grad via_d = gradient_dual(s, x);
        const Grad via_fd = gradient_fd(s, x);

        for (size_t m = 0; m < 4; ++m) {
            for (size_t n = 0; n < 4; ++n) {
                CHECK(g_n(m, n).value == g_r(m, n)); // the value part is the Real evaluation
                for (size_t a = 0; a < 4; ++a) {
                    CHECK(via_n[a](m, n) == doctest::Approx(via_d[a](m, n)).epsilon(1e-14));
                    CHECK(via_n[a](m, n) == doctest::Approx(via_fd[a](m, n)).epsilon(1e-6));
                }
            }
        }
        // Stationary metric: nothing depends on t.
        for (size_t m = 0; m < 4; ++m)
            for (size_t n = 0; n < 4; ++n) CHECK(via_n[0](m, n) == 0.0);
    }
}

TEST_CASE("DualN: fewer directions than coordinates (N = 3, spatial only) agree with N = 4") {
    const SchwarzschildKS s(1.0);
    for (const auto& x : kPoints) {
        using D3 = DualN<Real, 3>;
        Point4<D3> x3;
        x3[0] = D3::constant(x[0]);
        for (size_t k = 0; k < 3; ++k) x3[k + 1] = D3::variable(x[k + 1], k);
        const auto g3 = s.inverse_metric(x3);
        const Grad via_n = gradient_dual_n(s, x);
        for (size_t m = 0; m < 4; ++m)
            for (size_t n = 0; n < 4; ++n)
                for (size_t k = 0; k < 3; ++k)
                    CHECK(g3(m, n).grad[k] == via_n[k + 1](m, n));
    }
}

// ---- DualN nested under an outer AD layer -------------------------------------------------
// The geodesic RHS wants to be differentiable in its own state: T = Dual or Jet outside, with
// DualN<T, 4> inside for d_alpha g^{mn}. The outer layer must not mix with the inner one.

TEST_CASE("DualN<Dual>: outer derivative of the inner gradient is the Hessian of g^{mn}") {
    using DD = DualN<Dual<>, 4>;
    const SchwarzschildKS s(1.0);
    const Real h = 1e-5;

    for (const auto& x : kPoints) {
        for (size_t b = 0; b < 4; ++b) { // outer direction
            Point4<DD> xn;
            for (size_t mu = 0; mu < 4; ++mu) {
                const Dual<> v = (mu == b) ? Dual<>::variable(x[mu]) : Dual<>::constant(x[mu]);
                xn[mu] = DD::variable(v, mu);
            }
            const auto g = s.inverse_metric(xn);

            Point4<Real> xp = x, xm = x;
            xp[b] += h;
            xm[b] -= h;
            const Grad gp = gradient_dual_n(s, xp);
            const Grad gm = gradient_dual_n(s, xm);
            const Grad g0 = gradient_dual_n(s, x);

            for (size_t m = 0; m < 4; ++m) {
                for (size_t n = 0; n < 4; ++n) {
                    // value of the value: g^{mn}; derivative of the value: d_b g^{mn}
                    CHECK(g(m, n).value.value == s.inverse_metric(x)(m, n));
                    CHECK(g(m, n).value.derivative == doctest::Approx(g0[b](m, n)).epsilon(1e-14));
                    for (size_t a = 0; a < 4; ++a) {
                        // inner tangent a: d_a g^{mn} (its value part), and its outer derivative
                        CHECK(g(m, n).grad[a].value ==
                              doctest::Approx(g0[a](m, n)).epsilon(1e-14));
                        const Real fd = (gp[a](m, n) - gm[a](m, n)) / (2 * h);
                        CHECK(g(m, n).grad[a].derivative == doctest::Approx(fd).epsilon(1e-6));
                    }
                }
            }
        }
    }
}

TEST_CASE("DualN<Jet>: same second derivatives with a Jet as the outer layer") {
    using DJ = DualN<J1, 4>;
    using DD = DualN<Dual<>, 4>;
    const SchwarzschildKS s(1.0);
    const Point4<Real>& x = kPoints[3];
    for (size_t b = 0; b < 4; ++b) {
        Point4<DJ> xj;
        Point4<DD> xd;
        for (size_t mu = 0; mu < 4; ++mu) {
            xj[mu] = DJ::variable((mu == b) ? J1::variable(x[mu]) : J1::constant(x[mu]), mu);
            xd[mu] = DD::variable((mu == b) ? Dual<>::variable(x[mu]) : Dual<>::constant(x[mu]),
                                  mu);
        }
        const auto gj = s.inverse_metric(xj);
        const auto gd = s.inverse_metric(xd);
        for (size_t m = 0; m < 4; ++m)
            for (size_t n = 0; n < 4; ++n)
                for (size_t a = 0; a < 4; ++a)
                    CHECK(gj(m, n).grad[a].derivative(1) ==
                          doctest::Approx(gd(m, n).grad[a].derivative).epsilon(1e-13));
    }
}

TEST_CASE("DualN: the concept's functions accept DualN points") {
    const SchwarzschildKS s(1.0);
    static_assert(std::is_same_v<decltype(s.inverse_metric(std::declval<Point4<D4>>())),
                                 InverseMetricComponents<D4>>);
    static_assert(std::is_same_v<decltype(s.metric(std::declval<Point4<D4>>())),
                                 bh::MetricComponents<D4>>);
    CHECK(true); // the static_asserts above are the test
}

// ---- NaN / inf and edge cases -------------------------------------------------------------

TEST_CASE("DualN: isnan / isinf / isfinite see a bad tangent on a finite value") {
    using std::isfinite;
    using std::isinf;
    using std::isnan;
    const D4 zero = D4::variable(0.0, 2);
    const D4 s = sqrt(zero); // value 0; seeded tangent 1 / 0 = inf, unseeded ones 0 / 0 = NaN
    CHECK(s.value == 0.0);
    CHECK(std::isinf(s.grad[2]));
    CHECK(std::isnan(s.grad[0])); // same as Dual::constant(0) through sqrt
    CHECK(isinf(s));
    CHECK(isnan(s));
    CHECK_FALSE(isfinite(s));
    CHECK_FALSE(isinf(D4::constant(1.0)));
    CHECK(isfinite(sqrt(D4::variable(4.0, 2))));

    const D4 nan = D4(std::numeric_limits<Real>::quiet_NaN());
    CHECK(isnan(nan));
    CHECK(isnan(nan * D4::variable(1.0, 0)));
}

TEST_CASE("DualN: constants and variables") {
    const D4 c = D4::constant(3.0);
    const D4 v = D4::variable(3.0, 3);
    for (size_t i = 0; i < 4; ++i) CHECK(c.grad[i] == 0.0);
    CHECK(v.grad[3] == 1.0);
    CHECK(v.grad[0] == 0.0);
    const D4 p = v * v * c; // 9 x, d/dx_3 = 18
    CHECK(p.value == 27.0);
    CHECK(p.grad[3] == 18.0);
    CHECK(p.grad[1] == 0.0);
}
