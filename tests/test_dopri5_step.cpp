// Tests for one Dormand–Prince 5(4) step (stage 2 of the integrator), on ODEs with known
// solutions so no metric is involved.
//
// Expected API (src/bh/integrator/dormand_prince.hpp; rename freely and adjust here):
//
//   template <class Y, class D> struct DP5Step { Y y; D error; D kfinal; };
//     y      : 5th-order solution at lambda + h
//     error  : y5 - y4, the embedded error estimate (a D, i.e. a difference of states)
//     kfinal : f(y) at the new point (FSAL: the 7th stage is the next step's k1)
//   template <class Y, class D, class F>
//   DP5Step<Y, D> dopri5_step(F&& f, const Y& y, const D& k1, Real h);   // k1 = f(y)
//
// Y and D only need: D + D, Real * D, Y + D -> Y. The ODE is autonomous, y' = f(y), as
// Hamilton's equations are.
//
// What is checked (orders are measured, so a wrong tableau entry shows up as a wrong slope):
//   * local error of y   ~ h^6  (5th-order method)      -> halving h divides it by ~64
//   * err estimate       ~ h^5  (it is the 4th-order error) -> halving h divides it by ~32
//   * global error over a fixed interval ~ h^5           -> halving h divides it by ~32
//   * FSAL: kfinal is exactly f(y_new)
//   * y' = const is integrated exactly, with zero error estimate
#include <doctest/doctest.h>

#include <cmath>
#include <initializer_list>
#include <numbers>

#include "bh/integrator/dormand_prince.hpp"

namespace {

using bh::Real;

// Minimal 2-vector for the harmonic oscillator. Used as both Y and D.
struct V2 {
    Real a{}, b{};
};
V2 operator+(V2 u, V2 v) { return {u.a + v.a, u.b + v.b}; }
V2 operator*(Real s, V2 v) { return {s * v.a, s * v.b}; }

// y'' = -y written as (q, p)' = (p, -q); solution from (1, 0) is (cos t, -sin t).
const auto oscillator = [](const V2& y) { return V2{y.b, -y.a}; };
// y' = y, solution e^t.
const auto growth = [](const Real& y) { return y; };

// Local error of one step of size h on y' = y from y = 1.
Real local_error_growth(Real h) {
    const auto s = bh::dopri5_step(growth, Real{1.0}, Real{1.0}, h);
    return std::abs(s.y - std::exp(h));
}

Real err_estimate_growth(Real h) {
    const auto s = bh::dopri5_step(growth, Real{1.0}, Real{1.0}, h);
    return std::abs(s.error);
}

// Global error at t = 2 pi after n equal steps of the oscillator, threading FSAL through.
Real global_error_oscillator(int n) {
    const Real h = 2.0 * std::numbers::pi / n;
    V2 y{1.0, 0.0};
    V2 k = oscillator(y);
    for (int i = 0; i < n; ++i) {
        const auto s = bh::dopri5_step(oscillator, y, k, h);
        y = s.y;
        k = s.kfinal;
    }
    return std::hypot(y.a - 1.0, y.b);
}

// Observed order between two step sizes h and h/2: log2(e(h) / e(h/2)).
Real slope(Real e_h, Real e_half) { return std::log2(e_h / e_half); }

} // namespace

TEST_CASE("dopri5_step: local error is O(h^6)") {
    const Real e1 = local_error_growth(0.2);
    const Real e2 = local_error_growth(0.1);
    const Real e3 = local_error_growth(0.05);
    CAPTURE(e1);
    CAPTURE(e2);
    CAPTURE(e3);
    CHECK(slope(e1, e2) == doctest::Approx(6.0).epsilon(0.08));
    CHECK(slope(e2, e3) == doctest::Approx(6.0).epsilon(0.08));
}

TEST_CASE("dopri5_step: error estimate is O(h^5) and bounds the actual error") {
    const Real e1 = err_estimate_growth(0.2);
    const Real e2 = err_estimate_growth(0.1);
    const Real e3 = err_estimate_growth(0.05);
    CAPTURE(e1);
    CAPTURE(e2);
    CAPTURE(e3);
    CHECK(slope(e1, e2) == doctest::Approx(5.0).epsilon(0.08));
    CHECK(slope(e2, e3) == doctest::Approx(5.0).epsilon(0.08));
    // The estimate is the error of the 4th-order solution, so it should exceed the true error of
    // the 5th-order one: the controller is then conservative.
    for (const Real h : {0.2, 0.1, 0.05}) {
        CAPTURE(h);
        CHECK(err_estimate_growth(h) > local_error_growth(h));
    }
}

TEST_CASE("dopri5_step: global error over a period is O(h^5)") {
    const Real e1 = global_error_oscillator(20);
    const Real e2 = global_error_oscillator(40);
    const Real e3 = global_error_oscillator(80);
    CAPTURE(e1);
    CAPTURE(e2);
    CAPTURE(e3);
    CHECK(slope(e1, e2) == doctest::Approx(5.0).epsilon(0.08));
    CHECK(slope(e2, e3) == doctest::Approx(5.0).epsilon(0.08));
    CHECK(e3 < 1e-8);
}

TEST_CASE("dopri5_step: FSAL stage equals f at the new point") {
    const V2 y{0.3, -0.7};
    const auto s = bh::dopri5_step(oscillator, y, oscillator(y), 0.25);
    const V2 f_new = oscillator(s.y);
    CHECK(s.kfinal.a == f_new.a);
    CHECK(s.kfinal.b == f_new.b);
}

TEST_CASE("dopri5_step: constant right-hand side is integrated exactly") {
    // The weights b_i and b*_i each sum to 1, so y' = c gives y + h c and a zero estimate.
    const auto constant = [](const V2&) { return V2{2.0, -3.0}; };
    const V2 y{1.0, 1.0};
    const auto s = bh::dopri5_step(constant, y, constant(y), 0.5);
    CHECK(s.y.a == doctest::Approx(2.0).epsilon(1e-15));
    CHECK(s.y.b == doctest::Approx(-0.5).epsilon(1e-15));
    CHECK(std::abs(s.error.a) < 1e-15);
    CHECK(std::abs(s.error.b) < 1e-15);
}

// ---------------------------------------------------------------------------
// Starting step size (Hairer, Norsett & Wanner II.4), on PhaseSpaceState with a hand-made rhs
// ---------------------------------------------------------------------------

namespace {

bh::PhaseSpaceState<Real> make_state() {
    bh::PhaseSpaceState<Real> y{};
    for (std::size_t mu = 0; mu < 4; ++mu) {
        y.x[mu] = 1.0 + static_cast<Real>(mu);
        y.p[mu] = 0.5 - 0.25 * static_cast<Real>(mu);
    }
    return y;
}

} // namespace

TEST_CASE("initial_step_size: constant rhs has d2 = 0, so h = min(100 h0, (0.01/d1)^(1/5))") {
    const bh::TraceOptions opt{};
    const bh::PhaseSpaceState<Real> y = make_state();
    bh::PhaseSpaceTangent<Real> c{};
    c.dx[0] = 3.0;
    c.dp[2] = -2.0;
    const auto f = [&c](const bh::PhaseSpaceState<Real>&) { return c; };

    const bh::Flat8 yf = bh::flattenState(y);
    const bh::Flat8 sc = bh::tolerance_scale(yf, yf, opt.rtol, opt.atol);
    const Real d0 = bh::scaled_rms(yf, sc);
    const Real d1 = bh::scaled_rms(bh::flattenTangent(c), sc);
    REQUIRE(d0 > 1e-5);
    REQUIRE(d1 > 1e-5);
    const Real h0 = 0.01 * d0 / d1;

    const Real h = bh::initial_step_size(f, y, c, opt);
    CHECK(h == doctest::Approx(std::min(100.0 * h0, std::pow(0.01 / d1, 0.2))).epsilon(1e-12));
}

TEST_CASE("initial_step_size: zero rhs falls back to 1e-6") {
    const bh::TraceOptions opt{};
    const bh::PhaseSpaceState<Real> y = make_state();
    const bh::PhaseSpaceTangent<Real> zero{};
    const auto f = [&zero](const bh::PhaseSpaceState<Real>&) { return zero; };
    CHECK(bh::initial_step_size(f, y, zero, opt) == 1e-6);
}
