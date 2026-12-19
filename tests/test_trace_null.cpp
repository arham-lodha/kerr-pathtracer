// Physics tests for trace_null (stage 3 of the integrator): whole rays, checked against things
// whose answer is known without the integrator.
//
//   * Minkowski: rays are straight lines, H stays 0, and the step controller grows h quickly.
//   * Schwarzschild (Kerr-Schild): H = 0, p_t and L_z = x p_y - y p_x are conserved along the ray.
//   * Weak-field deflection of an equatorial ray with impact parameter b, against the series
//       delta = 4u + (15 pi / 4) u^2 + (128 / 3) u^3 + (3465 pi / 64) u^4 + O(u^5),   u = M / b
//     (Keeton & Petters 2005, with the PPN parameters of GR; the u^5 coefficient is 3584/5).
//   * Capture vs escape on either side of the photon-sphere impact parameter b_c = 3 sqrt(3) M.
//   * A ray that is allowed to fall into r = 0 ends in StepUnderflow, not MaxSteps or a hang.
//
//   * Escape needs r > r_escape AND dr/dlambda >= 0, so a ray that starts outside r_escape but is
//     heading inward is traced through, not stopped at step 0.
#include <doctest/doctest.h>

#include <cmath>
#include <numbers>

#include "bh/integrator/dormand_prince.hpp"
#include "bh/spacetime/minkowski.hpp"
#include "bh/spacetime/schwarzschild_ks.hpp"

namespace {

using bh::Minkowski;
using bh::PhaseSpaceState;
using bh::Real;
using bh::SchwarzschildKS;
using bh::Termination;
using bh::TraceOptions;

constexpr Real kM = 1.0;

/// A future-directed null ray at (t, x, y, z) = (0, x0, y0, 0) whose spatial momentum points
/// along +x, with p_t = -1 (E = 1). Solves g^{mn} p_m p_n = 0 for the size k of p_x:
///   g^{xx} k^2 + 2 g^{tx} p_t k + g^{tt} p_t^2 = 0,   larger root.
template <class S> PhaseSpaceState<Real> null_ray_along_x(const S& s, Real x0, Real y0) {
    PhaseSpaceState<Real> z{};
    z.x = {{0.0, x0, y0, 0.0}};
    const auto gi = s.inverse_metric(z.x);
    const Real pt = -1.0;
    const Real A = gi(1, 1);
    const Real B = gi(0, 1) * pt;
    const Real C = gi(0, 0) * pt * pt;
    const Real k = (-B + std::sqrt(B * B - A * C)) / A;
    z.p = {{pt, k, 0.0, 0.0}};
    return z;
}

Real angular_momentum_z(const PhaseSpaceState<Real>& z) {
    return z.x[1] * z.p[2] - z.x[2] * z.p[1];
}

/// Impact parameter b = |L_z| / E of an equatorial ray.
Real impact_parameter(const PhaseSpaceState<Real>& z) {
    return std::abs(angular_momentum_z(z)) / -z.p[0];
}

/// Equatorial ray coming in from x = x0 < 0 along +x with exactly the impact parameter b: the
/// size of p_x depends weakly on y0, so rescale y0 until |L_z| / E = b.
PhaseSpaceState<Real> ray_with_impact_parameter(const SchwarzschildKS& s, Real x0, Real b) {
    Real y0 = b;
    PhaseSpaceState<Real> z = null_ray_along_x(s, x0, y0);
    for (int i = 0; i < 20; ++i) {
        y0 *= b / impact_parameter(z);
        z = null_ray_along_x(s, x0, y0);
    }
    return z;
}

/// Angle between the spatial momenta at the start and the end of an equatorial ray. Far from the
/// hole Kerr-Schild p_i are Cartesian momenta up to O(M/r).
Real deflection_angle(const PhaseSpaceState<Real>& in, const PhaseSpaceState<Real>& out) {
    const Real a_in = std::atan2(in.p[2], in.p[1]);
    const Real a_out = std::atan2(out.p[2], out.p[1]);
    return std::abs(a_out - a_in);
}

} // namespace

TEST_CASE("trace_null: Minkowski rays are straight lines") {
    const Minkowski s;
    TraceOptions opt;
    opt.r_escape = 100.0;
    const PhaseSpaceState<Real> z0{{{0.0, -20.0, 5.0, 3.0}}, {{-1.0, 0.6, 0.0, 0.8}}};
    const auto res = bh::trace_null(s, z0, opt);

    REQUIRE(res.why == Termination::Escaped);
    const auto& z = res.final_state;
    // Displacement is parallel to the constant direction (0.6, 0, 0.8): its cross product vanishes.
    const Real dx = z.x[1] - z0.x[1], dy = z.x[2] - z0.x[2], dz = z.x[3] - z0.x[3];
    CHECK(std::abs(dy) < 1e-10);
    CHECK(std::abs(0.8 * dx - 0.6 * dz) < 1e-10);
    // Light moves at speed 1: elapsed coordinate time equals distance travelled.
    CHECK(z.x[0] == doctest::Approx(std::sqrt(dx * dx + dy * dy + dz * dz)).epsilon(1e-12));
    // Momentum never changes in flat space.
    for (std::size_t m = 0; m < 4; ++m) {
        CHECK(z.p[m] == z0.p[m]);
    }
    // Zero error estimate: h grows by the maximal factor each step, so very few steps are needed.
    CHECK(res.steps < 20);
    CHECK(res.rejected == 0);
}

TEST_CASE("trace_null: H, p_t and L_z are conserved in Schwarzschild") {
    const SchwarzschildKS s(kM);
    TraceOptions opt;
    opt.r_escape = 2000.0;
    for (const Real b : {6.0, 10.0, 30.0}) {
        CAPTURE(b);
        const auto z0 = ray_with_impact_parameter(s, -1000.0, b);
        REQUIRE(std::abs(bh::hamiltonian(s, z0)) < 1e-14);
        const auto res = bh::trace_null(s, z0, opt);
        REQUIRE(res.why == Termination::Escaped);
        const auto& z = res.final_state;

        CHECK(std::abs(bh::hamiltonian(s, z)) < 1e-9);
        CHECK(z.p[0] == z0.p[0]); // dp_t is exactly 0, so p_t never changes
        CHECK(angular_momentum_z(z) ==
              doctest::Approx(angular_momentum_z(z0)).epsilon(1e-9));
        CHECK(std::abs(z.x[3]) < 1e-12); // stays in the equatorial plane
        CHECK(std::abs(z.p[3]) < 1e-12);
        // The controller should rarely overshoot.
        CHECK(res.rejected <= res.steps / 5 + 5);
    }
}

TEST_CASE("trace_null: weak-field deflection matches the post-Newtonian series") {
    const SchwarzschildKS s(kM);
    TraceOptions opt;
    opt.rtol = 1e-12;
    opt.atol = 1e-14;
    opt.r_escape = 2e6;
    for (const Real b : {100.0, 300.0, 1000.0}) {
        CAPTURE(b);
        const auto z0 = ray_with_impact_parameter(s, -1e6, b);
        const auto res = bh::trace_null(s, z0, opt);
        REQUIRE(res.why == Termination::Escaped);

        const Real u = kM / b;
        const Real expected =
            4.0 * u + 15.0 * std::numbers::pi / 4.0 * u * u + 128.0 / 3.0 * u * u * u +
            3465.0 * std::numbers::pi / 64.0 * u * u * u * u;
        // Budget: the next series term (717 u^5, 7e-8 at b = 100), plus the deflection not yet
        // accumulated at a finite distance (~M b / r^2 at each end) and O(M / r) in reading the
        // angle off p_i. Measured residuals: 7.5e-8, 8e-11, 7.5e-10 for b = 100, 300, 1000;
        // dropping the u^2 term alone would leave 1e-3, 1e-4, 1e-5.
        const Real tol = 1000.0 * u * u * u * u * u + 1e-8;
        CAPTURE(expected);
        CHECK(std::abs(deflection_angle(z0, res.final_state) - expected) < tol);
    }
}

TEST_CASE("trace_null: capture and escape on either side of b = 3 sqrt(3) M") {
    const SchwarzschildKS s(kM);
    TraceOptions opt;
    opt.r_escape = 2000.0;
    const Real b_crit = 3.0 * std::sqrt(3.0) * kM;

    const auto inside =
        bh::trace_null(s, ray_with_impact_parameter(s, -1000.0, b_crit * (1 - 1e-3)), opt);
    CHECK(inside.why == Termination::Horizon);

    const auto outside =
        bh::trace_null(s, ray_with_impact_parameter(s, -1000.0, b_crit * (1 + 1e-3)), opt);
    CHECK(outside.why == Termination::Escaped);

    // Far from critical: a head-on ray falls in, a wide one escapes.
    CHECK(bh::trace_null(s, ray_with_impact_parameter(s, -1000.0, 1.0), opt).why ==
          Termination::Horizon);
    CHECK(bh::trace_null(s, ray_with_impact_parameter(s, -1000.0, 50.0), opt).why ==
          Termination::Escaped);
}

TEST_CASE("trace_null: a ray hitting r = 0 ends in StepUnderflow") {
    // Inside the horizon, aimed at the singularity, with the horizon check switched off
    // (horizon_eps = -1 puts the capture radius at 0). The metric blows up at r = 0, so no step
    // size can pass; the loop must notice instead of spinning until max_steps.
    const SchwarzschildKS s(kM);
    TraceOptions opt;
    opt.horizon_eps = -1.0;
    opt.max_steps = 100000;
    PhaseSpaceState<Real> z0{};
    z0.x = {{0.0, 1.0, 0.0, 0.0}};
    // Radially ingoing null covector in Kerr-Schild: p = -(1, x/r, y/r, z/r) is l_mu, null for g.
    z0.p = {{-1.0, -1.0, 0.0, 0.0}};
    REQUIRE(std::abs(bh::hamiltonian(s, z0)) < 1e-14);
    const auto res = bh::trace_null(s, z0, opt);
    CHECK(res.why == Termination::StepUnderflow);
}

TEST_CASE("trace_null: a ray starting beyond r_escape and heading inward is traced through") {
    const Minkowski s;
    TraceOptions opt;
    opt.r_escape = 1000.0;
    const PhaseSpaceState<Real> z0{{{0.0, -1500.0, 3.0, 0.0}}, {{-1.0, 1.0, 0.0, 0.0}}};
    const auto res = bh::trace_null(s, z0, opt);
    CHECK(res.why == Termination::Escaped);
    CHECK(res.steps > 0);
    CHECK(res.final_state.x[1] > 0.0); // passed through the middle and left on the far side
}

TEST_CASE("trace_null: an escaping ray stops on r_escape, not at the end of the last step") {
    // Straight line in flat space: the Hermite interpolant is exact and so is the Dormand-Prince
    // step, so the crossing is located to bisection resolution. h grows by 10x per step here, so
    // the last step overshoots r_escape by a lot unless the crossing is refined.
    const Minkowski flat;
    TraceOptions opt;
    opt.r_escape = 100.0;
    const PhaseSpaceState<Real> z0{{{0.0, -20.0, 5.0, 3.0}}, {{-1.0, 0.6, 0.0, 0.8}}};
    const auto res = bh::trace_null(flat, z0, opt);
    REQUIRE(res.why == Termination::Escaped);
    CHECK(flat.radius(res.final_state.x) == doctest::Approx(opt.r_escape).epsilon(1e-12));

    // Curved spacetime: the cubic only has to locate the crossing, and the final state comes from
    // an actual Dormand-Prince step, so it lands on r_escape to far better than the tolerance.
    const SchwarzschildKS s(kM);
    opt.r_escape = 2000.0;
    for (const Real b : {6.0, 10.0, 30.0}) {
        CAPTURE(b);
        const auto z = ray_with_impact_parameter(s, -1000.0, b);
        const auto sres = bh::trace_null(s, z, opt);
        REQUIRE(sres.why == Termination::Escaped);
        CHECK(s.radius(sres.final_state.x) == doctest::Approx(opt.r_escape).epsilon(1e-6));
        CHECK(std::abs(bh::hamiltonian(s, sres.final_state)) < 1e-9);
    }
}
