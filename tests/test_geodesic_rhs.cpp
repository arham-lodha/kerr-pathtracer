// Tests for Hamilton's equations for null geodesics (stage 1 of the integrator).
//
//   H(x, p)   = 1/2 g^{mn}(x) p_m p_n
//   dx^m/dl   =  dH/dp_m = g^{mn} p_n
//   dp_a/dl   = -dH/dx^a = -1/2 (d_a g^{mn}) p_m p_n
//
// Expected API (src/bh/integrator/hamiltonian.hpp; rename freely and adjust here):
//
//   template <class T> struct PhaseState      { Point4<T> x; Covec4<T> p; };
//   template <class T> struct PhaseDerivative { Vec4<T> dx; Covec4<T> dp; };
//   template <SpacetimeAD S> Real hamiltonian(const S&, const PhaseState<Real>&);
//   template <SpacetimeAD S> PhaseDerivative<Real> geodesic_rhs(const S&, const PhaseState<Real>&);
//
// What is checked:
//   * Minkowski: H = 1/2(-p_t^2 + |p|^2), dx = eta p, dp = 0 exactly.
//   * Both derivatives against central finite differences of H (independent of the AD path).
//   * Symmetries of Schwarzschild in Kerr-Schild coordinates, which show up as exact or
//     rounding-level zeros: d_t g^{mn} = 0  =>  dp_t = 0 exactly;  rotation about z is a Killing
//     field  =>  d/dl (x p_y - y p_x) = 0;  reflection z -> -z  =>  a ray in the equatorial plane
//     stays there.
//
// NOT YET IN THE BUILD: add test_geodesic_rhs.cpp to tests/CMakeLists.txt once hamiltonian.hpp
// exists.
#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <cstddef>

#include "bh/integrator/hamiltonian.hpp"
#include "bh/spacetime/minkowski.hpp"
#include "bh/spacetime/schwarzschild_ks.hpp"

namespace {

using bh::Covec4;
using bh::Minkowski;
using bh::PhaseState;
using bh::Point4;
using bh::Real;
using bh::SchwarzschildKS;
using std::size_t;

constexpr Real kM = 1.0; // horizon at r = 2

// States outside the horizon, one inside (r = sqrt(3)), with assorted momenta. They are not
// necessarily null: the equations of motion hold for any H, and the derivative checks are
// sharper when H != 0.
const std::array<PhaseState<Real>, 5> kStates = {{
    {{{0.0, 6.0, 0.0, 0.0}}, {{-1.0, -0.8, 0.3, 0.0}}},
    {{{0.0, 3.0, 4.0, 0.0}}, {{-1.0, 0.2, -0.9, 0.1}}},
    {{{1.0, -2.0, 3.0, 6.0}}, {{-2.0, 0.5, 0.5, -1.5}}},
    {{{-4.0, 10.0, -6.0, 3.3}}, {{-0.7, -0.1, 0.4, 0.6}}},
    {{{0.0, 1.0, 1.0, 1.0}}, {{-1.0, 0.3, -0.2, 0.7}}},
}};

// Central difference of H along one phase-space coordinate. Step h = 1e-6 gives an error of
// O(h^2 * H''') + O(eps * H / h) ~ 1e-10 for these states, so a 1e-7 tolerance has a big margin.
constexpr Real kFdStep = 1e-6;
constexpr Real kFdTol = 1e-7;

template <class S> Real dH_dx(const S& s, PhaseState<Real> st, size_t a) {
    const Real x0 = st.x[a];
    st.x[a] = x0 + kFdStep;
    const Real hp = bh::hamiltonian(s, st);
    st.x[a] = x0 - kFdStep;
    const Real hm = bh::hamiltonian(s, st);
    return (hp - hm) / (2.0 * kFdStep);
}

template <class S> Real dH_dp(const S& s, PhaseState<Real> st, size_t m) {
    const Real p0 = st.p[m];
    st.p[m] = p0 + kFdStep;
    const Real hp = bh::hamiltonian(s, st);
    st.p[m] = p0 - kFdStep;
    const Real hm = bh::hamiltonian(s, st);
    return (hp - hm) / (2.0 * kFdStep);
}

} // namespace

TEST_CASE("geodesic_rhs: Minkowski is free motion") {
    const Minkowski s;
    for (const auto& st : kStates) {
        const auto& p = st.p;
        CHECK(bh::hamiltonian(s, st) ==
              doctest::Approx(0.5 * (-p[0] * p[0] + p[1] * p[1] + p[2] * p[2] + p[3] * p[3])));

        const auto d = bh::geodesic_rhs(s, st);
        CHECK(d.dx[0] == -p[0]); // raising with eta flips the sign of the time component
        CHECK(d.dx[1] == p[1]);
        CHECK(d.dx[2] == p[2]);
        CHECK(d.dx[3] == p[3]);
        for (size_t a = 0; a < 4; ++a) {
            CHECK(d.dp[a] == 0.0); // exactly: AD of a constant metric has zero derivative part
        }
    }
}

TEST_CASE("geodesic_rhs: dx/dl = raise(g^-1, p) in Schwarzschild") {
    const SchwarzschildKS s(kM);
    for (const auto& st : kStates) {
        const auto d = bh::geodesic_rhs(s, st);
        const auto v = bh::raise(s.inverse_metric(st.x), st.p);
        for (size_t m = 0; m < 4; ++m) {
            CHECK(d.dx[m] == doctest::Approx(v[m]).epsilon(1e-14));
        }
    }
}

TEST_CASE("geodesic_rhs: matches finite differences of H in Schwarzschild") {
    const SchwarzschildKS s(kM);
    for (const auto& st : kStates) {
        const auto d = bh::geodesic_rhs(s, st);
        for (size_t a = 0; a < 4; ++a) {
            CAPTURE(a);
            CHECK(d.dx[a] == doctest::Approx(dH_dp(s, st, a)).epsilon(kFdTol).scale(1.0));
            CHECK(d.dp[a] == doctest::Approx(-dH_dx(s, st, a)).epsilon(kFdTol).scale(1.0));
        }
    }
}

TEST_CASE("geodesic_rhs: dp_t is exactly zero (metric independent of t)") {
    const SchwarzschildKS s(kM);
    for (const auto& st : kStates) {
        CHECK(bh::geodesic_rhs(s, st).dp[0] == 0.0);
    }
}

TEST_CASE("geodesic_rhs: L_z = x p_y - y p_x is conserved (rotation about z is Killing)") {
    // dL_z/dl = dx/dl p_y + x dp_y/dl - dy/dl p_x - y dp_x/dl
    const SchwarzschildKS s(kM);
    for (const auto& st : kStates) {
        const auto d = bh::geodesic_rhs(s, st);
        const Real dLz = d.dx[1] * st.p[2] + st.x[1] * d.dp[2] - d.dx[2] * st.p[1] -
                         st.x[2] * d.dp[1];
        const Real scale = std::abs(d.dx[1] * st.p[2]) + std::abs(st.x[1] * d.dp[2]) +
                           std::abs(d.dx[2] * st.p[1]) + std::abs(st.x[2] * d.dp[1]);
        CHECK(std::abs(dLz) <= 1e-14 * scale + 1e-300);
    }
}

TEST_CASE("geodesic_rhs: equatorial rays stay equatorial") {
    const SchwarzschildKS s(kM);
    const PhaseState<Real> st{{{0.0, 5.0, -2.0, 0.0}}, {{-1.0, -0.4, 0.8, 0.0}}};
    const auto d = bh::geodesic_rhs(s, st);
    CHECK(d.dx[3] == 0.0);
    CHECK(d.dp[3] == 0.0);
}
