#pragma once

#include "bh/math/dual_n.hpp"
#include <bh/integrator/phase_space.hpp>
#include <cstddef>

// The Hamiltonian Equations of Motion for a particle in a spacetime can be expressed in terms of
// the Hamiltonian H(x, p) = 1/2 g^{μν}(x) p_μ p_ν, where x is the position in spacetime and p is
// the canonical momentum.
namespace bh {
template <SpacetimeAD S, class T> T hamiltonian(const S& s, const PhaseSpaceState<T>& z) {
    return T(0.5) * contract(z.p, raise(s.inverse_metric(z.x), z.p));
}

// T is the caller's scalar: Real, or an outer Dual / Jet if the flow itself is being
// differentiated. The ∂_α g^{μν} are taken one AD layer below T, with DualN<T, 4>: one evaluation
// of g^{μν} carries all four tangents, and since its value part IS g^{μν}, dx comes from the same
// evaluation.
template <SpacetimeAD S, class T>
PhaseSpaceTangent<T> geodesic_rhs(const S& s, const PhaseSpaceState<T>& z) {
    PhaseSpaceTangent<T> dz{};

    Point4<DualN<T, 4>> x_dual;
    for (std::size_t alpha = 0; alpha < 4; ++alpha) {
        x_dual[alpha] = DualN<T, 4>::variable(z.x[alpha], alpha); // x^α, with ∂x^α/∂x^α = 1
    }
    const InverseMetricComponents<DualN<T, 4>> g_inv_dual = s.inverse_metric(x_dual);

    // dx^μ/dλ = ∂H/∂p_μ = g^{μν} p_ν
    InverseMetricComponents<T> g_inv{};
    for (std::size_t mu = 0; mu < 4; ++mu) {
        for (std::size_t nu = 0; nu < 4; ++nu) {
            g_inv(mu, nu) = g_inv_dual(mu, nu).value;
        }
    }
    dz.dx = raise(g_inv, z.p);

    // dp_α/dλ = -∂H/∂x^α = -1/2 (∂_α g^{μν}) p_μ p_ν
    for (std::size_t alpha = 0; alpha < 4; ++alpha) {
        T sum{};
        for (std::size_t mu = 0; mu < 4; ++mu) {
            for (std::size_t nu = 0; nu < 4; ++nu) {
                sum += g_inv_dual(mu, nu).grad[alpha] * z.p[mu] * z.p[nu];
            }
        }
        dz.dp[alpha] = T(-0.5) * sum;
    }

    return dz;
}

} // namespace bh
