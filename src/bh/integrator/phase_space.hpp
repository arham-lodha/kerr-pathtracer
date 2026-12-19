#pragma once

#include "bh/config.hpp"
#include <algorithm>
#include <array>
#include <bh/integrator/ode_space.hpp>
#include <bh/math/dual.hpp>
#include <bh/spacetime/spacetime.hpp>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <type_traits>

namespace bh {

template <class T> struct PhaseSpaceState {
    Point4<T> x{}; ///< position in the spacetime's chart
    Covec4<T> p{}; ///< canonical momentum (covector)
};

template <class T> struct PhaseSpaceTangent {
    Vec4<T> dx{};   ///< dx^μ/dλ = ∂H/∂p_μ
    Covec4<T> dp{}; ///< dp_μ/dλ = -∂H/∂x^μ
};

// ---------------------------------------------------------------------------
// ODESpace operations
// ---------------------------------------------------------------------------
// Index placement is consistent by construction: x^μ and dx^μ both have an upper index, p_μ and
// dp_μ both a lower one. operator[] hides the Point4/Vec4/Covec4 tags, so the compiler cannot
// catch a mixed-up pair in these loops; keep each line's two sides matching.

/// Move a state along a tangent vector: (x^μ, p_μ) + (dx^μ, dp_μ) = (x^μ + dx^μ, p_μ + dp_μ).
template <class T>
constexpr PhaseSpaceState<T> operator+(const PhaseSpaceState<T>& y, const PhaseSpaceTangent<T>& u) {
    PhaseSpaceState<T> result{};
    for (std::size_t mu = 0; mu < 4; ++mu) {
        result.x[mu] = y.x[mu] + u.dx[mu];
        result.p[mu] = y.p[mu] + u.dp[mu];
    }
    return result;
}

template <class T>
constexpr PhaseSpaceTangent<T> operator-(const PhaseSpaceState<T>& y, const PhaseSpaceState<T>& u) {

    PhaseSpaceTangent<T> result{};

    for (std::size_t mu = 0; mu < 4; ++mu) {
        result.dx[mu] = y.x[mu] - u.x[mu];
        result.dp[mu] = y.p[mu] - u.p[mu];
    }
    return result;
}

/// Add two tangent vectors (sum the RK stage slopes).
template <class T>
constexpr PhaseSpaceTangent<T> operator+(const PhaseSpaceTangent<T>& u,
                                         const PhaseSpaceTangent<T>& v) {
    PhaseSpaceTangent<T> result{};
    for (std::size_t mu = 0; mu < 4; ++mu) {
        result.dx[mu] = u.dx[mu] + v.dx[mu];
        result.dp[mu] = u.dp[mu] + v.dp[mu];
    }
    return result;
}

/// Scale a tangent vector (h * k, tableau coefficient * k). T is deduced from the tangent only,
/// so a plain Real works for T = Real and converts implicitly for an outer Dual / Jet layer.
template <class T>
constexpr PhaseSpaceTangent<T> operator*(const std::type_identity_t<T>& s,
                                         const PhaseSpaceTangent<T>& u) {
    PhaseSpaceTangent<T> result{};
    for (std::size_t mu = 0; mu < 4; ++mu) {
        result.dx[mu] = s * u.dx[mu];
        result.dp[mu] = s * u.dp[mu];
    }
    return result;
}

using Flat8 = std::array<Real, 8>;
inline constexpr Flat8 flattenState(const PhaseSpaceState<Real>& state) {
    return {state.x[0], state.x[1], state.x[2], state.x[3],
            state.p[0], state.p[1], state.p[2], state.p[3]};
}

inline constexpr Flat8 flattenTangent(const PhaseSpaceTangent<Real>& tangent) {
    return {tangent.dx[0], tangent.dx[1], tangent.dx[2], tangent.dx[3],
            tangent.dp[0], tangent.dp[1], tangent.dp[2], tangent.dp[3]};
}

inline constexpr Flat8 tolerance_scale(const Flat8& y0, const Flat8& y1, Real rtol, Real atol) {
    Flat8 result{};

    for (size_t i = 0; i < 8; i++) {
        result[i] = atol + rtol * std::max(std::abs(y0[i]), std::abs(y1[i]));
    }

    return result;
}
inline Real scaled_rms(const Flat8& v, const Flat8& scale) {
    Real sum = Real{0};

    for (std::size_t i = 0; i < 8; ++i) {
        const Real ratio = v[i] / scale[i];
        sum += ratio * ratio;
    }

    return std::sqrt(sum / Real{8});
}
/// Scaled RMS norm of an embedded error estimate (Hairer, Norsett & Wanner, "Solving ODEs I",
/// II.4):
///
///   sc_i = atol + rtol * max(|y0_i|, |y1_i|),      norm = sqrt( 1/8 * sum_i (err_i / sc_i)^2 )
///
/// over all eight components (x^μ and p_μ). Each component has its own scale, so positions and
/// momenta of different magnitudes are weighed fairly. A step is acceptable when the norm is <= 1;
/// the new step size follows from norm^(-1/5) for a 5(4) pair. A NaN error gives a NaN norm, which
/// fails `norm <= 1`, so such a step is rejected rather than accepted. Needs atol > 0, otherwise a
/// component that is exactly 0 on both ends divides by zero.

inline Real error_norm(const PhaseSpaceState<Real>& y0, const PhaseSpaceState<Real>& y1,
                       const PhaseSpaceTangent<Real>& err, Real rtol, Real atol) {
    return scaled_rms(flattenTangent(err),
                      tolerance_scale(flattenState(y0), flattenState(y1), rtol, atol));
};

template <class T> class PhaseSpace {
    explicit PhaseSpace() {}
};

static_assert(ODESpace<PhaseSpaceState<Real>, PhaseSpaceTangent<Real>>,
              "PhaseSpaceState and PhaseSpaceTangent do not satisfy the ODESpace concept");
// The outer AD layer (differentiating the flow itself) must work too.
static_assert(ODESpace<PhaseSpaceState<Dual<Real>>, PhaseSpaceTangent<Dual<Real>>>,
              "PhaseSpaceState<Dual> and PhaseSpaceTangent<Dual> do not satisfy ODESpace");

} // namespace bh
