#pragma once
#include "bh/config.hpp"
#include "bh/integrator/phase_space.hpp"
#include "bh/spacetime/spacetime.hpp"
#include <algorithm>
#include <bh/integrator/hamiltonian.hpp>
#include <bh/integrator/ode_space.hpp>
#include <bh/math/dual.hpp>
#include <cmath>
#include <cstddef>

namespace bh {

enum class Termination { Horizon, Escaped, MaxSteps, StepUnderflow };

struct TraceOptions {
    Real rtol = 1e-10;
    Real atol = 1e-12;
    Real r_escape = 1e3;
    Real horizon_eps = 1e-6;
    int max_steps = 1'000'000;
};

struct TraceResult {
    Termination why;
    PhaseSpaceState<Real> final_state;
    int steps, rejected;
};

template <class State, class Tangent>
    requires ODESpace<State, Tangent>
struct DP5Step {
    State y;        // fifth order solution at lambda + h
    Tangent error;  // estimate of the local truncation error
    Tangent kfinal; // derivative at the end of the step, for FSAL property
};

namespace detail::dopri5 {

// Stage weights a_ij (Dormand-Prince tableau)
inline constexpr Real a21 = Real{1} / Real{5};

inline constexpr Real a31 = Real{3} / Real{40};
inline constexpr Real a32 = Real{9} / Real{40};

inline constexpr Real a41 = Real{44} / Real{45};
inline constexpr Real a42 = -Real{56} / Real{15};
inline constexpr Real a43 = Real{32} / Real{9};

inline constexpr Real a51 = Real{19372} / Real{6561};
inline constexpr Real a52 = -Real{25360} / Real{2187};
inline constexpr Real a53 = Real{64448} / Real{6561};
inline constexpr Real a54 = -Real{212} / Real{729};

inline constexpr Real a61 = Real{9017} / Real{3168};
inline constexpr Real a62 = -Real{355} / Real{33};
inline constexpr Real a63 = Real{46732} / Real{5247};
inline constexpr Real a64 = Real{49} / Real{176};
inline constexpr Real a65 = -Real{5103} / Real{18656};

// 5th-order weights b_i (b_2 = 0, b_7 = 0)
inline constexpr Real b1 = Real{35} / Real{384};
inline constexpr Real b3 = Real{500} / Real{1113};
inline constexpr Real b4 = Real{125} / Real{192};
inline constexpr Real b5 = -Real{2187} / Real{6784};
inline constexpr Real b6 = Real{11} / Real{84};

// Error weights e_i = b_i - b_hat_i (5th minus 4th order; e_2 = 0)
inline constexpr Real e1 = Real{71} / Real{57600};
inline constexpr Real e3 = -Real{71} / Real{16695};
inline constexpr Real e4 = Real{71} / Real{1920};
inline constexpr Real e5 = -Real{17253} / Real{339200};
inline constexpr Real e6 = Real{22} / Real{525};
inline constexpr Real e7 = -Real{1} / Real{40};

} // namespace detail::dopri5

// Doing a Hermite Interpolation between points so to get a accurate position where something
// crossed the boundary
inline PhaseSpaceState<Real> hermite(const PhaseSpaceState<Real>& y0,
                                     const PhaseSpaceTangent<Real>& k0,
                                     const PhaseSpaceState<Real>& y1,
                                     const PhaseSpaceTangent<Real>& k1, Real h, Real theta) {
    const Real t2 = theta * theta;
    const Real t3 = t2 * theta;
    const Real one_m_t = Real{1} - theta;

    const Real h01 = Real{3} * t2 - Real{2} * t3;
    const Real h10 = theta * one_m_t * one_m_t;
    const Real h11 = t3 - t2;

    return y0 + (h01 * (y1 - y0) + h * h10 * k0 + h * h11 * k1);
}

// Bisection: finds a root of phi on [0, 1]. phi(0) and phi(1) must have opposite signs (the caller
// guarantees the bracket). Each iteration halves the bracket, so 50 iterations shrink it to ~1e-15,
// below the double-precision spacing near 1. Returns the end of the bracket on the same side as
// phi(1).
template <class Phi> Real bisect_interval(Phi&& phi, int iterations = 50) {
    Real low = 0.0, high = 1.0;
    const bool low_negative = phi(low) < Real{0};

    for (int i = 0; i < iterations; i++) {
        const Real mid = low + (high - low) / 2;
        const Real phi_mid = phi(mid);

        if (phi_mid == Real{0}) {
            return mid;
        }

        if ((phi_mid < Real{0}) == low_negative) {
            low = mid;
        } else {
            high = mid;
        }
    }

    return high;
}

/// One Dormand-Prince 5(4) step of the autonomous ODE y' = f(y), from y over a step h.
///
///   f  : state -> tangent (AutonomousODE)
///   y  : the state at lambda
///   k1 : f(y), passed in because FSAL reuses the previous step's last stage
///   h  : step size
///
/// Returns y (5th-order solution at lambda + h), error (embedded 5th - 4th order estimate, a
/// Tangent) and kfinal (f at the new y: the 7th stage, and the next step's k1).
///
/// A template, so the definition has to be visible to every caller (the tests call it with their
/// own lambdas): it lives here.
template <class State, class Tangent, AutonomousODE<State, Tangent> F>
    requires ODESpace<State, Tangent>
DP5Step<State, Tangent> dopri5_step(F&& f, const State& y, const Tangent& k1, Real h) {
    using namespace detail::dopri5;

    const Tangent k2 = f(y + (h * a21) * k1);

    const Tangent k3 = f(y + (h * a31) * k1 + (h * a32) * k2);

    const Tangent k4 = f(y + (h * a41) * k1 + (h * a42) * k2 + (h * a43) * k3);

    const Tangent k5 = f(y + (h * a51) * k1 + (h * a52) * k2 + (h * a53) * k3 + (h * a54) * k4);

    const Tangent k6 =
        f(y + (h * a61) * k1 + (h * a62) * k2 + (h * a63) * k3 + (h * a64) * k4 + (h * a65) * k5);

    const State y_next =
        y + (h * b1) * k1 + (h * b3) * k3 + (h * b4) * k4 + (h * b5) * k5 + (h * b6) * k6;

    const Tangent k7 = f(y_next);

    const Tangent err = (h * e1) * k1 + (h * e3) * k3 + (h * e4) * k4 + (h * e5) * k5 +
                        (h * e6) * k6 + (h * e7) * k7;

    return DP5Step<State, Tangent>{
        .y = y_next,
        .error = err,
        .kfinal = k7,
    };
}

/// Starting step size for an adaptive integrator (Hairer, Norsett & Wanner, "Solving ODEs I",
/// II.4, "Starting step size"), from one extra evaluation of f:
///
///   sc_i = atol + rtol |y0_i|
///   d0   = ||y0||, d1 = ||f(y0)||    (scaled RMS norm with sc, as in error_norm)
///   h0   = 0.01 d0 / d1              (1e-6 if either d0 or d1 is below 1e-5)
///   y1   = y0 + h0 f(y0)             (one explicit Euler step)
///   d2   = ||f(y1) - f(y0)|| / h0    (estimate of the second derivative)
///   h1   = (0.01 / max(d1, d2))^(1/5)
///          (max(1e-6, 1e-3 h0) if that max is below 1e-15)
///   h    = min(100 h0, h1)
///
/// k1 is f(y0), passed in because the integration loop needs it anyway (FSAL).
template <class F>
Real initial_step_size(F&& f, const PhaseSpaceState<Real>& y0, const PhaseSpaceTangent<Real>& k1,
                       const TraceOptions& options) {
    const Flat8 y0_flat = flattenState(y0);
    const Flat8 f0_flat = flattenTangent(k1);
    const Flat8 sc = tolerance_scale(y0_flat, y0_flat, options.rtol, options.atol);

    const Real d0 = scaled_rms(y0_flat, sc);
    const Real d1 = scaled_rms(f0_flat, sc);

    // Written as !(>=) so a NaN norm falls back to the small default instead of poisoning h0.
    const Real h0 = !(d0 >= Real{1e-5} && d1 >= Real{1e-5}) ? Real{1e-6} : Real{0.01} * d0 / d1;

    const PhaseSpaceState<Real> y1 = y0 + h0 * k1;
    const Flat8 f1_flat = flattenTangent(f(y1));

    Flat8 df{};
    for (std::size_t i = 0; i < 8; ++i) {
        df[i] = f1_flat[i] - f0_flat[i];
    }
    const Real d2 = scaled_rms(df, sc) / h0;

    const Real d_max = std::max(d1, d2);
    const Real h1 = d_max < Real{1e-15} ? std::max(Real{1e-6}, Real{1e-3} * h0)
                                        : std::pow(Real{0.01} / d_max, Real{1} / Real{5});

    return std::min(Real{100} * h0, h1);
}

/// The ray went from r <= r_escape at y0 to r > r_escape at y1 over one accepted step of size h
/// (k0, k1 are f(y0), f(y1)). Find the fraction theta of the step at which it crossed, by bisecting
/// the radius of the cubic Hermite interpolant, then redo the step from y0 with the Dormand-Prince
/// scheme over theta * h. The interpolant only locates the crossing; the returned state is a real
/// 5th-order step, so it is as accurate as any other point on the ray.
template <SpacetimeAD S, class F>
PhaseSpaceState<Real> step_to_escape_radius(const S& spacetime, F&& rhs,
                                            const PhaseSpaceState<Real>& y0,
                                            const PhaseSpaceTangent<Real>& k0,
                                            const PhaseSpaceState<Real>& y1,
                                            const PhaseSpaceTangent<Real>& k1, Real h,
                                            Real r_escape) {
    const auto phi = [&](Real theta) {
        return spacetime.radius(hermite(y0, k0, y1, k1, h, theta).x) - r_escape;
    };
    const Real theta = bisect_interval(phi);
    return dopri5_step(rhs, y0, k0, theta * h).y;
}

/// Trace a null geodesic from `initial` until it hits the horizon, escapes, or runs out of steps
/// or step size. A template over the spacetime, defined here, so it works for any SpacetimeAD
/// without a list of instantiations to maintain.
template <SpacetimeAD S>
TraceResult trace_null(const S& spacetime, const PhaseSpaceState<Real>& initial,
                       const TraceOptions& options) {
    const auto rhs = [&spacetime](const PhaseSpaceState<Real>& z) {
        return geodesic_rhs(spacetime, z);
    };

    PhaseSpaceState<Real> y = initial;        // position
    PhaseSpaceState<Real> y_old = initial;    // Old position: For boundary checks
    PhaseSpaceTangent<Real> k1 = rhs(y);      // FSAL: reused as k1 after each accept
    PhaseSpaceTangent<Real> tangent_old = k1; // old tangent for boundary checking.
    Real h = initial_step_size(rhs, y, k1, options);
    int steps = 0;
    int rejected = 0;
    bool previous_rejected = false;
    Real lambda = 0.0;
    const Real horizon = spacetime.horizon_radius() * (1 + options.horizon_eps);

    while (steps < options.max_steps) {
        Point4<Dual<Real>> x_dual;

        for (std::size_t i = 0; i < 4; i++) {
            x_dual[i] = Dual<>(y.x[i], k1.dx[i]);
        }

        const Dual<Real> radius = spacetime.radius(x_dual);

        if (radius.value < horizon) {
            // Ray hit the surface of the black hole.
            return TraceResult{Termination::Horizon, y, steps, rejected};
        }

        // Check if the ray escaped: Both radius greater and dot product between ray direction and
        // position positive.
        if (radius.value > options.r_escape && radius.derivative >= 0.0) {
            // Already outside at the start of the ray (or turned around outside r_escape): there is
            // no crossing inside a step to refine. Crossings made during a step are handled right
            // after the step is accepted, below.
            return TraceResult{Termination::Escaped, y, steps, rejected};
        }
        DP5Step<PhaseSpaceState<Real>, PhaseSpaceTangent<Real>> step = dopri5_step(rhs, y, k1, h);
        const Real norm = error_norm(y, step.y, step.error, options.rtol, options.atol);

        Real factor = 0.2;
        if (!std::isnan(norm)) {
            factor = std::min(10.0, std::max(0.2, 0.9 * std::pow(norm, -0.2)));
        }

        if (norm <= 1) {
            const Real h_taken = h;
            y_old = y;
            tangent_old = k1;
            y = step.y;
            k1 = step.kfinal;
            lambda += h;
            steps++;
            // Right after a rejection the controller has just overshot, so don't grow h again
            // (Hairer, Norsett & Wanner II.4): avoids bouncing between reject and accept.
            if (previous_rejected) {
                factor = std::min(factor, 1.0);
            }
            previous_rejected = false;

            // Crossed r_escape outwards during this step: locate the crossing and finish exactly
            // there instead of at the far end of a possibly large step.
            if (spacetime.radius(y_old.x) <= options.r_escape &&
                spacetime.radius(y.x) > options.r_escape) {
                const PhaseSpaceState<Real> crossing = step_to_escape_radius(
                    spacetime, rhs, y_old, tangent_old, y, k1, h_taken, options.r_escape);
                return TraceResult{Termination::Escaped, crossing, steps, rejected};
            }
        } else {
            rejected++;
            previous_rejected = true;
        }

        h *= factor;

        if (std::abs(h) < 1e-14 * std::max(1.0, std::abs(lambda))) {
            return TraceResult{Termination::StepUnderflow, y, steps, rejected};
        }
    }

    return TraceResult{Termination::MaxSteps, y, steps, rejected};
}
} // namespace bh
