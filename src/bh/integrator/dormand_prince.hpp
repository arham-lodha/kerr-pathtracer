#pragma once

#include <bh/integrator/hamiltonian.hpp>
#include <bh/integrator/ode_space.hpp>
#include <bh/math/dual.hpp>
#include <stdexcept>

namespace bh {

enum class Termination { Horizon, Escaped, MaxSteps, StepUnderflow };

struct TraceOptions {
    Real rtol = 1e-10;
    Real atol = 1e-12;
    Real r_escape = 1e3;
    Real horizon_eps = 1e-6;
    int max_steps = 1e6;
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
DP5Step<State, Tangent> dopri5_step([[maybe_unused]] F&& f, [[maybe_unused]] const State& y,
                                    [[maybe_unused]] const Tangent& k1, [[maybe_unused]] Real h) {
    // TODO: the Dormand-Prince tableau and the seven stages. Only ODESpace operations are
    // available on State and Tangent: State + Tangent, Tangent + Tangent, Real * Tangent. So
    // build each stage's argument as `y + (sum of Real * k_i)`, and the 5th-order solution and
    // the error estimate as sums of Real * k_i as well.
    // Remove [[maybe_unused]] from the parameters as you use them.
    throw std::logic_error("dopri5_step: not implemented yet");
}

/// Trace a null geodesic from `initial` until it hits the horizon, escapes, or runs out of steps
/// or step size. A template over the spacetime, defined here, so it works for any SpacetimeAD
/// without a list of instantiations to maintain.
template <SpacetimeAD S>
TraceResult trace_null([[maybe_unused]] const S& spacetime,
                       [[maybe_unused]] PhaseSpaceState<Real>& initial,
                       [[maybe_unused]] TraceOptions& options) {
    // TODO: the integration loop. Roughly:
    //
    //   const auto rhs = [&spacetime](const PhaseSpaceState<Real>& z) {
    //       return geodesic_rhs(spacetime, z);
    //   };
    //
    //   1. Initial step size h, and k1 = rhs(y).
    //   2. Each iteration, up to options.max_steps:
    //        - Termination checks, from spacetime.radius(x):
    //            r < spacetime.horizon_radius() * (1 + options.horizon_eps) -> Horizon
    //            r > options.r_escape                                       -> Escaped
    //        - s = dopri5_step(rhs, y, k1, h)
    //        - norm = error_norm(y, s.y, s.error, options.rtol, options.atol)
    //        - norm <= 1: accept (y = s.y, k1 = s.kfinal, steps++); otherwise reject (rejected++).
    //        - New h from norm (order 5, so norm^(-1/5)), with a safety factor and a clamp on the
    //          growth/shrink per step. h below a floor -> Termination::StepUnderflow.
    //   3. Out of steps -> Termination::MaxSteps.
    //   4. Fill in TraceResult: why, final_state (initial is passed by reference: update it or
    //      copy it, your call), steps, rejected.
    //
    // Remove [[maybe_unused]] from the parameters as you use them.
    throw std::logic_error("trace_null: not implemented yet");
}
} // namespace bh
