#pragma once

#include <bh/integrator/hamiltonian.hpp>
#include <bh/integrator/ode_space.hpp>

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

template <class State, class Tangent, AutonomousODE<State, Tangent> F>
    requires ODESpace<State, Tangent>
DP5Step<State, Tangent> dopri5_step(F&& f, const State& y, const Tangent& k1, Real h);

template <SpacetimeAD S> TraceResult trace_null(const S&, PhaseSpaceState<Real>&, TraceOptions&);
} // namespace bh
