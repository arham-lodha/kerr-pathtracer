#pragma once

#include <bh/config.hpp>
#include <concepts>
#include <type_traits>

namespace bh {

// What an RK step needs: States are points on (T^* M) and move along tangent vectors in the tangent
// space (T_{(x,p)} T^* M). Tangent vectors are linear, so they can be added and scaled by a Real.
// States can be moved along tangent vectors, producing new states.
template <class State, class Tangent>
concept ODESpace = requires(const State& y, const Tangent& u, const Tangent& v, const Real& r) {
    { y + u } -> std::same_as<State>;   // Move a state along a tangent vector
    { u + v } -> std::same_as<Tangent>; // Add two tangent vectors
    { r * u } -> std::same_as<Tangent>; // Scale a tangent vector by a Real
};

// Autonomous ODEs are of the form dy/dλ = f(y), where y is a state and f(y) is a tangent vector.
// F (state -> tangent) must be invocable with a const State& and return a Tangent, and State and
// Tangent must themselves form an ODESpace.
template <class F, class State, class Tangent>
concept AutonomousODE = std::invocable<F, const State&> && ODESpace<State, Tangent> &&
                        std::same_as<std::invoke_result_t<F, const State&>, Tangent>;

} // namespace bh
