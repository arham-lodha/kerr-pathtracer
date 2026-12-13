#import "../preamble.typ": *

= Spacetime
// Code: src/bh/spacetime/spacetime.hpp. Link it with #src("...").

== What a `Spacetime` is
// A Lorentzian manifold (M, g) vs. "the metric written in one chart".
// Why metric and inverse metric depend on position only.
// Ray state as a point of T*M, H = 1/2 g^{μν} p_μ p_ν (forward ref to Geodesics).

== Index-aware types
// Point4 vs Vec4 vs Covec4 and why they are distinct types.
// MetricComponents (g_{μν}) and InverseMetricComponents (g^{μν}).
// raise, lower, contract: write each as an index equation.

== Charts
// The Chart enum: Minkowski Cartesian, Kerr–Schild Cartesian, Boyer–Lindquist.
// to_cartesian / from_cartesian, and why Kerr–Schild Cartesian is the common frame.

== The `Spacetime` concept
// Table of the required members and what each means.
// What is deliberately left out, and why it lives in generic code instead.

=== Derivatives of the inverse metric
// Templating on the scalar type; forward-mode AD with bh::Dual (still TODO).

== Optional capabilities
=== Conserved quantities
// E, L_z (Killing vectors), Carter constant Q (Killing tensor). Use as diagnostics.

=== Observer fields
// Static, ZAMO, circular orbit: four-velocities and where each exists.

=== Jacobians, pushforward and pullback
// How Vec4 and Covec4 components transform between a chart and Cartesian.

== Concrete spacetimes
=== Minkowski
=== Schwarzschild
=== Kerr in Kerr–Schild coordinates
=== Kerr in Boyer–Lindquist coordinates
// For each: line element, horizon r_+, radius(x), chart maps, known checks.

== Runtime selection
// std::variant over spacetimes, one std::visit at the top of the render.

== Open questions
