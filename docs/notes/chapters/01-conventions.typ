#import "../preamble.typ": *

= Conventions
// DRAFT written by Claude as a starting point. Rewrite freely.

Throughout these notes:
- the metric signature is $(-,+,+,+)$;
- we use geometric units $G = c = 1$, and usually also set the black-hole mass $M = 1$;
- Greek indices $mu, nu, alpha, dots$ run over $0, 1, 2, 3$, with $0$ the time coordinate;
- repeated upper and lower indices are summed (Einstein convention).

== Lorentzian manifolds <sec-lorentzian>

General relativity models spacetime as a four-dimensional Lorentzian manifold $(M, g)$. This section collects the minimum needed to read the rest of the notes; see @carroll2004[ch. 2--3] for a proper treatment.

=== Manifolds, Charts and Tangent Spaces
For basics of smooth manifold theory, refer to Bott and Tu. Importantly, a vector is an element of $T_p M$ and a covector is an element of $T_p^* M$. A chart provides a coordinate basis ${partial_mu}_(mu = 0)^3$ for $T_p M$, so a tangent vector $v$ expands as $v = v^mu partial_mu = sum_(mu = 0)^3 v^mu partial_mu$ with contravariant (upper-index) components $v^mu$. In the local chart, the dual space $T_p^* M$ has the dual basis ${d x^mu}_(mu = 0)^3$, so a covector expands as $alpha = alpha_mu d x^mu$ with covariant (lower-index) components $alpha_mu$. There is a natural pairing between $T_p^* M times T_p M$ and $RR$:
$ (alpha, v) |-> alpha(v) = alpha_mu v^mu = sum_(mu = 0)^3 alpha_mu v^mu. $

In the code, `Vec4` holds $v^mu$, `Covec4` holds $alpha_mu$, and `contract` computes this pairing.

=== The metric
A metric $g_p$ is a symmetric, non-degenerate bilinear form on $T_p M$ that varies smoothly across $M$ (a smooth section of the symmetric square of the cotangent bundle, $S^2 T^* M$). In a local chart, it is specified by $16$ real numbers ($10$ independent components by symmetry) given by evaluating $g_p$ on pairs of coordinate basis vectors ${partial_mu}_(mu = 0)^3 times {partial_nu}_(nu = 0)^3$:
$ g_(mu nu)(x) = g_p (partial_mu, partial_nu). $
The inner product of two tangent vectors $u, v in T_p M$ is $g_p
(u, v) = g_(mu nu) u^mu v^nu$. Non-degeneracy means the matrix $g_(mu nu)$ is invertible. Its inverse $g^(mu nu)$, defined by $g^(mu alpha) g_(alpha nu) = delta^mu_nu$, lets us convert between vectors and covectors:
$ v_mu = g_(mu nu) v^nu, quad alpha^mu = g^(mu nu) alpha_nu. $
In the code, `lower` computes $v_mu = g_(mu nu) v^nu$ (`Vec4` to `Covec4`) and `raise` computes $v^mu = g^(mu nu) k_nu$ (`Covec4` to `Vec4`).

=== What makes it Lorentzian
A metric is Lorentzian if at every point one can choose a basis of $T_p M$ in which
$ g = eta = "diag"(-1, 1, 1, 1). $
This is the only difference from the Riemannian (all-positive) case, but it changes everything: $g(v, v)$ can be negative, zero or positive. A vector $v$ is called
- timelike if $g(v, v) < 0$ (the 4-velocity of a massive observer),
- null if $g(v, v) = 0$ (the tangent to a light ray),
- spacelike if $g(v, v) > 0$.

The null vectors at $p$ form the light cone, which separates directions a signal could travel from those it could not. Flat Minkowski space is $RR^4$ with $g_(mu nu) = eta_(mu nu)$ everywhere; a general Lorentzian manifold looks like Minkowski space at each single point, but the light cones tilt and narrow from point to point. That tilting is gravity, and it is what bends the light rays this renderer traces.

=== Light rays
Light travels along null geodesics: curves whose tangent $k^mu$ satisfies $g(k, k) = 0$ and which are "as straight as possible" in the curved geometry. How we compute them is the subject of the Geodesics chapter.

== Hamiltonian Formulation of Geodesics<sec-hamiltonian>

On a Lorentzian manifold $(M, g)$, the Hamiltonian formulation of geodesics rewrites the geodesic equations as a system of (generally nonlinear) first-order differential equations on $T^* M$ (the phase space of positions and momenta). Let $x^mu : (-1, 1) -> M$ (in local coordinates) be a curve with parameter $lambda$, which lifts to a trajectory $lambda -> (x^mu (lambda), p_nu (lambda))$ in $T^* M$. Let $H : T^* M -> RR$, where
$ H(x, p) = 1/2 g^(mu nu)(x) p_mu p_nu, $
be the geodesic Hamiltonian. Deriving this from the action gives:
$
  (dif x^mu)/(dif lambda) & = (partial H)/(partial p_mu) = g^(mu nu) p_nu, \
  (dif p_mu)/(dif lambda) & = -(partial H)/(partial x^mu) = -1/2 (partial g^(alpha beta))/(partial x^mu) p_alpha p_beta.
$
For reference, see the #link("https://en.wikipedia.org/wiki/Hamiltonian_mechanics#From_Euler%E2%80%93Lagrange_equation_to_Hamilton's_equations")[Wikipedia article on Hamiltonian mechanics]. The first equation simply raises the momentum index using the inverse metric ($p^mu = g^(mu nu) p_nu$), which is just `raise` in #link("https://github.com/arham-lodha/kerr-pathtracer/blob/main/src/bh/spacetime/spacetime.hpp", [`src/bh/spacetime/spacetime.hpp`]).
