#import "../preamble.typ": *

= Numerics and testing

== Automatic differentiation
The code is in #src("src/bh/math/dual.hpp") and #src("src/bh/math/jets.hpp"). Each is a *scalar*: it goes inside `Point4<T>`, `InverseMetricComponents<T>` and so on exactly where `Real` does, so a metric written once as a template on `T` can be evaluated for its value or its derivatives.

=== Dual numbers
$ (RR[epsilon]) / ((epsilon^2)) $ is the $RR$-algebra of dual numbers. Evaluating at $f$ at $x + epsilon$ gives $ f(x + epsilon) = f(x) + f prime(x) epsilon + O(epsilon^2)= f(x) + f prime (x) epsilon, $ so the derivative reads off the infinitesimal mart. The product rule falls out of the algebra, so $ (a_0 + a_1 epsilon )(b_0 + b_1 epsilon) = a_0 a_1 + (a_0 b_1 + a_1 b_0)epsilon. $ For division,
$ (a_0 + a_1 epsilon) / (b_0 + b_1 epsilon) & = ((a_0 + a_1 epsilon)(b_0 - b_1 epsilon)) / (b_0^2) \
                                          & = a_0/b_0 + (a_1 b_0 - a_0 b_1) / (b_0^2) epsilon. $ Let $q = (a_0) / (b_0)$. Thus $ (a_0 + a_1 epsilon) / (b_0 + b_1 epsilon) & = q + (1/b_0(a_1 b_0 - a_0 b_1)) / (b_0) epsilon \
                                          & = q + (a_1 - q b_1) / (b_0) epsilon. $ By using $q$, we don't risk any bad numerical instabilities that come from either squaring $b_0$ or dividing by the square of $b_0$. Elementary functions can apply the chain rule $ f(a_0 + a_1 epsilon) = f(a_0) + f prime (a_0) a_1 epsilon $

=== Jets
`Jet<T, K>` is a truncated Taylor series, an element of the ring $RR[epsilon] \/ (epsilon^(K+1))$. Its coefficients are $a_n = f^((n))(x_0) \/ n!$, products are Cauchy products, and the elementary functions follow from the ordinary differential equation each one satisfies. For $e = exp(a)$ we have $e' = a' e$, hence $n e_n = sum_(k=1)^n k a_k e_(n-k)$; $sin$/$cos$ and $sinh$/$cosh$ are computed together the same way, and $tanh$ uses $t' = a'(1 - t^2)$ (not $sinh \/ cosh$, which overflows to $infinity \/ infinity$ for large arguments).

Jets nest. `Jet<Jet<Real, 1>, 1>` seeded with $x$ in the outer level and $y$ in the inner one gives $partial_x partial_y f$ from a single evaluation, which is how second derivatives of the Hamiltonian are obtained.

=== Gradients
One `Dual` pass gives one partial derivative, so $partial_alpha g^(mu nu)$ is four passes, one per coordinate (seed one with `variable`, the rest with `constant`). This looks like it repeats every $sin$, $cos$ and $sqrt$ of the value part four times, but the passes are independent copies of the same code on the same $x$; once the compiler inlines them it sees the identical value computations and does them once. A hand-written multi-direction dual (a value plus a gradient array) was tried and measured slower, because its per-component loops and per-direction divisions optimise worse than four inlined scalar passes. So the gradient is four `Dual` passes.

=== What a metric may call
Generic code must call functions unqualified after a `using` declaration (`using std::sin; sin(x)`), so that `std::sin` is used for `Real` and the `bh` overload is found through argument-dependent lookup for `Dual` and `Jet`. Both types provide: `+ - * /`, the ordering operators (on the value; NaN makes every comparison false), `sin cos tan asin acos atan atan2 sinh cosh tanh exp log log10 sqrt cbrt abs fabs`, `pow`, `hypot`, `fmod`, `copysign`, `fmin fmax` (and `std::min`/`std::max` work), the piecewise-constant `floor ceil trunc round` (derivative 0), and the predicates `isnan isinf isfinite signbit`.

Two-argument functions (`atan2`, `hypot`, `pow`, `fmod`, `copysign`, `fmin`, `fmax`) accept a plain constant on either side, `atan2(y, 1.0)`; it counts as having derivative 0. `pow(a, b)` with both variable is $a^b (b' log a + b a' \/ a)$ and needs $a > 0$, but an exponent that is a constant (`b' == 0`) is sent to the real-exponent version, which is also valid for negative bases and at 0. `isnan`, `isinf` and `isfinite` inspect the derivative parts as well as the value, because a finite value with an infinite derivative (`sqrt` at 0) is the failure they exist to catch.

Two things silently lose derivatives and are not compile errors: reading `.value` into a `Real` and continuing with that, and branching on a comparison (the same branch is taken for the value and the derivative, which is wrong exactly at a kink).

=== Domain edges
The derivative formulas divide by something that vanishes at the edge of a function's domain, so there the derivative is $plus.minus infinity$ or NaN while the value is still correct: `sqrt` and `log` at $0$, `asin`/`acos` at $plus.minus 1$, `atan2` at the origin, `pow(x, r)` at $x = 0$ for $r < 1$. A metric that takes the square root of something proportional to $sin^2 theta$ meets this on the polar axis.

=== Testing AD
Each derivative is checked against independent references: closed forms, identities that must hold to every order ($sin^2 + cos^2 = 1$, $exp(log x) = x$), and central finite differences, which limit those checks to about $10^(-7)$. Where two implementations are meant to do identical arithmetic (`Jet<T, 1>` against `Dual`) the tests demand bit-for-bit equality, which is meaningful because the build uses `-ffp-contract=off`.
