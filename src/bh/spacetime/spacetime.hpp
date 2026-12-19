#pragma once
// The Spacetime interface: what every metric (Minkowski, Schwarzschild, Kerr,
// ...) must provide so that the integrator, camera and scene can work with it
// without knowing which spacetime they are in. See PLAN.md §2.1, §8.1.
//
// Mathematical picture
// --------------------
// A spacetime is a Lorentzian manifold (M, g). The computer can only hold
// coordinates, so a class satisfying `Spacetime` is *the metric written in
// one chart* (U, φ):
//
//   metric(x)          x ∈ φ(U) ⊂ R^4  ↦  g_{μν}(x) = g(∂_μ, ∂_ν)       (0,2)-tensor
//   inverse_metric(x)  x ∈ φ(U) ⊂ R^4  ↦  g^{μν}(x),  g^{μα} g_{αν} = δ^μ_ν (2,0)-tensor
//
// Both depend on position only. A light ray's state is a point of T*M,
// written (x^μ, p_μ) in the chart's canonical coordinates, and the geodesic
// flow is the Hamiltonian flow of H = ½ g^{μν}(x) p_μ p_ν. The integrator
// needs g^{μν} and ∂_α g^{μν}; the derivative is meant to come from
// forward-mode AD by calling a templated inverse_metric<T> with a dual-number
// T (bh::DualN carrying all four directions at once, bh::Dual, bh::Jet; see SpacetimeAD below).
// Conventions: signature (-,+,+,+), G = c = 1, index 0 is the time coordinate.
//
// This file only defines types and the concept. All metric formulas live in
// the concrete spacetime classes (yours to write).

#include <array>
#include <concepts>
#include <cstddef>

#include "bh/config.hpp"
#include "bh/math/dual_n.hpp"
#include "bh/math/jets.hpp"

namespace bh {

// ---------------------------------------------------------------------------
// Index-aware component types
// ---------------------------------------------------------------------------
// Separate types for points, vectors and covectors so that mixing up an
// upper and a lower index is a compile error, not a silent bug. Converting
// between Vec4 and Covec4 must go through the metric (raise/lower).
// Each is templated on the scalar so the same code runs with Real or with
// dual numbers for automatic differentiation.
//
// Two storage templates (4 components, 4x4 components) are distinguished only
// by an empty tag type, so Vec4<T> and Covec4<T> share their code but are
// unrelated types: there is no conversion between different tags.

namespace tag {
struct Point;      ///< coordinates x^μ
struct Vector;     ///< upper index
struct Covector;   ///< lower index
struct LowerLower; ///< both indices down (g_{μν})
struct UpperUpper; ///< both indices up (g^{μν})
} // namespace tag

template <class Tag, class T> struct Components4 {
    std::array<T, 4> c{};
    constexpr T& operator[](std::size_t mu) { return c[mu]; }
    constexpr const T& operator[](std::size_t mu) const { return c[mu]; }
};

template <class Tag, class T> struct Components4x4 {
    std::array<std::array<T, 4>, 4> m{};
    constexpr T& operator()(std::size_t mu, std::size_t nu) { return m[mu][nu]; }
    constexpr const T& operator()(std::size_t mu, std::size_t nu) const { return m[mu][nu]; }
};

/// Coordinates x^μ = φ(p) of a point in the spacetime's chart.
/// Not a vector: adding two points has no meaning in a curved chart.
template <class T = Real> using Point4 = Components4<tag::Point, T>;

/// Tangent vector v = v^μ ∂_μ (upper index), e.g. a ray direction k^μ or an
/// observer's 4-velocity u^μ.
template <class T = Real> using Vec4 = Components4<tag::Vector, T>;

/// Covector α = α_μ dx^μ (lower index), e.g. a ray's momentum p_μ.
template <class T = Real> using Covec4 = Components4<tag::Covector, T>;

/// Components g_{μν} of the metric (both indices down). Symmetric; stored as
/// a full 4x4 for simplicity. Maps Vec4 -> Covec4 (lowering).
template <class T = Real> using MetricComponents = Components4x4<tag::LowerLower, T>;

/// Components g^{μν} of the inverse metric (both indices up). Symmetric.
/// Maps Covec4 -> Vec4 (raising).
template <class T = Real> using InverseMetricComponents = Components4x4<tag::UpperUpper, T>;

// Raise a covector k_μ to a vector v^μ using the inverse metric g^{μν}.
// k_μ -> v^μ = g^{μν} k_ν
template <class T>
constexpr Vec4<T> raise(const InverseMetricComponents<T>& g_inv, const Covec4<T>& k) {
    Vec4<T> v{};
    for (std::size_t mu = 0; mu < 4; ++mu) {
        for (std::size_t nu = 0; nu < 4; ++nu) {
            v[mu] += g_inv(mu, nu) * k[nu];
        }
    }
    return v;
}

// Raise with η^{μν} = diag(-1, 1, 1, 1): only valid in a Cartesian chart (Minkowski / Kerr–Schild).
template <class T> constexpr Vec4<T> raise_minkowski(const Covec4<T>& k) {
    return Vec4<T>{{-k[0], k[1], k[2], k[3]}};
}

template <class T> constexpr Covec4<T> lower_minkowski(const Vec4<T>& v) {
    return Covec4<T>{-v[0], v[1], v[2], v[3]};
}

// Lower a vector v^μ to a covector k_μ using the metric g_{μν}.
// v^μ -> k_μ = g_{μν} v^ν
template <class T> constexpr Covec4<T> lower(const MetricComponents<T>& g, const Vec4<T>& v) {
    Covec4<T> k{};
    for (std::size_t mu = 0; mu < 4; ++mu) {
        for (std::size_t nu = 0; nu < 4; ++nu) {
            k[mu] += g(mu, nu) * v[nu];
        }
    }
    return k;
}

// Contract a covector k_μ with a vector v^μ to get a scalar T (apply covector to vector).
template <class T> constexpr T contract(const Covec4<T>& k, const Vec4<T>& v) {
    // Value-init, not `= 0`: for nested jets (Jet<Jet<Real>>) an int would need two
    // user-defined conversions.
    T result{};
    for (std::size_t mu = 0; mu < 4; ++mu) {
        result += k[mu] * v[mu];
    }
    return result;
}

template <class T> constexpr Point4<T> advance(const Point4<T>& x, const Vec4<T>& v, T dt) {
    Point4<T> result{};
    for (std::size_t mu = 0; mu < 4; ++mu) {
        result[mu] = x[mu] + v[mu] * dt;
    }
    return result;
}

// ---------------------------------------------------------------------------
// Charts
// ---------------------------------------------------------------------------

/// Which chart a spacetime's coordinates are written in. Code outside the
/// spacetime (camera, scene, disk) uses this, plus to_cartesian/from_cartesian,
/// to interpret the four numbers.
enum class Chart {
    MinkowskiCartesian,  ///< (t, x, y, z), flat
    KerrSchildCartesian, ///< (t, x, y, z), ingoing Kerr–Schild
    BoyerLindquist,      ///< (t, r, θ, φ)
};

// ---------------------------------------------------------------------------
// The concept
// ---------------------------------------------------------------------------
//
// Required members of a spacetime S (x is a Point4<Real> in S's chart):
//
//   static constexpr Chart chart;       which chart the coordinates are in
//   Real mass() const;                  M (0 for Minkowski)
//   Real horizon_radius() const;        r_+ (0 if there is no horizon)
//   Real radius(x) const;               BL-like radius r at x, chart-independent
//                                       meaning; used for capture/escape tests
//                                       (a template on the scalar, like metric)
//   MetricComponents<Real>        metric(x) const;
//   InverseMetricComponents<Real> inverse_metric(x) const;
//   Point4<Real> to_cartesian(x) const;   x -> Kerr–Schild Cartesian (the common
//   Point4<Real> from_cartesian(x) const; frame for camera and scene placement)
//
// metric, inverse_metric and radius should be templates on the scalar type
// (template <class T> ... metric(const Point4<T>&) const) so AD can be used.
// `Spacetime` checks only the Real instantiation; `SpacetimeAD` (below) also checks that the
// same functions can be called with DualN and Jet points, which is what the integrator needs.
//
// Deliberately NOT in the concept (generic code built on top of it):
// Hamilton's equations, raising/lowering, the null check, tetrads, redshift,
// the capture test r < r_+(1+ε), Christoffel symbols.
//
// Optional, to add later as separate concepts when needed: conserved
// quantities (E, L_z, Carter Q) for diagnostics; named observer fields
// (static, ZAMO, circular orbit); pushforward of vectors/covectors under
// to_cartesian/from_cartesian.

template <class S>
concept Spacetime = requires(const S& s, const Point4<Real>& x) {
    { S::chart } -> std::convertible_to<Chart>;
    { s.mass() } -> std::same_as<Real>;
    { s.horizon_radius() } -> std::same_as<Real>;
    { s.radius(x) } -> std::same_as<Real>;
    { s.metric(x) } -> std::same_as<MetricComponents<Real>>;
    { s.inverse_metric(x) } -> std::same_as<InverseMetricComponents<Real>>;
    { s.to_cartesian(x) } -> std::same_as<Point4<Real>>;
    { s.from_cartesian(x) } -> std::same_as<Point4<Real>>;
};

/// A Spacetime whose metric and inverse metric can be evaluated with the AD scalars: DualN<Real, 4>
/// (all four d_a g^{mn} from one evaluation, what geodesic_rhs uses) and a second-order Jet (for
/// higher derivatives). A metric that does something only a Real can do (qualified std:: calls, a
/// helper taking Real, ...) satisfies `Spacetime` but not this, and the error then points here
/// instead of deep inside a template. This checks the declared signatures only; whether the body
/// compiles for a given T is found out when it is instantiated (tests/test_autodiff_gradient.cpp
/// and tests/test_dual_n.cpp show how to exercise one).
template <class S>
concept SpacetimeAD = Spacetime<S> && requires(const S& s, const Point4<DualN<Real, 4>>& xd,
                                               const Point4<Jet<Real, 2>>& xj) {
    { s.metric(xd) } -> std::same_as<MetricComponents<DualN<Real, 4>>>;
    { s.inverse_metric(xd) } -> std::same_as<InverseMetricComponents<DualN<Real, 4>>>;
    { s.metric(xj) } -> std::same_as<MetricComponents<Jet<Real, 2>>>;
    { s.inverse_metric(xj) } -> std::same_as<InverseMetricComponents<Jet<Real, 2>>>;
    { s.radius(xd) } -> std::same_as<DualN<Real, 4>>;
    { s.radius(xj) } -> std::same_as<Jet<Real, 2>>;
};

// Kerr–Schild form: g_{μν} = η_{μν} + f l_μ l_ν, g^{μν} = η^{μν} - f l^μ l^ν, l null.
template <class T> struct KSData {
    T f{}; // scalar f(x), the full coefficient of l l: 2M/r (Schwarzschild), 2Mr³/(r⁴+a²z²) (Kerr)
    Vec4<T> l{}; // null vector field l^μ(x), upper index

    constexpr T norm_squared() const {
        return -l[0] * l[0] + l[1] * l[1] + l[2] * l[2] + l[3] * l[3]; // η_{μν} l^μ l^ν, 0 if null
    }
};

template <class S, class T>
concept HasKSData = requires(const S& s, const Point4<T>& x) {
    { s.ks_data(x) } -> std::same_as<KSData<T>>;
};

template <class S>
concept KerrSchildForm = Spacetime<S> && HasKSData<S, Real>;

template <class S>
concept KerrSchildFormAD = SpacetimeAD<S> && HasKSData<S, Real> && HasKSData<S, DualN<Real, 4>> &&
                           HasKSData<S, Jet<Real, 2>>;

// Conserved quantities along geodesics in stationary/axisymmetric spacetimes.
template <class T> struct ConservedEnergyAngular {
    T energy{};    // Energy (conserved along timelike/null geodesics in stationary metrics)
    T angular_z{}; // Angular momentum along z-axis (conserved in axisymmetric metrics)
};

template <class T> struct CarterConstants {
    T energy{};    // Energy (conserved along timelike/null geodesics in stationary metrics)
    T angular_z{}; // Angular momentum along z-axis (conserved in axisymmetric metrics)
    T carter{};    // Carter constant (conserved in Kerr metric)
};

template <class S, class State>
concept HasConservedELz = Spacetime<S> && requires(const S& s, const State& st) {
    { s.conserved_elz(st) } -> std::same_as<ConservedEnergyAngular<Real>>;
};

template <class S, class State>
concept HasCarterConstant = HasConservedELz<S, State> && requires(const S& s, const State& st) {
    { s.conserved_carter(st) } -> std::same_as<CarterConstants<Real>>;
};

// Named observer fields in a spacetime (static, ZAMO, circular orbit). Each expects a method
// four_velocity(const S&, const Point4<Real>&) -> Vec4<Real> to be defined in the spacetime class.
enum class NamedObserver { Static, Zamo, CircularOrbit };

template <class Obs, class S>
concept ObserverField =
    Spacetime<S> && requires(const Obs& obs, const S& s, const Point4<Real>& x) {
        { obs.four_velocity(s, x) } -> std::same_as<Vec4<Real>>;
    };

/// Jacobian of the chart -> Cartesian map at a point, and its inverse.
template <class T = Real> struct Jacobian4 {
    std::array<std::array<T, 4>, 4> m{};         // m[α][ν] = ∂x_cart^α / ∂x^ν
    std::array<std::array<T, 4>, 4> inverse_m{}; // inverse_m[ν][α] = ∂x^ν / ∂x_cart^α

    /// The Jacobian of the opposite map (Cartesian -> chart): the roles of m and inverse_m swap.
    /// pushforward(J.inverted(), v) carries a Cartesian vector back to the chart.
    constexpr Jacobian4 inverted() const {
        Jacobian4 result;
        result.m = inverse_m;
        result.inverse_m = m;
        return result;
    }
};

template <class S>
concept HasJacobian = Spacetime<S> && requires(const S& s, const Point4<Real>& x) {
    { s.cartesian_jacobian(x) } -> std::same_as<Jacobian4<Real>>;
};

// A change of coordinates φ with Jacobian J carries both vectors and covectors along with it
// ("pushforward"); the two overloads are told apart by their component type.
//
//   vector:    v'^α = J^α_ν v^ν                 (uses m)
//   covector:  k'_α = (J^{-1})^ν_α k_ν          (uses inverse_m)
//
// The covector rule is what keeps the pairing k_μ v^μ the same number in both charts.
// To go the other way, pass J.inverted().

template <class T> constexpr Vec4<T> pushforward(const Jacobian4<T>& J, const Vec4<T>& v) {
    Vec4<T> result{};
    for (std::size_t mu = 0; mu < 4; ++mu) {
        for (std::size_t nu = 0; nu < 4; ++nu) {
            result[mu] += J.m[mu][nu] * v[nu];
        }
    }
    return result;
}

template <class T> constexpr Covec4<T> pushforward(const Jacobian4<T>& J, const Covec4<T>& k) {
    Covec4<T> result{};
    for (std::size_t mu = 0; mu < 4; ++mu) {
        for (std::size_t nu = 0; nu < 4; ++nu) {
            result[mu] += J.inverse_m[nu][mu] * k[nu];
        }
    }
    return result;
}

// Runtime selection (later): once the concrete classes exist, choose one per
// render with
//   using AnySpacetime = std::variant<Minkowski, SchwarzschildKS, KerrKS, KerrBL>;
// and a single std::visit at the top of the render, so everything below is
// compiled (and inlined) per spacetime.

} // namespace bh
