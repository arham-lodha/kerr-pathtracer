#pragma once
// DualN<T, N>: forward-mode AD with N tangent directions carried at once.
//
//     a = a.value + sum_i a.grad[i] eps_i,        eps_i eps_j = 0   (all i, j).
//
// Seeding coordinate i with variable(x_i, i) and evaluating f once gives the whole gradient:
// result.grad[i] = df/dx_i. With bh::Dual this takes N evaluations (one seed per direction), each
// repeating the same primal work (sqrt, sin, divisions, ...). DualN does the primal work once and
// only the cheap multiply-adds on the tangent parts are N wide.
//
// Every formula mirrors the one in dual.hpp operation for operation, so DualN's grad[i] is
// bit-identical to the derivative of a Dual seeded in direction i wherever the expressions match.
//
// T is the scalar of the value and of each tangent. T = Real is the usual case. T may itself be a
// Dual or a Jet, which gives a second AD layer *outside* this one (e.g. DualN<Dual<Real>, 4>: the
// outer Dual differentiates the whole flow, the inner DualN gives d_alpha g^{mu nu}), with no
// mixing of the two perturbations.
//
// Operators are free function templates with the scalar argument in a non-deduced position
// (std::type_identity_t<T>), not hidden friends with implicit conversions. For a nested T a
// literal such as `2.0 * d` would otherwise be ambiguous (double -> T versus double -> DualN).
//
// The function set is the same as dual.hpp's, so any metric that compiles for Dual compiles here.

#include <array>
#include <cassert>
#include <cmath>
#include <compare>
#include <concepts>
#include <cstddef>
#include <type_traits>

#include "bh/config.hpp"

namespace bh {

template <class T = Real, std::size_t N = 4> struct DualN {
    T value{};                ///< the real part
    std::array<T, N> grad{};  ///< grad[i] = derivative along direction i

    constexpr DualN() = default;

    /// A constant: all tangents zero. Implicit, so `g(0, 0) = T(...)`-style generic code works.
    constexpr DualN(const T& v) : value(v) {}

    /// A plain number into a nested T (DualN<Dual<Real>, N> = -1.0): without this, double -> T ->
    /// DualN would be two user-defined conversions.
    template <class U>
        requires(std::is_arithmetic_v<U> && !std::is_arithmetic_v<T> &&
                 std::is_constructible_v<T, U>)
    constexpr DualN(const U& v) : value(v) {}

    constexpr DualN(const T& v, const std::array<T, N>& g) : value(v), grad(g) {}

    /// The independent variable in direction i: value v, d/dx_i = 1, the other tangents 0.
    static constexpr DualN variable(const T& v, std::size_t i) {
        assert(i < N);
        DualN r(v);
        r.grad[i] = T(1);
        return r;
    }

    /// A constant: every tangent zero.
    static constexpr DualN constant(const T& v) { return DualN(v); }

    constexpr bool operator==(const DualN&) const = default;

    // ---- Compound assignment, DualN on the right (constrained so that only an actual DualN
    // ---- binds here; a plain number goes to the scalar overloads below)

    template <std::same_as<DualN> U> constexpr DualN& operator+=(const U& o) {
        value += o.value;
        for (std::size_t i = 0; i < N; ++i) grad[i] += o.grad[i];
        return *this;
    }

    template <std::same_as<DualN> U> constexpr DualN& operator-=(const U& o) {
        value -= o.value;
        for (std::size_t i = 0; i < N; ++i) grad[i] -= o.grad[i];
        return *this;
    }

    /// Product rule per tangent. The tangents are updated before the value, so `a *= a` is safe.
    template <std::same_as<DualN> U> constexpr DualN& operator*=(const U& o) {
        for (std::size_t i = 0; i < N; ++i) grad[i] = value * o.grad[i] + grad[i] * o.value;
        value *= o.value;
        return *this;
    }

    /// q = a / b, q' = (a' - q b') / b. Same form as Dual's division (no b^2).
    template <std::same_as<DualN> U> constexpr DualN& operator/=(const U& o) {
        const T q = value / o.value;
        for (std::size_t i = 0; i < N; ++i) grad[i] = (grad[i] - q * o.grad[i]) / o.value;
        value = q;
        return *this;
    }

    // ---- Compound assignment, scalar on the right (a constant has zero tangents)

    constexpr DualN& operator+=(const T& s) {
        value += s;
        return *this;
    }

    constexpr DualN& operator-=(const T& s) {
        value -= s;
        return *this;
    }

    constexpr DualN& operator*=(const T& s) {
        value *= s;
        for (std::size_t i = 0; i < N; ++i) grad[i] *= s;
        return *this;
    }

    constexpr DualN& operator/=(const T& s) {
        value /= s;
        for (std::size_t i = 0; i < N; ++i) grad[i] /= s;
        return *this;
    }

    constexpr DualN operator-() const {
        DualN r(-value);
        for (std::size_t i = 0; i < N; ++i) r.grad[i] = -grad[i];
        return r;
    }
};

// ---- Binary operators ---------------------------------------------------------------------

template <class T, std::size_t N>
constexpr DualN<T, N> operator+(DualN<T, N> a, const DualN<T, N>& b) {
    return a += b;
}
template <class T, std::size_t N>
constexpr DualN<T, N> operator+(DualN<T, N> a, const std::type_identity_t<T>& s) {
    return a += s;
}
template <class T, std::size_t N>
constexpr DualN<T, N> operator+(const std::type_identity_t<T>& s, DualN<T, N> a) {
    return a += s;
}

template <class T, std::size_t N>
constexpr DualN<T, N> operator-(DualN<T, N> a, const DualN<T, N>& b) {
    return a -= b;
}
template <class T, std::size_t N>
constexpr DualN<T, N> operator-(DualN<T, N> a, const std::type_identity_t<T>& s) {
    return a -= s;
}
template <class T, std::size_t N>
constexpr DualN<T, N> operator-(const std::type_identity_t<T>& s, const DualN<T, N>& a) {
    DualN<T, N> r = -a;
    r += s;
    return r;
}

template <class T, std::size_t N>
constexpr DualN<T, N> operator*(DualN<T, N> a, const DualN<T, N>& b) {
    return a *= b;
}
template <class T, std::size_t N>
constexpr DualN<T, N> operator*(DualN<T, N> a, const std::type_identity_t<T>& s) {
    return a *= s;
}
template <class T, std::size_t N>
constexpr DualN<T, N> operator*(const std::type_identity_t<T>& s, DualN<T, N> a) {
    return a *= s;
}

template <class T, std::size_t N>
constexpr DualN<T, N> operator/(DualN<T, N> a, const DualN<T, N>& b) {
    return a /= b;
}
template <class T, std::size_t N>
constexpr DualN<T, N> operator/(DualN<T, N> a, const std::type_identity_t<T>& s) {
    return a /= s;
}
template <class T, std::size_t N>
constexpr DualN<T, N> operator/(const std::type_identity_t<T>& s, const DualN<T, N>& a) {
    const T q = s / a.value;
    DualN<T, N> r(q);
    for (std::size_t i = 0; i < N; ++i) r.grad[i] = -q * a.grad[i] / a.value;
    return r;
}

// Ordering looks at the value only (what branches in generic code need); `==` compares the value
// and every tangent. partial_ordering gives the IEEE behaviour for NaN.
template <class T, std::size_t N>
constexpr std::partial_ordering operator<=>(const DualN<T, N>& a, const DualN<T, N>& b) {
    return a.value <=> b.value;
}
template <class T, std::size_t N>
constexpr std::partial_ordering operator<=>(const DualN<T, N>& a, const std::type_identity_t<T>& s) {
    return a.value <=> s;
}

namespace detail {

/// f applied to every tangent, with the given value: the chain rule for a one-argument function
/// whose derivative factor has already been computed (and captured) by the caller.
template <class T, std::size_t N, class F>
constexpr DualN<T, N> chain(const T& value, const DualN<T, N>& d, F f) {
    DualN<T, N> r(value);
    for (std::size_t i = 0; i < N; ++i) r.grad[i] = f(d.grad[i]);
    return r;
}

} // namespace detail

// ---- Elementary functions -----------------------------------------------------------------
// Call them unqualified (`using std::sin; sin(x)`) in generic code so ADL finds these.

template <class T, std::size_t N> constexpr DualN<T, N> sin(const DualN<T, N>& d) {
    using std::cos;
    using std::sin;
    const T c = cos(d.value);
    return detail::chain(T(sin(d.value)), d, [&c](const T& g) { return g * c; });
}

template <class T, std::size_t N> constexpr DualN<T, N> cos(const DualN<T, N>& d) {
    using std::cos;
    using std::sin;
    const T s = sin(d.value);
    return detail::chain(T(cos(d.value)), d, [&s](const T& g) { return -g * s; });
}

template <class T, std::size_t N> constexpr DualN<T, N> tan(const DualN<T, N>& d) {
    using std::tan;
    const T v = tan(d.value);
    const T k = T(1) + v * v;
    return detail::chain(v, d, [&k](const T& g) { return g * k; });
}

// Domain edges: the derivative formulas below divide by something that vanishes at the edge of the
// function's domain, so there the tangents are inf or NaN (the value is still right). Same edges
// as for Dual:
//   asin, acos: |x| = 1      log: x = 0      sqrt: x = 0      tan: x = pi/2 + k pi
//   atan2: (x, y) = (0, 0)   pow(x, r): x = 0 with r < 1 (r != 0)

template <class T, std::size_t N> constexpr DualN<T, N> asin(const DualN<T, N>& d) {
    using std::asin;
    using std::sqrt;
    const T s = sqrt(T(1) - d.value * d.value);
    return detail::chain(T(asin(d.value)), d, [&s](const T& g) { return g / s; });
}

template <class T, std::size_t N> constexpr DualN<T, N> acos(const DualN<T, N>& d) {
    using std::acos;
    using std::sqrt;
    const T s = sqrt(T(1) - d.value * d.value);
    return detail::chain(T(acos(d.value)), d, [&s](const T& g) { return -g / s; });
}

template <class T, std::size_t N> constexpr DualN<T, N> atan(const DualN<T, N>& d) {
    using std::atan;
    const T den = T(1) + d.value * d.value;
    return detail::chain(T(atan(d.value)), d, [&den](const T& g) { return g / den; });
}

/// atan2(y, x): the angle of the point (x, y), quadrant-aware.
template <class T, std::size_t N>
constexpr DualN<T, N> atan2(const DualN<T, N>& y, const DualN<T, N>& x) {
    using std::atan2;
    DualN<T, N> r(T(atan2(y.value, x.value)));
    const T den = x.value * x.value + y.value * y.value;
    for (std::size_t i = 0; i < N; ++i)
        r.grad[i] = (x.value * y.grad[i] - y.value * x.grad[i]) / den;
    return r;
}

template <class T, std::size_t N> constexpr DualN<T, N> sinh(const DualN<T, N>& d) {
    using std::cosh;
    using std::sinh;
    const T c = cosh(d.value);
    return detail::chain(T(sinh(d.value)), d, [&c](const T& g) { return g * c; });
}

template <class T, std::size_t N> constexpr DualN<T, N> cosh(const DualN<T, N>& d) {
    using std::cosh;
    using std::sinh;
    const T s = sinh(d.value);
    return detail::chain(T(cosh(d.value)), d, [&s](const T& g) { return g * s; });
}

template <class T, std::size_t N> constexpr DualN<T, N> tanh(const DualN<T, N>& d) {
    using std::tanh;
    const T v = tanh(d.value);
    const T k = T(1) - v * v;
    return detail::chain(v, d, [&k](const T& g) { return g * k; });
}

template <class T, std::size_t N> constexpr DualN<T, N> exp(const DualN<T, N>& d) {
    using std::exp;
    const T v = exp(d.value);
    return detail::chain(v, d, [&v](const T& g) { return g * v; });
}

template <class T, std::size_t N> constexpr DualN<T, N> log(const DualN<T, N>& d) {
    using std::log;
    return detail::chain(T(log(d.value)), d, [&d](const T& g) { return g / d.value; });
}

/// d^r for a real exponent r. r == 0 is the constant 1. At d == 0 the tangents are infinite for
/// r < 1 (r != 0).
template <class T, std::size_t N> constexpr DualN<T, N> pow(const DualN<T, N>& d, Real exponent) {
    using std::pow;
    const T value = pow(d.value, exponent);
    // x^0 == 1 has zero derivative; guard so 0 * pow(0, -1) = 0 * inf doesn't give NaN.
    if (exponent == 0) return DualN<T, N>(value);
    const T p = pow(d.value, exponent - 1);
    return detail::chain(value, d, [&](const T& g) { return g * exponent * p; });
}

template <class T, std::size_t N> constexpr DualN<T, N> sqrt(const DualN<T, N>& d) {
    using std::sqrt;
    const T v = sqrt(d.value);
    const T den = Real(2) * v;
    return detail::chain(v, d, [&den](const T& g) { return g / den; });
}

/// |x|. At x == 0 the tangents are taken from the right (d), a valid subgradient.
template <class T, std::size_t N> constexpr DualN<T, N> abs(const DualN<T, N>& d) {
    using std::abs;
    DualN<T, N> r = d.value < T{} ? -d : d;
    r.value = abs(d.value);
    return r;
}

// ---- Predicates ---------------------------------------------------------------------------
// isnan / isinf / isfinite look at the value AND every tangent: a NaN or infinite tangent on a
// finite value (sqrt at 0, the polar axis, ...) is exactly what these are meant to catch.
// signbit looks at the value only.

template <class T, std::size_t N> constexpr bool isnan(const DualN<T, N>& d) {
    using std::isnan;
    if (isnan(d.value)) return true;
    for (std::size_t i = 0; i < N; ++i)
        if (isnan(d.grad[i])) return true;
    return false;
}

template <class T, std::size_t N> constexpr bool isinf(const DualN<T, N>& d) {
    using std::isinf;
    if (isinf(d.value)) return true;
    for (std::size_t i = 0; i < N; ++i)
        if (isinf(d.grad[i])) return true;
    return false;
}

template <class T, std::size_t N> constexpr bool isfinite(const DualN<T, N>& d) {
    using std::isfinite;
    if (!isfinite(d.value)) return false;
    for (std::size_t i = 0; i < N; ++i)
        if (!isfinite(d.grad[i])) return false;
    return true;
}

template <class T, std::size_t N> constexpr bool signbit(const DualN<T, N>& d) {
    using std::signbit;
    return signbit(d.value);
}

// ---- Piecewise-constant functions: the tangents are 0 (the jumps are ignored) ---------------

template <class T, std::size_t N> constexpr DualN<T, N> floor(const DualN<T, N>& d) {
    using std::floor;
    return DualN<T, N>(T(floor(d.value)));
}

template <class T, std::size_t N> constexpr DualN<T, N> ceil(const DualN<T, N>& d) {
    using std::ceil;
    return DualN<T, N>(T(ceil(d.value)));
}

template <class T, std::size_t N> constexpr DualN<T, N> trunc(const DualN<T, N>& d) {
    using std::trunc;
    return DualN<T, N>(T(trunc(d.value)));
}

template <class T, std::size_t N> constexpr DualN<T, N> round(const DualN<T, N>& d) {
    using std::round;
    return DualN<T, N>(T(round(d.value)));
}

// ---- More one-argument functions ----------------------------------------------------------

/// Same as abs (the std::fabs spelling).
template <class T, std::size_t N> constexpr DualN<T, N> fabs(const DualN<T, N>& d) {
    return abs(d);
}

/// cbrt(x), also for x < 0. The tangents are infinite at x == 0.
template <class T, std::size_t N> constexpr DualN<T, N> cbrt(const DualN<T, N>& d) {
    using std::cbrt;
    const T v = cbrt(d.value);
    const T den = Real(3) * v * v;
    return detail::chain(v, d, [&den](const T& g) { return g / den; });
}

template <class T, std::size_t N> constexpr DualN<T, N> log10(const DualN<T, N>& d) {
    using std::log10;
    const T den = d.value * T(std::log(Real(10)));
    return detail::chain(T(log10(d.value)), d, [&den](const T& g) { return g / den; });
}

// ---- Two-argument functions ---------------------------------------------------------------
// Each comes in three overloads: (DualN, DualN), (DualN, T) and (T, DualN), so that a plain
// constant can be passed without wrapping it, e.g. atan2(y, 1.0). The constant has zero tangents.

template <class T, std::size_t N>
constexpr DualN<T, N> atan2(const DualN<T, N>& y, std::type_identity_t<T> x) {
    return atan2(y, DualN<T, N>(x));
}
template <class T, std::size_t N>
constexpr DualN<T, N> atan2(std::type_identity_t<T> y, const DualN<T, N>& x) {
    return atan2(DualN<T, N>(y), x);
}

/// sqrt(a^2 + b^2) without intermediate overflow. The tangents are NaN at (0, 0).
template <class T, std::size_t N>
constexpr DualN<T, N> hypot(const DualN<T, N>& a, const DualN<T, N>& b) {
    using std::hypot;
    const T h = hypot(a.value, b.value);
    DualN<T, N> r(h);
    for (std::size_t i = 0; i < N; ++i)
        r.grad[i] = (a.value * a.grad[i] + b.value * b.grad[i]) / h;
    return r;
}
template <class T, std::size_t N>
constexpr DualN<T, N> hypot(const DualN<T, N>& a, std::type_identity_t<T> b) {
    return hypot(a, DualN<T, N>(b));
}
template <class T, std::size_t N>
constexpr DualN<T, N> hypot(std::type_identity_t<T> a, const DualN<T, N>& b) {
    return hypot(DualN<T, N>(a), b);
}

/// a^b with both a variable: d(a^b) = a^b (b' log a + b a' / a). Needs a > 0 unless b is a
/// constant: for T = Real, a constant exponent (all b tangents zero) is routed to pow(a, Real),
/// which is also valid for a <= 0 (integer b) and at a == 0.
template <class T, std::size_t N>
constexpr DualN<T, N> pow(const DualN<T, N>& a, const DualN<T, N>& b) {
    using std::log;
    using std::pow;
    if constexpr (std::is_same_v<T, Real>) {
        bool constant = true;
        for (std::size_t i = 0; i < N; ++i)
            if (b.grad[i] != 0) constant = false;
        if (constant) return pow(a, b.value);
    }
    const T value = pow(a.value, b.value);
    const T la = log(a.value);
    DualN<T, N> r(value);
    for (std::size_t i = 0; i < N; ++i)
        r.grad[i] = value * (b.grad[i] * la + b.value * a.grad[i] / a.value);
    return r;
}
/// base^e for a plain base: d = base^e log(base) e'. A constant exponent gives tangent 0.
template <class T, std::size_t N>
constexpr DualN<T, N> pow(std::type_identity_t<T> base, const DualN<T, N>& e) {
    using std::log;
    using std::pow;
    const T value = pow(base, e.value);
    DualN<T, N> r(value);
    for (std::size_t i = 0; i < N; ++i)
        r.grad[i] = (e.grad[i] == T(0)) ? T(0) : value * log(base) * e.grad[i];
    return r;
}

/// fmod(a, b) = a - b trunc(a / b), with trunc(a / b) treated as locally constant.
template <class T, std::size_t N>
constexpr DualN<T, N> fmod(const DualN<T, N>& a, const DualN<T, N>& b) {
    using std::fmod;
    using std::trunc;
    const T q = trunc(a.value / b.value);
    DualN<T, N> r(T(fmod(a.value, b.value)));
    for (std::size_t i = 0; i < N; ++i) r.grad[i] = a.grad[i] - b.grad[i] * q;
    return r;
}
template <class T, std::size_t N>
constexpr DualN<T, N> fmod(const DualN<T, N>& a, std::type_identity_t<T> b) {
    return fmod(a, DualN<T, N>(b));
}
template <class T, std::size_t N>
constexpr DualN<T, N> fmod(std::type_identity_t<T> a, const DualN<T, N>& b) {
    return fmod(DualN<T, N>(a), b);
}

/// |a| with the sign of b. The tangents follow a (through abs) and ignore b.
template <class T, std::size_t N>
constexpr DualN<T, N> copysign(const DualN<T, N>& a, const DualN<T, N>& b) {
    const DualN<T, N> magnitude = abs(a);
    return signbit(b) ? -magnitude : magnitude;
}
template <class T, std::size_t N>
constexpr DualN<T, N> copysign(const DualN<T, N>& a, std::type_identity_t<T> b) {
    return copysign(a, DualN<T, N>(b));
}
template <class T, std::size_t N>
constexpr DualN<T, N> copysign(std::type_identity_t<T> a, const DualN<T, N>& b) {
    return copysign(DualN<T, N>(a), b);
}

/// Like std::fmin / std::fmax: a NaN value loses to a number. Ties return a.
template <class T, std::size_t N>
constexpr DualN<T, N> fmin(const DualN<T, N>& a, const DualN<T, N>& b) {
    if (b < a) return b;
    if (a <= a) return a; // a is not NaN
    return b;
}
template <class T, std::size_t N>
constexpr DualN<T, N> fmin(const DualN<T, N>& a, std::type_identity_t<T> b) {
    return fmin(a, DualN<T, N>(b));
}
template <class T, std::size_t N>
constexpr DualN<T, N> fmin(std::type_identity_t<T> a, const DualN<T, N>& b) {
    return fmin(DualN<T, N>(a), b);
}

template <class T, std::size_t N>
constexpr DualN<T, N> fmax(const DualN<T, N>& a, const DualN<T, N>& b) {
    if (a < b) return b;
    if (a <= a) return a; // a is not NaN
    return b;
}
template <class T, std::size_t N>
constexpr DualN<T, N> fmax(const DualN<T, N>& a, std::type_identity_t<T> b) {
    return fmax(a, DualN<T, N>(b));
}
template <class T, std::size_t N>
constexpr DualN<T, N> fmax(std::type_identity_t<T> a, const DualN<T, N>& b) {
    return fmax(DualN<T, N>(a), b);
}

} // namespace bh
