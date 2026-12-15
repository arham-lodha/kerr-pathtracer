#pragma once
#include "bh/config.hpp"
#include <cmath>
#include <compare>
#include <type_traits>

namespace bh {

template <class T = Real> struct Dual {
    T value;      // The real part of the dual number
    T derivative; // The infinitesimal part of the dual number

    // Constructors
    constexpr Dual() : value(0), derivative(0) {}
    constexpr Dual(T val, T der = 0) : value(val), derivative(der) {}

    // Seeding helpers: an independent variable has d/dx = 1, a constant has d/dx = 0.
    static constexpr Dual variable(T val) { return Dual(val, 1); }
    static constexpr Dual constant(T val) { return Dual(val, 0); }

    constexpr bool operator==(const Dual&) const = default;

    // Operator overloads for arithmetic operations
    constexpr Dual operator+(const Dual& other) const {
        return Dual(value + other.value, derivative + other.derivative);
    }

    constexpr Dual operator-(const Dual& other) const {
        return Dual(value - other.value, derivative - other.derivative);
    }

    constexpr Dual operator*(const Dual& other) const {
        return Dual(value * other.value, value * other.derivative + derivative * other.value);
    }

    /// q = a / b, q' = (a' - q b') / b. Same as the quotient rule, but needs no b^2 (which can
    /// overflow/underflow) and agrees with Jet<T, 1>'s division.
    constexpr Dual operator/(const Dual& other) const {
        const T q = value / other.value;
        return Dual(q, (derivative - q * other.derivative) / other.value);
    }

    constexpr Dual operator-() const { return Dual(-value, -derivative); }

    // Scalar on the right (constants have zero derivative)
    constexpr Dual operator+(const T& s) const { return Dual(value + s, derivative); }
    constexpr Dual operator-(const T& s) const { return Dual(value - s, derivative); }
    constexpr Dual operator*(const T& s) const { return Dual(value * s, derivative * s); }
    constexpr Dual operator/(const T& s) const { return Dual(value / s, derivative / s); }

    // Scalar on the left
    friend constexpr Dual operator+(const T& s, const Dual& d) { return d + s; }
    friend constexpr Dual operator-(const T& s, const Dual& d) {
        return Dual(s - d.value, -d.derivative);
    }
    friend constexpr Dual operator*(const T& s, const Dual& d) { return d * s; }
    friend constexpr Dual operator/(const T& s, const Dual& d) {
        const T q = s / d.value;
        return Dual(q, -q * d.derivative / d.value);
    }

    // Compound assignment
    constexpr Dual& operator+=(const Dual& other) { return *this = *this + other; }
    constexpr Dual& operator-=(const Dual& other) { return *this = *this - other; }
    constexpr Dual& operator*=(const Dual& other) { return *this = *this * other; }
    constexpr Dual& operator/=(const Dual& other) { return *this = *this / other; }
    constexpr Dual& operator+=(const T& s) { return *this = *this + s; }
    constexpr Dual& operator-=(const T& s) { return *this = *this - s; }
    constexpr Dual& operator*=(const T& s) { return *this = *this * s; }
    constexpr Dual& operator/=(const T& s) { return *this = *this / s; }

    // Ordering looks at the value only (what branches in generic code need); `==` above compares
    // both parts. partial_ordering gives the IEEE behaviour for NaN: every comparison is false.
    friend constexpr std::partial_ordering operator<=>(const Dual& a, const Dual& b) {
        return a.value <=> b.value;
    }
    friend constexpr std::partial_ordering operator<=>(const Dual& a, const T& s) {
        return a.value <=> s;
    }
};

template <class T> constexpr Dual<T> sin(const Dual<T>& d) {
    using std::cos;
    using std::sin;
    return Dual<T>(sin(d.value), d.derivative * cos(d.value));
}

template <class T> constexpr Dual<T> cos(const Dual<T>& d) {
    using std::cos;
    using std::sin;
    return Dual<T>(cos(d.value), -d.derivative * sin(d.value));
}

template <class T> constexpr Dual<T> tan(const Dual<T>& d) {
    using std::tan;
    const T value = tan(d.value);
    return Dual<T>(value, d.derivative * (1 + value * value));
}

// Domain edges: the derivative formulas below divide by something that vanishes at the edge of the
// function's domain, so there the derivative part is inf or NaN (the value part is still right).
//   asin, acos: |x| = 1      log: x = 0      sqrt: x = 0      tan: x = pi/2 + k pi
//   atan2: (x, y) = (0, 0)   pow(x, r): x = 0 with r < 1 (r != 0)

template <class T> constexpr Dual<T> asin(const Dual<T>& d) {
    using std::asin;
    using std::sqrt;
    return Dual<T>(asin(d.value), d.derivative / sqrt(1 - d.value * d.value));
}

template <class T> constexpr Dual<T> acos(const Dual<T>& d) {
    using std::acos;
    using std::sqrt;
    return Dual<T>(acos(d.value), -d.derivative / sqrt(1 - d.value * d.value));
}

template <class T> constexpr Dual<T> atan(const Dual<T>& d) {
    using std::atan;
    return Dual<T>(atan(d.value), d.derivative / (1 + d.value * d.value));
}

/// atan2(y, x): the angle of the point (x, y), quadrant-aware.
template <class T> constexpr Dual<T> atan2(const Dual<T>& y, const Dual<T>& x) {
    using std::atan2;
    return Dual<T>(atan2(y.value, x.value), (x.value * y.derivative - y.value * x.derivative) /
                                                (x.value * x.value + y.value * y.value));
}

template <class T> constexpr Dual<T> sinh(const Dual<T>& d) {
    using std::cosh;
    using std::sinh;
    return Dual<T>(sinh(d.value), d.derivative * cosh(d.value));
}

template <class T> constexpr Dual<T> cosh(const Dual<T>& d) {
    using std::cosh;
    using std::sinh;
    return Dual<T>(cosh(d.value), d.derivative * sinh(d.value));
}

template <class T> constexpr Dual<T> tanh(const Dual<T>& d) {
    using std::tanh;
    const T value = tanh(d.value);
    return Dual<T>(value, d.derivative * (1 - value * value));
}

template <class T> constexpr Dual<T> exp(const Dual<T>& d) {
    using std::exp;
    const T value = exp(d.value);
    return Dual<T>(value, d.derivative * value);
}

template <class T> constexpr Dual<T> log(const Dual<T>& d) {
    using std::log;
    return Dual<T>(log(d.value), d.derivative / d.value);
}

/// d^r for a real exponent r (same signature as the Jet version).
/// r == 0 is the constant 1. At d == 0 the derivative is infinite for r < 1 (r != 0).
template <class T> constexpr Dual<T> pow(const Dual<T>& d, Real exponent) {
    using std::pow;
    const T value = pow(d.value, exponent);
    // x^0 == 1 has zero derivative; guard so 0 * pow(0, -1) = 0 * inf doesn't give NaN.
    if (exponent == 0)
        return Dual<T>(value, 0);
    return Dual<T>(value, d.derivative * exponent * pow(d.value, exponent - 1));
}

template <class T> constexpr Dual<T> sqrt(const Dual<T>& d) {
    using std::sqrt;
    const T value = sqrt(d.value);
    return Dual<T>(value, d.derivative / (2 * value));
}

/// |x|. At x == 0 the derivative is taken from the right (d), a valid subgradient.
template <class T> constexpr Dual<T> abs(const Dual<T>& d) {
    using std::abs;
    return d.value < 0 ? Dual<T>(abs(d.value), -d.derivative) : Dual<T>(abs(d.value), d.derivative);
}

// ---- Predicates ------------------------------------------------------------------------------
// isnan / isinf / isfinite look at the value AND the derivative: a NaN or infinite derivative on
// a finite value (sqrt at 0, the polar axis, ...) is exactly what these are meant to catch.
// signbit looks at the value only.

template <class T> constexpr bool isnan(const Dual<T>& d) {
    using std::isnan;
    return isnan(d.value) || isnan(d.derivative);
}

template <class T> constexpr bool isinf(const Dual<T>& d) {
    using std::isinf;
    return isinf(d.value) || isinf(d.derivative);
}

template <class T> constexpr bool isfinite(const Dual<T>& d) {
    using std::isfinite;
    return isfinite(d.value) && isfinite(d.derivative);
}

template <class T> constexpr bool signbit(const Dual<T>& d) {
    using std::signbit;
    return signbit(d.value);
}

// ---- Piecewise-constant functions: the derivative is 0 (the jumps are ignored) ----------------

template <class T> constexpr Dual<T> floor(const Dual<T>& d) {
    using std::floor;
    return Dual<T>(floor(d.value), T(0));
}

template <class T> constexpr Dual<T> ceil(const Dual<T>& d) {
    using std::ceil;
    return Dual<T>(ceil(d.value), T(0));
}

template <class T> constexpr Dual<T> trunc(const Dual<T>& d) {
    using std::trunc;
    return Dual<T>(trunc(d.value), T(0));
}

template <class T> constexpr Dual<T> round(const Dual<T>& d) {
    using std::round;
    return Dual<T>(round(d.value), T(0));
}

// ---- More one-argument functions ---------------------------------------------------------------

/// Same as abs (the std::fabs spelling).
template <class T> constexpr Dual<T> fabs(const Dual<T>& d) {
    return abs(d);
}

/// cbrt(x), also for x < 0. The derivative is infinite at x == 0.
template <class T> constexpr Dual<T> cbrt(const Dual<T>& d) {
    using std::cbrt;
    const T value = cbrt(d.value);
    return Dual<T>(value, d.derivative / (3 * value * value));
}

template <class T> constexpr Dual<T> log10(const Dual<T>& d) {
    using std::log10;
    return Dual<T>(log10(d.value), d.derivative / (d.value * T(std::log(Real(10)))));
}

// ---- Two-argument functions --------------------------------------------------------------------
// Each comes in three overloads: (Dual, Dual), (Dual, T) and (T, Dual), so that a plain constant
// can be passed without wrapping it, e.g. atan2(y, 1.0). (A single template cannot deduce T from a
// mix of Dual and double.) The constant is treated as having derivative 0.

/// atan2(y, x) with one plain argument.
template <class T> constexpr Dual<T> atan2(const Dual<T>& y, std::type_identity_t<T> x) {
    return atan2(y, Dual<T>(x));
}
template <class T> constexpr Dual<T> atan2(std::type_identity_t<T> y, const Dual<T>& x) {
    return atan2(Dual<T>(y), x);
}

/// sqrt(a^2 + b^2) without intermediate overflow. The derivative is NaN at (0, 0).
template <class T> constexpr Dual<T> hypot(const Dual<T>& a, const Dual<T>& b) {
    using std::hypot;
    const T h = hypot(a.value, b.value);
    return Dual<T>(h, (a.value * a.derivative + b.value * b.derivative) / h);
}
template <class T> constexpr Dual<T> hypot(const Dual<T>& a, std::type_identity_t<T> b) {
    return hypot(a, Dual<T>(b));
}
template <class T> constexpr Dual<T> hypot(std::type_identity_t<T> a, const Dual<T>& b) {
    return hypot(Dual<T>(a), b);
}

/// a^b with both a variable: d(a^b) = a^b (b' log a + b a' / a). Needs a > 0 unless b is a
/// constant: for T = Real, a constant exponent (b' == 0) is routed to pow(a, Real), which is also
/// valid for a <= 0 (integer b) and at a == 0.
template <class T> constexpr Dual<T> pow(const Dual<T>& a, const Dual<T>& b) {
    using std::log;
    using std::pow;
    if constexpr (std::is_same_v<T, Real>) {
        if (b.derivative == 0) return pow(a, b.value);
    }
    const T value = pow(a.value, b.value);
    return Dual<T>(value, value * (b.derivative * log(a.value) + b.value * a.derivative / a.value));
}
/// base^e for a plain base: d = base^e log(base) e'. A constant exponent gives derivative 0.
template <class T> constexpr Dual<T> pow(std::type_identity_t<T> base, const Dual<T>& e) {
    using std::log;
    using std::pow;
    const T value = pow(base, e.value);
    if (e.derivative == T(0)) return Dual<T>(value, T(0));
    return Dual<T>(value, value * log(base) * e.derivative);
}

/// fmod(a, b) = a - b trunc(a / b), with trunc(a / b) treated as locally constant.
template <class T> constexpr Dual<T> fmod(const Dual<T>& a, const Dual<T>& b) {
    using std::fmod;
    using std::trunc;
    return Dual<T>(fmod(a.value, b.value), a.derivative - b.derivative * trunc(a.value / b.value));
}
template <class T> constexpr Dual<T> fmod(const Dual<T>& a, std::type_identity_t<T> b) {
    return fmod(a, Dual<T>(b));
}
template <class T> constexpr Dual<T> fmod(std::type_identity_t<T> a, const Dual<T>& b) {
    return fmod(Dual<T>(a), b);
}

/// |a| with the sign of b. The derivative follows a (through abs) and ignores b.
template <class T> constexpr Dual<T> copysign(const Dual<T>& a, const Dual<T>& b) {
    const Dual<T> magnitude = abs(a);
    return signbit(b) ? -magnitude : magnitude;
}
template <class T> constexpr Dual<T> copysign(const Dual<T>& a, std::type_identity_t<T> b) {
    return copysign(a, Dual<T>(b));
}
template <class T> constexpr Dual<T> copysign(std::type_identity_t<T> a, const Dual<T>& b) {
    return copysign(Dual<T>(a), b);
}

/// Like std::fmin / std::fmax: a NaN value loses to a number. Ties return a.
/// (std::min / std::max also work on Dual, through the ordering operators.)
template <class T> constexpr Dual<T> fmin(const Dual<T>& a, const Dual<T>& b) {
    if (b < a) return b;
    if (a <= a) return a; // a is not NaN
    return b;
}
template <class T> constexpr Dual<T> fmin(const Dual<T>& a, std::type_identity_t<T> b) {
    return fmin(a, Dual<T>(b));
}
template <class T> constexpr Dual<T> fmin(std::type_identity_t<T> a, const Dual<T>& b) {
    return fmin(Dual<T>(a), b);
}

template <class T> constexpr Dual<T> fmax(const Dual<T>& a, const Dual<T>& b) {
    if (a < b) return b;
    if (a <= a) return a; // a is not NaN
    return b;
}
template <class T> constexpr Dual<T> fmax(const Dual<T>& a, std::type_identity_t<T> b) {
    return fmax(a, Dual<T>(b));
}
template <class T> constexpr Dual<T> fmax(std::type_identity_t<T> a, const Dual<T>& b) {
    return fmax(Dual<T>(a), b);
}

} // namespace bh
