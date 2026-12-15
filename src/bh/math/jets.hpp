#pragma once
// K-jets: K-th order dual numbers, i.e. truncated Taylor series in one infinitesimal.
//
// A Jet<T, K> is an element of the algebra T[ε] / (ε^{K+1}):
//
//     a = a_0 + a_1 ε + a_2 ε^2 + ... + a_K ε^K,        ε^{K+1} = 0.
//
// Evaluating f on the seed  x0 + ε  (Jet::variable(x0)) gives the Taylor expansion of f at x0:
//
//     taylor[n] = f^{(n)}(x0) / n!,      derivative(n) = f^{(n)}(x0).
//
// Jet<T, 1> is an ordinary dual number (same algebra as bh::Dual<T>).
//
// It is a *scalar*: it goes inside the containers (Point4<T>, InverseMetricComponents<T>, ...)
// like Real does. For several variables:
//   * first-order gradient: one pass per variable with Jet<Real, 1> (or Dual), seeding one
//     coordinate with variable() and the others with constant().
//   * mixed partials: nest, e.g. Jet<Jet<Real, 1>, 1> gives d²f/dx dy from one evaluation
//     (seed x in the outer level, y in the inner level). All operations below are generic in T,
//     so nesting works to any depth.
//
// Products are Cauchy products (O(K^2)); elementary functions use the standard Taylor-series
// recurrences (e.g. Griewank & Walther, "Evaluating Derivatives", ch. 13).

#include <array>
#include <cassert>
#include <cmath>
#include <compare>
#include <cstddef>
#include <type_traits>

#include "bh/config.hpp"

namespace bh {

template <class T = Real, std::size_t K = 1> struct Jet {
    /// Taylor coefficients: taylor[n] = f^{(n)}(x0) / n!.
    std::array<T, K + 1> taylor{};

    constexpr Jet() = default;

    /// A constant: all higher coefficients zero. Implicit, so generic code such as
    /// `T sum = 0;` works for T = Jet.
    constexpr Jet(const T& value) { taylor[0] = value; }

    /// The independent variable at x0: x0 + ε.
    static constexpr Jet variable(const T& x0) {
        Jet result(x0);
        if constexpr (K >= 1) result.taylor[1] = T(1);
        return result;
    }

    /// A constant: all derivatives zero.
    static constexpr Jet constant(const T& value) { return Jet(value); }

    constexpr const T& value() const { return taylor[0]; }

    /// n-th derivative f^{(n)}(x0) = n! * taylor[n], for 0 <= n <= K (asserted).
    constexpr T derivative(std::size_t n) const {
        assert(n <= K);
        Real factorial = 1;
        for (std::size_t i = 2; i <= n; ++i) factorial *= static_cast<Real>(i);
        return taylor[n] * factorial;
    }

    constexpr bool operator==(const Jet&) const = default;

    // ---- Compound assignment, Jet on the right ----------------------------------------------

    constexpr Jet& operator+=(const Jet& other) {
        for (std::size_t n = 0; n <= K; ++n) taylor[n] += other.taylor[n];
        return *this;
    }

    constexpr Jet& operator-=(const Jet& other) {
        for (std::size_t n = 0; n <= K; ++n) taylor[n] -= other.taylor[n];
        return *this;
    }

    /// Cauchy product: c_n = sum_{i=0}^{n} a_i b_{n-i}. Uses a temporary, so `a *= a` is safe.
    constexpr Jet& operator*=(const Jet& other) {
        Jet result;
        for (std::size_t n = 0; n <= K; ++n) {
            for (std::size_t i = 0; i <= n; ++i) result.taylor[n] += taylor[i] * other.taylor[n - i];
        }
        return *this = result;
    }

    /// q = a / b solves b q = a term by term: q_n = (a_n - sum_{i=1}^{n} b_i q_{n-i}) / b_0.
    constexpr Jet& operator/=(const Jet& other) {
        Jet q;
        for (std::size_t n = 0; n <= K; ++n) {
            T sum = taylor[n];
            for (std::size_t i = 1; i <= n; ++i) sum -= other.taylor[i] * q.taylor[n - i];
            q.taylor[n] = sum / other.taylor[0];
        }
        return *this = q;
    }

    // ---- Compound assignment, scalar on the right (a constant only touches what it must) ----

    constexpr Jet& operator+=(const T& scalar) {
        taylor[0] += scalar;
        return *this;
    }

    constexpr Jet& operator-=(const T& scalar) {
        taylor[0] -= scalar;
        return *this;
    }

    constexpr Jet& operator*=(const T& scalar) {
        for (std::size_t n = 0; n <= K; ++n) taylor[n] *= scalar;
        return *this;
    }

    constexpr Jet& operator/=(const T& scalar) {
        for (std::size_t n = 0; n <= K; ++n) taylor[n] /= scalar;
        return *this;
    }

    // ---- Binary operators (hidden friends, found by ADL) ------------------------------------

    friend constexpr Jet operator+(Jet a, const Jet& b) { return a += b; }
    friend constexpr Jet operator-(Jet a, const Jet& b) { return a -= b; }
    friend constexpr Jet operator*(Jet a, const Jet& b) { return a *= b; }
    friend constexpr Jet operator/(Jet a, const Jet& b) { return a /= b; }

    friend constexpr Jet operator+(Jet a, const T& s) { return a += s; }
    friend constexpr Jet operator-(Jet a, const T& s) { return a -= s; }
    friend constexpr Jet operator*(Jet a, const T& s) { return a *= s; }
    friend constexpr Jet operator/(Jet a, const T& s) { return a /= s; }

    friend constexpr Jet operator+(const T& s, Jet a) { return a += s; }
    friend constexpr Jet operator-(const T& s, const Jet& a) { return -a + s; }
    friend constexpr Jet operator*(const T& s, Jet a) { return a *= s; }
    friend constexpr Jet operator/(const T& s, const Jet& a) { return Jet(s) / a; }

    constexpr Jet operator-() const {
        Jet result;
        for (std::size_t n = 0; n <= K; ++n) result.taylor[n] = -taylor[n];
        return result;
    }

    // ---- Comparisons: by value only (what branches in generic code need) --------------------
    // partial_ordering gives the IEEE behaviour for NaN: <, <=, >, >= are all false when either
    // side is NaN. (`==` above compares every coefficient.) The scalar overload also serves nested
    // jets, where a plain Real converts to the inner T but not to the outer Jet.

    friend constexpr std::partial_ordering operator<=>(const Jet& a, const Jet& b) {
        return a.taylor[0] <=> b.taylor[0];
    }
    friend constexpr std::partial_ordering operator<=>(const Jet& a, const T& s) {
        return a.taylor[0] <=> s;
    }
};

namespace detail {

constexpr Real as_real(std::size_t n) { return static_cast<Real>(n); }

/// d/dε of a series, truncated: (a')_n = (n + 1) a_{n+1}; the top coefficient is lost (zero).
template <class T, std::size_t K> constexpr Jet<T, K> d_eps(const Jet<T, K>& a) {
    Jet<T, K> result;
    for (std::size_t n = 0; n < K; ++n) result.taylor[n] = as_real(n + 1) * a.taylor[n + 1];
    return result;
}

/// Antiderivative with given constant term: r_0 = c0, r_n = w_{n-1} / n. Only w_0..w_{K-1} are
/// used, which is exactly what d_eps keeps, so integrate(f(a0), d_eps(a) * f'(a)) is exact.
template <class T, std::size_t K>
constexpr Jet<T, K> integrate(const T& c0, const Jet<T, K>& w) {
    Jet<T, K> result(c0);
    for (std::size_t n = 1; n <= K; ++n) result.taylor[n] = w.taylor[n - 1] / as_real(n);
    return result;
}

/// sin and cos together: n s_n = sum_k k a_k c_{n-k},  n c_n = -sum_k k a_k s_{n-k}.
/// `Hyperbolic` gives sinh/cosh instead (the minus sign becomes a plus).
template <bool Hyperbolic, class T, std::size_t K>
constexpr void sin_cos(const Jet<T, K>& a, Jet<T, K>& s, Jet<T, K>& c) {
    using std::cos;
    using std::cosh;
    using std::sin;
    using std::sinh;
    if constexpr (Hyperbolic) {
        s = Jet<T, K>(sinh(a.taylor[0]));
        c = Jet<T, K>(cosh(a.taylor[0]));
    } else {
        s = Jet<T, K>(sin(a.taylor[0]));
        c = Jet<T, K>(cos(a.taylor[0]));
    }
    for (std::size_t n = 1; n <= K; ++n) {
        T sn{}, cn{};
        for (std::size_t k = 1; k <= n; ++k) {
            const T ka = as_real(k) * a.taylor[k];
            sn += ka * c.taylor[n - k];
            cn += ka * s.taylor[n - k];
        }
        s.taylor[n] = sn / as_real(n);
        if constexpr (Hyperbolic) {
            c.taylor[n] = cn / as_real(n);
        } else {
            c.taylor[n] = -cn / as_real(n);
        }
    }
}

} // namespace detail

// ---- Elementary functions -------------------------------------------------------------------
// Call them unqualified (`using std::sin; sin(x)`) in generic code so ADL finds these.

template <class T, std::size_t K> constexpr Jet<T, K> sin(const Jet<T, K>& a) {
    Jet<T, K> s, c;
    detail::sin_cos<false>(a, s, c);
    return s;
}

template <class T, std::size_t K> constexpr Jet<T, K> cos(const Jet<T, K>& a) {
    Jet<T, K> s, c;
    detail::sin_cos<false>(a, s, c);
    return c;
}

template <class T, std::size_t K> constexpr Jet<T, K> tan(const Jet<T, K>& a) {
    Jet<T, K> s, c;
    detail::sin_cos<false>(a, s, c);
    return s / c;
}

template <class T, std::size_t K> constexpr Jet<T, K> sinh(const Jet<T, K>& a) {
    Jet<T, K> s, c;
    detail::sin_cos<true>(a, s, c);
    return s;
}

template <class T, std::size_t K> constexpr Jet<T, K> cosh(const Jet<T, K>& a) {
    Jet<T, K> s, c;
    detail::sin_cos<true>(a, s, c);
    return c;
}

/// t = tanh(a): t' = a' (1 - t^2). With u = 1 - t^2, n t_n = sum_{k=1}^{n} k a_k u_{n-k}, and u_m
/// needs only t_0..t_m. (Not sinh/cosh, which overflows to inf/inf = NaN for |a_0| > ~710.)
template <class T, std::size_t K> constexpr Jet<T, K> tanh(const Jet<T, K>& a) {
    using std::tanh;
    Jet<T, K> t(tanh(a.taylor[0]));
    Jet<T, K> u; // 1 - t^2
    u.taylor[0] = T(1) - t.taylor[0] * t.taylor[0];
    for (std::size_t n = 1; n <= K; ++n) {
        T sum{};
        for (std::size_t k = 1; k <= n; ++k) sum += detail::as_real(k) * a.taylor[k] * u.taylor[n - k];
        t.taylor[n] = sum / detail::as_real(n);
        if (n < K) {
            T square{};
            for (std::size_t i = 0; i <= n; ++i) square += t.taylor[i] * t.taylor[n - i];
            u.taylor[n] = -square;
        }
    }
    return t;
}

/// e = exp(a): e' = a' e, i.e. n e_n = sum_{k=1}^{n} k a_k e_{n-k}.
template <class T, std::size_t K> constexpr Jet<T, K> exp(const Jet<T, K>& a) {
    using std::exp;
    Jet<T, K> e(exp(a.taylor[0]));
    for (std::size_t n = 1; n <= K; ++n) {
        T sum{};
        for (std::size_t k = 1; k <= n; ++k) sum += detail::as_real(k) * a.taylor[k] * e.taylor[n - k];
        e.taylor[n] = sum / detail::as_real(n);
    }
    return e;
}

/// log(a) = log(a_0) + integral of a'/a.
/// Domain edge: a_0 == 0 divides by zero (inf/NaN in every coefficient above the value).
template <class T, std::size_t K> constexpr Jet<T, K> log(const Jet<T, K>& a) {
    using std::log;
    return detail::integrate(T(log(a.taylor[0])), detail::d_eps(a) / a);
}

/// s = sqrt(a) solves s s = a: s_n = (a_n - sum_{k=1}^{n-1} s_k s_{n-k}) / (2 s_0).
/// Domain edge: a_0 == 0 divides by zero (inf/NaN above the value), e.g. on the polar axis if a
/// metric takes sqrt of something proportional to sin^2(theta).
template <class T, std::size_t K> constexpr Jet<T, K> sqrt(const Jet<T, K>& a) {
    using std::sqrt;
    Jet<T, K> s(sqrt(a.taylor[0]));
    for (std::size_t n = 1; n <= K; ++n) {
        T sum = a.taylor[n];
        for (std::size_t k = 1; k < n; ++k) sum -= s.taylor[k] * s.taylor[n - k];
        s.taylor[n] = sum / (Real(2) * s.taylor[0]);
    }
    return s;
}

/// a^r for a real exponent r.
///  * r == 0: the constant 1 (no 0 * inf at a_0 = 0).
///  * integer r: repeated squaring, exact and valid at a_0 = 0 and a_0 < 0.
///  * otherwise: p' = r p a'/a, i.e. p_n = 1/(n a_0) sum_{k=1}^{n} (r k - (n - k)) a_k p_{n-k}.
///    Domain edge: a_0 == 0 divides by zero (inf/NaN above the value).
template <class T, std::size_t K> constexpr Jet<T, K> pow(const Jet<T, K>& a, Real r) {
    using std::floor;
    using std::pow;
    if (r == 0) return Jet<T, K>(T(1));
    if (r == floor(r) && r >= -64 && r <= 64) {
        auto e = static_cast<long>(r < 0 ? -r : r);
        Jet<T, K> base = a, result(T(1));
        while (e > 0) {
            if (e & 1) result *= base;
            base *= base;
            e >>= 1;
        }
        return r < 0 ? T(1) / result : result;
    }
    Jet<T, K> p(T(pow(a.taylor[0], r)));
    for (std::size_t n = 1; n <= K; ++n) {
        T sum{};
        for (std::size_t k = 1; k <= n; ++k) {
            sum += (r * detail::as_real(k) - detail::as_real(n - k)) * a.taylor[k] * p.taylor[n - k];
        }
        p.taylor[n] = sum / (detail::as_real(n) * a.taylor[0]);
    }
    return p;
}

/// asin(a) = asin(a_0) + integral of a' / sqrt(1 - a^2).
/// Domain edge: |a_0| == 1 divides by zero (inf/NaN above the value); same for acos.
template <class T, std::size_t K> constexpr Jet<T, K> asin(const Jet<T, K>& a) {
    using std::asin;
    return detail::integrate(T(asin(a.taylor[0])), detail::d_eps(a) / sqrt(T(1) - a * a));
}

/// acos(a) = acos(a_0) - integral of a' / sqrt(1 - a^2).
template <class T, std::size_t K> constexpr Jet<T, K> acos(const Jet<T, K>& a) {
    using std::acos;
    return detail::integrate(T(acos(a.taylor[0])), -(detail::d_eps(a) / sqrt(T(1) - a * a)));
}

/// atan(a) = atan(a_0) + integral of a' / (1 + a^2).
template <class T, std::size_t K> constexpr Jet<T, K> atan(const Jet<T, K>& a) {
    using std::atan;
    return detail::integrate(T(atan(a.taylor[0])), detail::d_eps(a) / (T(1) + a * a));
}

/// atan2(y, x): the angle of the point (x, y), quadrant-aware.
/// atan2(y_0, x_0) + integral of (x y' - y x') / (x^2 + y^2).
template <class T, std::size_t K>
constexpr Jet<T, K> atan2(const Jet<T, K>& y, const Jet<T, K>& x) {
    using std::atan2;
    const Jet<T, K> w = (x * detail::d_eps(y) - y * detail::d_eps(x)) / (x * x + y * y);
    return detail::integrate(T(atan2(y.taylor[0], x.taylor[0])), w);
}

/// |a|. At a_0 == 0 the right-hand branch (+a) is taken, a valid one-sided choice.
template <class T, std::size_t K> constexpr Jet<T, K> abs(const Jet<T, K>& a) {
    return a.taylor[0] < T{} ? -a : a;
}

// ---- Predicates ------------------------------------------------------------------------------
// isnan / isinf / isfinite look at EVERY coefficient: a NaN or infinite higher coefficient on a
// finite value (sqrt at 0, the polar axis, ...) is exactly what these are meant to catch.
// signbit looks at the value only.

template <class T, std::size_t K> constexpr bool isnan(const Jet<T, K>& a) {
    using std::isnan;
    for (std::size_t n = 0; n <= K; ++n)
        if (isnan(a.taylor[n])) return true;
    return false;
}

template <class T, std::size_t K> constexpr bool isinf(const Jet<T, K>& a) {
    using std::isinf;
    for (std::size_t n = 0; n <= K; ++n)
        if (isinf(a.taylor[n])) return true;
    return false;
}

template <class T, std::size_t K> constexpr bool isfinite(const Jet<T, K>& a) {
    using std::isfinite;
    for (std::size_t n = 0; n <= K; ++n)
        if (!isfinite(a.taylor[n])) return false;
    return true;
}

template <class T, std::size_t K> constexpr bool signbit(const Jet<T, K>& a) {
    using std::signbit;
    return signbit(a.taylor[0]);
}

// ---- Piecewise-constant functions: all higher coefficients are 0 (the jumps are ignored) -------

template <class T, std::size_t K> constexpr Jet<T, K> floor(const Jet<T, K>& a) {
    using std::floor;
    return Jet<T, K>(T(floor(a.taylor[0])));
}

template <class T, std::size_t K> constexpr Jet<T, K> ceil(const Jet<T, K>& a) {
    using std::ceil;
    return Jet<T, K>(T(ceil(a.taylor[0])));
}

template <class T, std::size_t K> constexpr Jet<T, K> trunc(const Jet<T, K>& a) {
    using std::trunc;
    return Jet<T, K>(T(trunc(a.taylor[0])));
}

template <class T, std::size_t K> constexpr Jet<T, K> round(const Jet<T, K>& a) {
    using std::round;
    return Jet<T, K>(T(round(a.taylor[0])));
}

// ---- More one-argument functions ---------------------------------------------------------------

/// Same as abs (the std::fabs spelling).
template <class T, std::size_t K> constexpr Jet<T, K> fabs(const Jet<T, K>& a) {
    return abs(a);
}

/// cbrt(a), also for a_0 < 0 (as -pow(-a, 1/3)). Domain edge: a_0 == 0 (inf/NaN above the value).
template <class T, std::size_t K> constexpr Jet<T, K> cbrt(const Jet<T, K>& a) {
    const bool negative = a.taylor[0] < T{};
    const Jet<T, K> p = pow(negative ? -a : a, 1.0 / 3.0);
    return negative ? -p : p;
}

/// log10(a) = log(a) / log(10). Domain edge: a_0 == 0, as for log.
template <class T, std::size_t K> constexpr Jet<T, K> log10(const Jet<T, K>& a) {
    return log(a) / T(std::log(Real(10)));
}

// ---- Two-argument functions --------------------------------------------------------------------
// Each comes in three overloads: (Jet, Jet), (Jet, T) and (T, Jet), so that a plain constant can
// be passed without wrapping it, e.g. atan2(y, 1.0). The plain argument is a T, not a Jet, so it
// also works for nested jets (Jet<Jet<Real, 1>, 1> takes a Real through the inner Jet). The
// constant is treated as having all derivatives 0.

template <class T, std::size_t K>
constexpr Jet<T, K> atan2(const Jet<T, K>& y, std::type_identity_t<T> x) {
    return atan2(y, Jet<T, K>(x));
}
template <class T, std::size_t K>
constexpr Jet<T, K> atan2(std::type_identity_t<T> y, const Jet<T, K>& x) {
    return atan2(Jet<T, K>(y), x);
}

/// sqrt(a^2 + b^2). Unlike std::hypot this squares its arguments, so it can overflow for
/// |a|, |b| > ~1e154. Domain edge: (0, 0).
template <class T, std::size_t K>
constexpr Jet<T, K> hypot(const Jet<T, K>& a, const Jet<T, K>& b) {
    return sqrt(a * a + b * b);
}
template <class T, std::size_t K>
constexpr Jet<T, K> hypot(const Jet<T, K>& a, std::type_identity_t<T> b) {
    return hypot(a, Jet<T, K>(b));
}
template <class T, std::size_t K>
constexpr Jet<T, K> hypot(std::type_identity_t<T> a, const Jet<T, K>& b) {
    return hypot(Jet<T, K>(a), b);
}

/// a^b with both a variable: exp(b log a), so it needs a_0 > 0. For T = Real, a constant exponent
/// (all higher coefficients of b zero) is routed to pow(a, Real), which is also valid for a <= 0
/// (integer b) and at a_0 == 0.
template <class T, std::size_t K>
constexpr Jet<T, K> pow(const Jet<T, K>& a, const Jet<T, K>& b) {
    if constexpr (std::is_same_v<T, Real>) {
        bool constant = true;
        for (std::size_t n = 1; n <= K; ++n)
            if (b.taylor[n] != 0) constant = false;
        if (constant) return pow(a, b.taylor[0]);
    }
    return exp(b * log(a));
}
/// base^e for a plain base: exp(e log base). Domain edge: base <= 0.
template <class T, std::size_t K>
constexpr Jet<T, K> pow(std::type_identity_t<T> base, const Jet<T, K>& e) {
    using std::log;
    return exp(e * T(log(base)));
}

/// fmod(a, b) = a - b trunc(a / b), with trunc(a / b) treated as locally constant.
template <class T, std::size_t K> constexpr Jet<T, K> fmod(const Jet<T, K>& a, const Jet<T, K>& b) {
    using std::fmod;
    using std::trunc;
    const T q = trunc(a.taylor[0] / b.taylor[0]);
    Jet<T, K> result = a;
    for (std::size_t n = 1; n <= K; ++n) result.taylor[n] -= b.taylor[n] * q;
    result.taylor[0] = fmod(a.taylor[0], b.taylor[0]);
    return result;
}
template <class T, std::size_t K>
constexpr Jet<T, K> fmod(const Jet<T, K>& a, std::type_identity_t<T> b) {
    return fmod(a, Jet<T, K>(b));
}
template <class T, std::size_t K>
constexpr Jet<T, K> fmod(std::type_identity_t<T> a, const Jet<T, K>& b) {
    return fmod(Jet<T, K>(a), b);
}

/// |a| with the sign of b. The derivatives follow a (through abs) and ignore b.
template <class T, std::size_t K>
constexpr Jet<T, K> copysign(const Jet<T, K>& a, const Jet<T, K>& b) {
    const Jet<T, K> magnitude = abs(a);
    return signbit(b) ? -magnitude : magnitude;
}
template <class T, std::size_t K>
constexpr Jet<T, K> copysign(const Jet<T, K>& a, std::type_identity_t<T> b) {
    return copysign(a, Jet<T, K>(b));
}
template <class T, std::size_t K>
constexpr Jet<T, K> copysign(std::type_identity_t<T> a, const Jet<T, K>& b) {
    return copysign(Jet<T, K>(a), b);
}

/// Like std::fmin / std::fmax: a NaN value loses to a number. Ties return a.
/// (std::min / std::max also work on Jet, through the ordering operators.)
template <class T, std::size_t K> constexpr Jet<T, K> fmin(const Jet<T, K>& a, const Jet<T, K>& b) {
    if (b < a) return b;
    if (a <= a) return a; // a is not NaN
    return b;
}
template <class T, std::size_t K>
constexpr Jet<T, K> fmin(const Jet<T, K>& a, std::type_identity_t<T> b) {
    return fmin(a, Jet<T, K>(b));
}
template <class T, std::size_t K>
constexpr Jet<T, K> fmin(std::type_identity_t<T> a, const Jet<T, K>& b) {
    return fmin(Jet<T, K>(a), b);
}

template <class T, std::size_t K> constexpr Jet<T, K> fmax(const Jet<T, K>& a, const Jet<T, K>& b) {
    if (a < b) return b;
    if (a <= a) return a; // a is not NaN
    return b;
}
template <class T, std::size_t K>
constexpr Jet<T, K> fmax(const Jet<T, K>& a, std::type_identity_t<T> b) {
    return fmax(a, Jet<T, K>(b));
}
template <class T, std::size_t K>
constexpr Jet<T, K> fmax(std::type_identity_t<T> a, const Jet<T, K>& b) {
    return fmax(Jet<T, K>(a), b);
}

} // namespace bh
