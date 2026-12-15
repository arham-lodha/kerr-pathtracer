// Benchmark: ways to get the Hamiltonian's position gradient
//
//     dp_a = -1/2 (d_a g^{mn}) p_m p_n          (a = 0..3)
//
// from a generic inverse_metric<T>(x), which is what geodesic_rhs needs on every step.
//
//   naive     4 Dual passes, inverse_metric re-evaluated inside the (m, n) loops (64 evaluations)
//   dual x4   4 Dual passes, one evaluation per direction (the obvious hoist)
//   dual x3   same, skipping t (valid when the metric does not depend on t)
//   DualN<4>  one evaluation with 4 tangents
//   DualN<3>  one evaluation with 3 tangents, spatial only (same stationarity assumption)
//   Real      one plain evaluation of g^{mn}: the floor any gradient method is measured against
//
// Two fields: SchwarzschildKS (sqrt and divisions only) and a transcendental-heavy stand-in
// (sin, exp, sqrt, atan2) for what a Boyer-Lindquist metric costs. The stand-in is NOT a metric;
// it only has to be smooth, symmetric and t-independent.
//
// Every method is checked against `dual x4` on every point before timing, so a fast wrong answer
// cannot win. Build with the release preset: a Debug build measures nothing useful.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "bh/math/dual.hpp"
#include "bh/math/dual_n.hpp"
#include "bh/spacetime/schwarzschild_ks.hpp"

namespace {

using bh::Covec4;
using bh::Dual;
using bh::DualN;
using bh::InverseMetricComponents;
using bh::Point4;
using bh::Real;
using std::size_t;

using Grad4 = std::array<Real, 4>;

/// Stops the optimizer from discarding a result or hoisting the work out of the timing loop.
inline void keep(Real v) {
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : : "g"(v) : "memory");
#else
    static volatile Real sink;
    sink = v;
#endif
}

// ---- the fields ---------------------------------------------------------------------------

/// Smooth, symmetric, t-independent, with the transcendental calls a BL-style metric would make.
template <class T> InverseMetricComponents<T> toy_field(const Point4<T>& p) {
    using std::atan2;
    using std::exp;
    using std::sin;
    using std::sqrt;
    const T& x = p[1];
    const T& y = p[2];
    const T& z = p[3];
    const T r = sqrt(x * x + y * y + z * z);
    const T h = 1.0 / r;
    const T phi = atan2(y, x);
    const T s = sin(phi) * sin(z * h);

    InverseMetricComponents<T> f;
    f(0, 0) = -1.0 + 2.0 * h;
    f(1, 1) = 1.0 + x * x * h / (r * r);
    f(2, 2) = 1.0 + s * h;
    f(3, 3) = exp(-z * h) + r;
    f(0, 1) = f(1, 0) = x * h;
    f(0, 2) = f(2, 0) = y * h * s;
    f(0, 3) = f(3, 0) = z * h;
    f(1, 2) = f(2, 1) = x * y / (r * r);
    f(1, 3) = f(3, 1) = x * z * h;
    f(2, 3) = f(3, 2) = sqrt(1.0 + y * y * z * z);
    return f;
}

// ---- the methods --------------------------------------------------------------------------
// F is a callable: F(const Point4<T>&) -> InverseMetricComponents<T>, for any scalar T.

template <class F> Grad4 dp_naive(const F& F_, const Point4<Real>& x, const Covec4<Real>& p) {
    Grad4 dp{};
    Point4<Dual<>> xd;
    for (size_t mu = 0; mu < 4; ++mu) xd[mu] = Dual<>::constant(x[mu]);
    for (size_t a = 0; a < 4; ++a) {
        xd[a] = Dual<>::variable(x[a]);
        Real s = 0;
        for (size_t m = 0; m < 4; ++m)
            for (size_t n = 0; n < 4; ++n) s += F_(xd)(m, n).derivative * p[m] * p[n];
        dp[a] = -0.5 * s;
        xd[a] = Dual<>::constant(x[a]);
    }
    return dp;
}

template <class F>
Grad4 dp_dual(const F& F_, const Point4<Real>& x, const Covec4<Real>& p, size_t first_dir) {
    Grad4 dp{};
    Point4<Dual<>> xd;
    for (size_t mu = 0; mu < 4; ++mu) xd[mu] = Dual<>::constant(x[mu]);
    for (size_t a = first_dir; a < 4; ++a) {
        xd[a] = Dual<>::variable(x[a]);
        const auto g = F_(xd);
        Real s = 0;
        for (size_t m = 0; m < 4; ++m)
            for (size_t n = 0; n < 4; ++n) s += g(m, n).derivative * p[m] * p[n];
        dp[a] = -0.5 * s;
        xd[a] = Dual<>::constant(x[a]);
    }
    return dp;
}

/// One DualN<Real, N> evaluation. N = 4 seeds all coordinates; N = 3 seeds x, y, z only.
template <size_t N, class F>
Grad4 dp_dual_n(const F& F_, const Point4<Real>& x, const Covec4<Real>& p) {
    static_assert(N == 3 || N == 4);
    constexpr size_t offset = 4 - N; // 0: all four; 1: skip t
    Point4<DualN<Real, N>> xn;
    for (size_t mu = 0; mu < offset; ++mu) xn[mu] = DualN<Real, N>::constant(x[mu]);
    for (size_t mu = offset; mu < 4; ++mu) xn[mu] = DualN<Real, N>::variable(x[mu], mu - offset);
    const auto g = F_(xn);
    Grad4 dp{};
    for (size_t k = 0; k < N; ++k) {
        Real s = 0;
        for (size_t m = 0; m < 4; ++m)
            for (size_t n = 0; n < 4; ++n) s += g(m, n).grad[k] * p[m] * p[n];
        dp[k + offset] = -0.5 * s;
    }
    return dp;
}

/// The floor: just the metric, no derivatives.
template <class F> Grad4 g_only(const F& F_, const Point4<Real>& x, const Covec4<Real>& p) {
    const auto g = F_(x);
    Real s = 0;
    for (size_t m = 0; m < 4; ++m)
        for (size_t n = 0; n < 4; ++n) s += g(m, n) * p[m] * p[n];
    return {s, 0, 0, 0};
}

// ---- harness ------------------------------------------------------------------------------

struct Sample {
    Point4<Real> x;
    Covec4<Real> p;
};

std::vector<Sample> make_samples(size_t count) {
    std::mt19937_64 rng(12345);
    std::uniform_real_distribution<Real> radius(2.5, 25.0), coord(-1.0, 1.0), mom(-1.0, 1.0),
        time(-5.0, 5.0);
    std::vector<Sample> out(count);
    for (auto& s : out) {
        Real dx = coord(rng), dy = coord(rng), dz = coord(rng);
        const Real norm = std::sqrt(dx * dx + dy * dy + dz * dz);
        const Real r = radius(rng);
        s.x = {{time(rng), r * dx / norm, r * dy / norm, r * dz / norm}};
        s.p = {{mom(rng), mom(rng), mom(rng), mom(rng)}};
    }
    return out;
}

template <class Method>
double time_ns_per_call(const std::vector<Sample>& samples, const Method& method, int trials) {
    double best = 1e300;
    for (int t = 0; t < trials; ++t) {
        const auto t0 = std::chrono::steady_clock::now();
        Real acc = 0;
        for (const auto& s : samples) {
            const Grad4 dp = method(s.x, s.p);
            acc += dp[0] + dp[1] + dp[2] + dp[3];
        }
        keep(acc);
        const auto t1 = std::chrono::steady_clock::now();
        best = std::min(best, std::chrono::duration<double, std::nano>(t1 - t0).count() /
                                  static_cast<double>(samples.size()));
    }
    return best;
}

struct Row {
    const char* name;
    double ns;
};

template <class F> bool verify(const F& field, const std::vector<Sample>& samples) {
    Real worst = 0;
    for (const auto& s : samples) {
        const Grad4 ref = dp_dual(field, s.x, s.p, 0);
        const Grad4 got[] = {dp_naive(field, s.x, s.p), dp_dual(field, s.x, s.p, 1),
                             dp_dual_n<4>(field, s.x, s.p), dp_dual_n<3>(field, s.x, s.p)};
        for (const auto& g : got)
            for (size_t a = 0; a < 4; ++a) {
                const Real scale = std::max({std::abs(ref[a]), std::abs(g[a]), Real(1e-300)});
                worst = std::max(worst, std::abs(g[a] - ref[a]) / scale);
            }
    }
    std::printf("  verification: worst relative difference vs dual x4 = %.2e\n", worst);
    return worst < 1e-12;
}

template <class F>
bool run(const char* title, const F& field, const std::vector<Sample>& samples, int trials) {
    std::printf("\n%s  (%zu points, best of %d trials)\n", title, samples.size(), trials);
    if (!verify(field, samples)) {
        std::printf("  FAILED verification, not timing\n");
        return false;
    }
    const std::vector<Row> rows = {
        {"naive (64 evals)",
         time_ns_per_call(samples, [&](auto& x, auto& p) { return dp_naive(field, x, p); },
                          trials)},
        {"dual x4",
         time_ns_per_call(samples, [&](auto& x, auto& p) { return dp_dual(field, x, p, 0); },
                          trials)},
        {"dual x3 (skip t)",
         time_ns_per_call(samples, [&](auto& x, auto& p) { return dp_dual(field, x, p, 1); },
                          trials)},
        {"DualN<4>",
         time_ns_per_call(samples, [&](auto& x, auto& p) { return dp_dual_n<4>(field, x, p); },
                          trials)},
        {"DualN<3> (skip t)",
         time_ns_per_call(samples, [&](auto& x, auto& p) { return dp_dual_n<3>(field, x, p); },
                          trials)},
        {"Real (g only)",
         time_ns_per_call(samples, [&](auto& x, auto& p) { return g_only(field, x, p); }, trials)},
    };
    const double base = rows[1].ns; // dual x4
    std::printf("  %-20s %10s %12s\n", "method", "ns/call", "vs dual x4");
    for (const auto& r : rows)
        std::printf("  %-20s %10.1f %11.2fx\n", r.name, r.ns, base / r.ns);
    return true;
}

} // namespace

int main(int argc, char** argv) {
#ifndef NDEBUG
    std::printf("WARNING: built without NDEBUG (Debug?). The numbers below are not meaningful;\n"
                "         use: cmake --preset release && cmake --build --preset release\n");
#endif
    const size_t count = (argc > 1) ? static_cast<size_t>(std::atoll(argv[1])) : 20000;
    const int trials = (argc > 2) ? std::atoi(argv[2]) : 15;
    const auto samples = make_samples(count);

    const bh::SchwarzschildKS schwarzschild(1.0);
    const auto schw = [&](const auto& x) { return schwarzschild.inverse_metric(x); };
    const auto toy = [](const auto& x) { return toy_field(x); };

    bool ok = true;
    ok &= run("SchwarzschildKS::inverse_metric", schw, samples, trials);
    ok &= run("transcendental-heavy toy field", toy, samples, trials);
    return ok ? 0 : 1;
}
