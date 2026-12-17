// Benchmark: geodesic_rhs, Kerr-Schild fast path vs the generic inverse_metric path
//
//   generic   geodesic_rhs(s, z, false): DualN<4> evaluation of the 16-entry g^{mn}, then
//             dx = g^{mn} p_n and dp_a = -1/2 (d_a g^{mn}) p_m p_n (a 4x4x4 contraction)
//   fast      geodesic_rhs(s, z, true):  DualN<4> evaluation of ks_data (f, l^m), then
//             dx = eta p - f (l.p) l and dp_a = +1/2 d_a (f (l.p)^2)
//
// on SchwarzschildKS, for two scalars: T = Real (what the integrator runs) and T = Dual<Real>
// (the flow itself differentiated, so the inner AD is DualN<Dual<Real>, 4>).
//
// Every result is compared with the generic path before timing, so a fast wrong answer cannot win.
// The switch is read from argc, so the compiler cannot constant-fold it and drop one branch.
// Build with the release preset: a Debug build measures nothing useful.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <random>
#include <vector>

#include "bh/integrator/hamiltonian.hpp"
#include "bh/math/dual.hpp"
#include "bh/spacetime/schwarzschild_ks.hpp"

namespace {

using bh::Dual;
using bh::PhaseSpaceState;
using bh::PhaseSpaceTangent;
using bh::Real;
using bh::SchwarzschildKS;
using std::size_t;

/// Stops the optimizer from discarding a result or hoisting the work out of the timing loop.
inline void keep(Real v) {
#if defined(__GNUC__) || defined(__clang__)
    asm volatile("" : : "g"(v) : "memory");
#else
    static volatile Real sink;
    sink = v;
#endif
}

inline Real scalar(Real v) { return v; }
inline Real scalar(const Dual<Real>& v) { return v.value + v.derivative; }

template <class T> Real checksum(const PhaseSpaceTangent<T>& d) {
    Real sum = 0;
    for (size_t mu = 0; mu < 4; ++mu) sum += scalar(d.dx[mu]) + scalar(d.dp[mu]);
    return sum;
}

/// Samples outside the horizon (r in [2.5, 25], M = 1) with arbitrary momenta. Not null: the
/// right-hand side holds for any H, and the cost does not depend on it.
std::vector<PhaseSpaceState<Real>> make_samples(size_t count) {
    std::mt19937_64 rng(12345);
    std::uniform_real_distribution<Real> radius(2.5, 25.0), coord(-1.0, 1.0), mom(-1.0, 1.0),
        time(-5.0, 5.0);
    std::vector<PhaseSpaceState<Real>> out(count);
    for (auto& s : out) {
        const Real dx = coord(rng), dy = coord(rng), dz = coord(rng);
        const Real norm = std::sqrt(dx * dx + dy * dy + dz * dz);
        const Real r = radius(rng);
        s.x = {{time(rng), r * dx / norm, r * dy / norm, r * dz / norm}};
        s.p = {{mom(rng), mom(rng), mom(rng), mom(rng)}};
    }
    return out;
}

/// Phase-space state with an outer Dual seeded along the coordinate chosen by the sample index,
/// so the outer derivative is nonzero and cannot be optimized away.
std::vector<PhaseSpaceState<Dual<Real>>> lift(const std::vector<PhaseSpaceState<Real>>& samples) {
    std::vector<PhaseSpaceState<Dual<Real>>> out(samples.size());
    for (size_t i = 0; i < samples.size(); ++i) {
        const size_t seed = i % 8;
        for (size_t m = 0; m < 4; ++m) {
            out[i].x[m] = Dual<Real>(samples[i].x[m], seed == m ? 1.0 : 0.0);
            out[i].p[m] = Dual<Real>(samples[i].p[m], seed == 4 + m ? 1.0 : 0.0);
        }
    }
    return out;
}

template <class T>
double time_ns_per_call(const SchwarzschildKS& s, const std::vector<PhaseSpaceState<T>>& samples,
                        bool fast, int trials) {
    double best = 1e300;
    for (int t = 0; t < trials; ++t) {
        const auto t0 = std::chrono::steady_clock::now();
        Real acc = 0;
        for (const auto& z : samples) acc += checksum(bh::geodesic_rhs(s, z, fast));
        keep(acc);
        const auto t1 = std::chrono::steady_clock::now();
        best = std::min(best, std::chrono::duration<double, std::nano>(t1 - t0).count() /
                                  static_cast<double>(samples.size()));
    }
    return best;
}

/// Worst |fast - generic| / (1 + |fast| + |generic|) over all samples and components.
template <class T>
Real worst_difference(const SchwarzschildKS& s, const std::vector<PhaseSpaceState<T>>& samples,
                      bool fast_on, bool fast_off) {
    Real worst = 0;
    const auto compare = [&](const T& a, const T& b) {
        const Real x = scalar(a), y = scalar(b);
        worst = std::max(worst, std::abs(x - y) / (1.0 + std::abs(x) + std::abs(y)));
    };
    for (const auto& z : samples) {
        const auto f = bh::geodesic_rhs(s, z, fast_on);
        const auto g = bh::geodesic_rhs(s, z, fast_off);
        for (size_t mu = 0; mu < 4; ++mu) {
            compare(f.dx[mu], g.dx[mu]);
            compare(f.dp[mu], g.dp[mu]);
        }
    }
    return worst;
}

template <class T>
bool run(const char* title, const SchwarzschildKS& s,
         const std::vector<PhaseSpaceState<T>>& samples, bool on, bool off, int trials) {
    std::printf("\n%s  (%zu points, best of %d trials)\n", title, samples.size(), trials);
    const Real worst = worst_difference(s, samples, on, off);
    std::printf("  verification: worst scaled difference fast vs generic = %.2e\n", worst);
    if (!(worst < 1e-12)) {
        std::printf("  FAILED verification, not timing\n");
        return false;
    }
    // Warm-up pass, then the timed trials (generic first, fast second, so neither benefits from
    // being the one that warmed the caches).
    time_ns_per_call(s, samples, off, 3);
    const double generic = time_ns_per_call(s, samples, off, trials);
    const double fast = time_ns_per_call(s, samples, on, trials);
    std::printf("  %-10s %10s %12s\n", "path", "ns/call", "vs generic");
    std::printf("  %-10s %10.1f %11.2fx\n", "generic", generic, 1.0);
    std::printf("  %-10s %10.1f %11.2fx\n", "fast", fast, generic / fast);
    return true;
}

} // namespace

int main(int argc, char**) {
    // argc >= 1 always, so these are (true, false) at run time but not at compile time.
    const bool on = argc >= 1;
    const bool off = argc < 1;

    const SchwarzschildKS s(1.0);
    const auto samples = make_samples(4096);
    const auto lifted = lift(samples);
    constexpr int kTrials = 200;

    bool ok = run("geodesic_rhs, T = Real", s, samples, on, off, kTrials);
    ok = run("geodesic_rhs, T = Dual<Real> (outer AD layer)", s, lifted, on, off, kTrials) && ok;
    return ok ? 0 : 1;
}
