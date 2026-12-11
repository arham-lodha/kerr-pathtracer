#pragma once
// Project-wide configuration. Include this (directly or indirectly) everywhere.

// Reproducibility across arm64 / x86-64 depends on IEEE semantics.
// -ffast-math (or /fp:fast) silently breaks that, so refuse to build with it.
#if defined(__FAST_MATH__)
#error "Do not build with -ffast-math: results must be reproducible across platforms."
#endif
#if defined(_MSC_VER) && defined(_M_FP_FAST)
#error "Do not build with /fp:fast: results must be reproducible across platforms."
#endif

namespace bh {

/// Scalar type for all physics (geodesics, metric, tetrads). fp64 everywhere
/// on the CPU reference path; see PLAN.md §8.4.
using Real = double;

} // namespace bh
