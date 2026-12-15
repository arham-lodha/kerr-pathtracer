# Kerr path tracer

A physically based path tracer for scenes around a spinning (Kerr) black hole.
CPU-first, fp64, C++20. Design notes live in the project plan (`PLAN.md` in the
project files).

Status: **M0 scaffolding.** Build system, tests, CI and image output are in
place; the physics (`src/bh/spacetime/`, `src/bh/integrator/`) is still to be
written.

## Requirements

- CMake ≥ 3.24 and Ninja
- A C++20 compiler: AppleClang 15+ (Xcode 15), GCC 11+, Clang 15+, or MSVC 2022
- Internet access on first configure (doctest and stb are fetched automatically)

macOS: `brew install cmake ninja`. Ubuntu: `sudo apt install cmake ninja-build g++`.
Windows: install Visual Studio 2022 (C++ workload, includes CMake and Ninja) and
use the *x64 Native Tools* prompt.

## Build and test

```sh
cmake --preset release          # configure (once)
cmake --build --preset release  # build
ctest --preset release          # run unit tests

./build/release/apps/hello_render/hello_render hello.png
```

Presets (`CMakePresets.json`):

| Preset | What it is |
|---|---|
| `debug` | Debug build, asserts on |
| `release` | Optimised build for renders |
| `relwithdebinfo` | Optimised with symbols, for profiling |
| `asan` | Debug + AddressSanitizer/UBSan (macOS/Linux) |
| `ci` | Release with warnings as errors (what CI runs) |

Options (pass with `-D`): `BH_BUILD_TESTS`, `BH_BUILD_APPS`,
`BH_WARNINGS_AS_ERRORS`, `BH_ENABLE_SANITIZERS`, `BH_USE_EMBREE` (off; needs
Embree 4 installed).

## Layout

```
src/bh/
  config.hpp        bh::Real (= double), refuses to build with fast-math
  math/             forward-mode AD scalars: Dual, Jet<T,K> (higher order / nesting)
  image/            Image buffer, PNG/PPM writers (sRGB encode, no tone map)
  spacetime/        TODO: Spacetime interface, Minkowski, Schwarzschild, Kerr
  integrator/       TODO: geodesic integration (Dormand–Prince etc.)
apps/hello_render/  writes a gradient image (build smoke test)
tests/              doctest unit tests, one executable: bh_tests
cmake/              compiler flags and dependency fetching
```

## Adding code

- **New source file:** add it to `add_library(bh_core ...)` in `src/CMakeLists.txt`.
- **New test file:** create `tests/test_<thing>.cpp`, add it to `tests/CMakeLists.txt`.
  Each `TEST_CASE` shows up in `ctest` individually. Run one with
  `./build/debug/tests/bh_tests -tc="Schwarzschild*"`.
- **New executable:** copy `apps/hello_render/`, add it to `apps/CMakeLists.txt`.

## Floating-point policy

Renders must agree (within tolerance) between the M1 Mac, the Windows laptop,
and the x86 cluster. So all project code is built with:

- `-ffp-contract=off` (GCC/Clang; AppleClang otherwise fuses `a*b+c` into FMA),
  `/fp:precise` on MSVC
- never `-ffast-math` / `/fp:fast` (`config.hpp` stops the build if it's on)

Tests compare floats with tolerances (`doctest::Approx`), never `==`, except where two code
paths are meant to do bit-identical arithmetic (e.g. `Jet<T,1>` vs `Dual`); `-ffp-contract=off`
makes that a fair demand.
