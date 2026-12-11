# Notes for Claude

Division of labor agreed with the owner: **the owner writes all physics,
integrator and renderer code himself** (it's a learning project). Claude does
build/CI/test-harness boilerplate, tooling, reviews, and explanations.

Do not implement anything in `src/bh/spacetime/` or `src/bh/integrator/`, or
any metric, geodesic, tetrad, BSDF or rendering logic, unless explicitly asked
in that conversation. Explaining, reviewing and writing tests *for* his code is
fine.

Build: `cmake --preset debug && cmake --build --preset debug && ctest --preset debug`.
Keep `-ffp-contract=off`, no fast-math, fp64 (`bh::Real`) for physics.
