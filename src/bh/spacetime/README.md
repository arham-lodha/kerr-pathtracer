# spacetime/  (yours to write)

Empty on purpose. This is where the `Spacetime` interface and the metrics go
(PLAN.md §2.1, §8.1, milestone M0/M1):

- [x] `Spacetime` interface skeleton: types + concept in `spacetime.hpp`
      (still to do: `raise`/`lower`/`contract`, `bh::Dual` for AD)
- [ ] Minkowski (first test target: straight lines)
- [ ] Schwarzschild (weak-field deflection 4M/b, critical b = 3√3 M)
- [ ] Kerr in Kerr–Schild coordinates
- [ ] Kerr in Boyer–Lindquist (independent cross-check)

To compile a new file, add it to the `add_library(bh_core ...)` list in
`src/CMakeLists.txt`. Use `bh::Real` from `bh/config.hpp` for scalars.
