# integrator/  (yours to write)

Empty on purpose. Geodesic integration lives here (PLAN.md §2.1, §8.1, M1):

- [ ] Hamiltonian geodesic equations
- [ ] Adaptive Dormand–Prince 5(4) with dense output
- [ ] Termination: horizon r₊(1+ε), escape radius, step/winding caps
- [ ] Diagnostics: null-condition and E, L_z, Q drift

To compile a new file, add it to the `add_library(bh_core ...)` list in
`src/CMakeLists.txt`.
