// Non-template parts of the Dormand-Prince integrator belong here; add this file to bh_core in
// src/CMakeLists.txt once it contains some.
//
// dopri5_step and trace_null are templates, so their definitions must be visible to every caller:
// they go in dormand_prince.hpp (or an .inl it includes), not in this file. Redeclaring them here
// with a different template head would create a second, unconstrained overload.
#include <bh/integrator/dormand_prince.hpp>
