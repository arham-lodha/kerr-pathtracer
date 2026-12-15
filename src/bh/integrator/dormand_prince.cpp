// Non-template parts of the Dormand-Prince integrator belong here. There are none yet, so this
// file is not in the bh_core source list in src/CMakeLists.txt; add it there when it has some.
//
// dopri5_step and trace_null are templates and are defined in dormand_prince.hpp, so that any
// SpacetimeAD works without a list of explicit instantiations.
#include <bh/integrator/dormand_prince.hpp>
