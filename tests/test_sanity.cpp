// Sanity checks for the build environment itself.
#include <doctest/doctest.h>

#include <cmath>
#include <limits>

#include "bh/config.hpp"

TEST_CASE("Real is IEEE-754 double") {
    static_assert(sizeof(bh::Real) == 8);
    CHECK(std::numeric_limits<bh::Real>::is_iec559);
}

TEST_CASE("IEEE semantics are intact (no fast-math)") {
    // Under -ffast-math the compiler may assume NaN never occurs and fold
    // isnan() to false. This guards against flags sneaking in.
    volatile bh::Real zero = 0.0;
    const bh::Real nan = zero / zero;
    CHECK(std::isnan(nan));
    CHECK(nan != nan);
}

TEST_CASE("Example: comparing doubles with a tolerance") {
    // Template for physics tests: never compare floating point with ==.
    // doctest::Approx uses a relative epsilon; set it explicitly.
    const bh::Real pi = std::acos(-1.0);
    CHECK(3.0 * std::sqrt(3.0) == doctest::Approx(5.196152422706632).epsilon(1e-12));
    CHECK(std::sin(pi) == doctest::Approx(0.0).scale(1.0).epsilon(1e-15));
}
