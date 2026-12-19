// Compile-time checks that the Spacetime concept accepts and rejects what it
// should. The probe types only *declare* their members (concepts check
// declarations, never call them), so there is no physics here.
#include <doctest/doctest.h>

#include <type_traits>

#include "bh/spacetime/spacetime.hpp"

namespace {

using bh::Chart;
using bh::InverseMetricComponents;
using bh::MetricComponents;
using bh::Point4;
using bh::Real;

// Has every required member.
struct CompleteProbe {
    static constexpr Chart chart = Chart::KerrSchildCartesian;
    Real mass() const;
    Real horizon_radius() const;
    template <class T> T radius(const Point4<T>& x) const;
    template <class T> MetricComponents<T> metric(const Point4<T>& x) const;
    template <class T> InverseMetricComponents<T> inverse_metric(const Point4<T>& x) const;
    Point4<Real> to_cartesian(const Point4<Real>& x) const;
    Point4<Real> from_cartesian(const Point4<Real>& x) const;
};

// Missing inverse_metric.
struct NoInverseProbe {
    static constexpr Chart chart = Chart::MinkowskiCartesian;
    Real mass() const;
    Real horizon_radius() const;
    Real radius(const Point4<Real>& x) const;
    MetricComponents<Real> metric(const Point4<Real>& x) const;
    Point4<Real> to_cartesian(const Point4<Real>& x) const;
    Point4<Real> from_cartesian(const Point4<Real>& x) const;
};

// Index mix-up: metric returns the upper-index type.
struct SwappedIndicesProbe {
    static constexpr Chart chart = Chart::BoyerLindquist;
    Real mass() const;
    Real horizon_radius() const;
    Real radius(const Point4<Real>& x) const;
    InverseMetricComponents<Real> metric(const Point4<Real>& x) const;
    InverseMetricComponents<Real> inverse_metric(const Point4<Real>& x) const;
    Point4<Real> to_cartesian(const Point4<Real>& x) const;
    Point4<Real> from_cartesian(const Point4<Real>& x) const;
};

// Satisfies Spacetime, but its metric functions only accept Real: not usable with AD.
struct RealOnlyProbe {
    static constexpr Chart chart = Chart::MinkowskiCartesian;
    Real mass() const;
    Real horizon_radius() const;
    Real radius(const Point4<Real>& x) const;
    MetricComponents<Real> metric(const Point4<Real>& x) const;
    InverseMetricComponents<Real> inverse_metric(const Point4<Real>& x) const;
    Point4<Real> to_cartesian(const Point4<Real>& x) const;
    Point4<Real> from_cartesian(const Point4<Real>& x) const;
};

static_assert(bh::Spacetime<CompleteProbe>);
static_assert(bh::SpacetimeAD<CompleteProbe>);
static_assert(bh::Spacetime<RealOnlyProbe>);
static_assert(!bh::SpacetimeAD<RealOnlyProbe>);
static_assert(!bh::SpacetimeAD<NoInverseProbe>);
static_assert(!bh::Spacetime<NoInverseProbe>);
static_assert(!bh::Spacetime<SwappedIndicesProbe>);

// Vectors and covectors are distinct types.
static_assert(!std::is_same_v<bh::Vec4<Real>, bh::Covec4<Real>>);
static_assert(!std::is_convertible_v<bh::Vec4<Real>, bh::Covec4<Real>>);
static_assert(!std::is_same_v<bh::Point4<Real>, bh::Vec4<Real>>);
static_assert(!std::is_convertible_v<bh::Covec4<Real>, bh::Vec4<Real>>);
static_assert(!std::is_same_v<MetricComponents<Real>, InverseMetricComponents<Real>>);
static_assert(!std::is_convertible_v<MetricComponents<Real>, InverseMetricComponents<Real>>);

} // namespace

TEST_CASE("Spacetime component types default to zero and index correctly") {
    bh::Covec4<Real> p;
    for (std::size_t mu = 0; mu < 4; ++mu) CHECK(p[mu] == 0.0);
    p[0] = -1.0;
    CHECK(p[0] == -1.0);

    InverseMetricComponents<Real> g_inv;
    g_inv(1, 2) = 3.0;
    CHECK(g_inv(1, 2) == 3.0);
    CHECK(g_inv(2, 1) == 0.0); // storage is a plain 4x4; symmetry is the writer's job
}
