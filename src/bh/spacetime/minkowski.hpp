#pragma once

#include "bh/spacetime/spacetime.hpp"

// Normal everyday Minkowski spacetime, with Cartesian coordinates (t, x, y, z) and metric diag(-1,
// 1, 1, 1).

namespace bh {

class Minkowski {
  private:
    Real mass_{};

  public:
    static constexpr Chart chart = Chart::MinkowskiCartesian;

    explicit constexpr Minkowski(Real mass) noexcept : mass_(mass) {}

    constexpr Real mass() const noexcept { return mass_; }

    constexpr Real radius(Point4<Real> x) const noexcept {
        // In Minkowski, the radius is just the Euclidean distance from the origin in spatial
        // coordinates.
        return std::sqrt(x[1] * x[1] + x[2] * x[2] + x[3] * x[3]);
    }

    constexpr Real horizon_radius() const noexcept { return 0.0; }

    constexpr Point4<Real> to_cartesian(const Point4<Real>& x) const noexcept { return x; }
    constexpr Point4<Real> from_cartesian(const Point4<Real>& x_cart) const noexcept {
        return x_cart;
    }

    template <class T> constexpr MetricComponents<T> metric(const Point4<T>&) const noexcept {
        MetricComponents<T> g{};
        g(0, 0) = -1.0;
        g(1, 1) = 1.0;
        g(2, 2) = 1.0;
        g(3, 3) = 1.0;
        return g;
    }

    template <class T>
    constexpr InverseMetricComponents<T> inverse_metric(const Point4<T>&) const noexcept {
        InverseMetricComponents<T> g_inv{};
        g_inv(0, 0) = -1.0;
        g_inv(1, 1) = 1.0;
        g_inv(2, 2) = 1.0;
        g_inv(3, 3) = 1.0;
        return g_inv;
    }
};

static_assert(Spacetime<Minkowski>, "Minkowski does not satisfy the Spacetime concept");
static_assert(SpacetimeAD<Minkowski>, "Minkowski does not satisfy the SpacetimeAD concept");

} // namespace bh
