#pragma once

#include <bh/spacetime/spacetime.hpp>

namespace bh {

class SchwarzschildKS {
  private:
    Real mass_{};

  public:
    static constexpr Chart chart = Chart::KerrSchildCartesian;

    explicit constexpr SchwarzschildKS(Real mass) noexcept : mass_(mass) {}

    constexpr Real mass() const noexcept { return mass_; }

    template <class T> T radius(const Point4<T>& x) const noexcept {
        // In Schwarzschild, the radius is just the Euclidean distance from the origin in spatial
        // coordinates.
        using std::sqrt;
        return sqrt(x[1] * x[1] + x[2] * x[2] + x[3] * x[3]);
    }

    constexpr Real horizon_radius() const noexcept { return 2.0 * mass_; }

    constexpr Point4<Real> to_cartesian(const Point4<Real>& x) const noexcept { return x; }
    constexpr Point4<Real> from_cartesian(const Point4<Real>& x_cart) const noexcept {
        return x_cart;
    }

    template <class T> constexpr MetricComponents<T> metric(const Point4<T>& x) const noexcept {
        const T r2 = x[1] * x[1] + x[2] * x[2] + x[3] * x[3];

        using std::sqrt;
        const T r = sqrt(r2);

        const T two_H = 2.0 * mass_ / r;
        const Covec4<T> l{T(1.0), x[1] / r, x[2] / r, x[3] / r}; // l_mu

        MetricComponents<T> g{};
        g(0, 0) = -1.0;
        g(1, 1) = 1.0;
        g(2, 2) = 1.0;
        g(3, 3) = 1.0;

        for (std::size_t mu = 0; mu < 4; ++mu) {
            for (std::size_t nu = 0; nu < 4; ++nu) {
                g(mu, nu) += two_H * l[mu] * l[nu];
            }
        }

        return g;
    }
    template <class T>
    constexpr InverseMetricComponents<T> inverse_metric(const Point4<T>& x) const noexcept {
        const T r2 = x[1] * x[1] + x[2] * x[2] + x[3] * x[3];

        using std::sqrt;
        const T r = sqrt(r2);

        const T two_H = 2.0 * mass_ / r;
        const Vec4<T> l{T(-1.0), x[1] / r, x[2] / r, x[3] / r}; // l^mu = eta^{mu nu} l_nu

        InverseMetricComponents<T> g_inv{};
        g_inv(0, 0) = -1.0;
        g_inv(1, 1) = 1.0;
        g_inv(2, 2) = 1.0;
        g_inv(3, 3) = 1.0;

        for (std::size_t mu = 0; mu < 4; ++mu) {
            for (std::size_t nu = 0; nu < 4; ++nu) {
                g_inv(mu, nu) -= two_H * l[mu] * l[nu];
            }
        }

        return g_inv;
    }

    template <class T> constexpr KSData<T> ks_data(const Point4<T>& x) const noexcept {
        const T r2 = x[1] * x[1] + x[2] * x[2] + x[3] * x[3];

        using std::sqrt;
        const T r = sqrt(r2);

        const T two_H = 2.0 * mass_ / r;
        const Vec4<T> l{T(-1.0), x[1] / r, x[2] / r, x[3] / r}; // l^mu = eta^{mu nu} l_nu

        return {two_H, l};
    }
};

static_assert(Spacetime<SchwarzschildKS>, "SchwarzschildKS does not satisfy the Spacetime concept");
static_assert(SpacetimeAD<SchwarzschildKS>,
              "SchwarzschildKS does not satisfy the SpacetimeAD concept");
static_assert(KerrSchildForm<SchwarzschildKS>,
              "SchwarzschildKS does not satisfy the KerrSchildForm concept");

static_assert(KerrSchildFormAD<SchwarzschildKS>,
              "SchwarzschildKS does not satisfy the KerrSchildFormAD concept");
} // namespace bh
