// Minkowski: the flat metric diag(-1, 1, 1, 1) in Cartesian coordinates. Everything here is known
// in closed form, so these tests double as a check of the Spacetime interface helpers
// (raise / lower / contract) and of the AD scalars: the metric is constant, so every derivative
// of it must be exactly zero.
#include <doctest/doctest.h>

#include <array>
#include <cstddef>

#include "bh/math/dual.hpp"
#include "bh/math/jets.hpp"
#include "bh/spacetime/minkowski.hpp"

namespace {

using bh::Covec4;
using bh::Dual;
using bh::Jet;
using bh::Minkowski;
using bh::Point4;
using bh::Real;
using bh::Vec4;
using std::size_t;

using J1 = Jet<Real, 1>;

constexpr std::array<Point4<Real>, 4> kPoints = {{
    {{0.0, 0.0, 0.0, 0.0}},
    {{0.0, 3.0, 4.0, 0.0}},
    {{7.0, -0.4, 2.2, 0.9}},
    {{-1.0, 10.0, -6.0, 3.3}},
}};

constexpr Real kEta[4][4] = {
    {-1.0, 0.0, 0.0, 0.0},
    {0.0, 1.0, 0.0, 0.0},
    {0.0, 0.0, 1.0, 0.0},
    {0.0, 0.0, 0.0, 1.0},
};

} // namespace

TEST_CASE("Minkowski: basic properties") {
    const Minkowski m(0.0);
    CHECK(Minkowski::chart == bh::Chart::MinkowskiCartesian);
    CHECK(m.mass() == 0.0);
    CHECK(m.horizon_radius() == 0.0);
    CHECK(Minkowski(2.5).mass() == 2.5); // stored as given, even though it plays no role in g
}

TEST_CASE("Minkowski: radius is the Euclidean distance and ignores t") {
    const Minkowski m(0.0);
    CHECK(m.radius({{0.0, 0.0, 0.0, 0.0}}) == 0.0);
    CHECK(m.radius({{0.0, 3.0, 4.0, 0.0}}) == doctest::Approx(5.0).epsilon(1e-15));
    CHECK(m.radius({{99.0, 3.0, 4.0, 0.0}}) == doctest::Approx(5.0).epsilon(1e-15));
    CHECK(m.radius({{0.0, 1.0, 2.0, 2.0}}) == doctest::Approx(3.0).epsilon(1e-15));
    CHECK(m.radius({{0.0, -1.0, -2.0, -2.0}}) == doctest::Approx(3.0).epsilon(1e-15));
}

TEST_CASE("Minkowski: Cartesian maps are the identity and round-trip exactly") {
    const Minkowski m(0.0);
    for (const auto& x : kPoints) {
        const auto c = m.to_cartesian(x);
        const auto back = m.from_cartesian(c);
        for (size_t mu = 0; mu < 4; ++mu) {
            CHECK(c[mu] == x[mu]);
            CHECK(back[mu] == x[mu]);
        }
    }
}

TEST_CASE("Minkowski: metric and inverse metric are diag(-1,1,1,1) at every point") {
    const Minkowski m(0.0);
    for (const auto& x : kPoints) {
        const auto g = m.metric(x);
        const auto g_inv = m.inverse_metric(x);
        for (size_t mu = 0; mu < 4; ++mu) {
            for (size_t nu = 0; nu < 4; ++nu) {
                CHECK(g(mu, nu) == kEta[mu][nu]);
                CHECK(g_inv(mu, nu) == kEta[mu][nu]);
            }
        }
    }
}

TEST_CASE("Minkowski: g g^-1 = identity") {
    const Minkowski m(0.0);
    const Point4<Real> x = kPoints[2];
    const auto g = m.metric(x);
    const auto g_inv = m.inverse_metric(x);
    for (size_t mu = 0; mu < 4; ++mu) {
        for (size_t nu = 0; nu < 4; ++nu) {
            Real sum = 0.0;
            for (size_t a = 0; a < 4; ++a) sum += g_inv(mu, a) * g(a, nu);
            CHECK(sum == (mu == nu ? 1.0 : 0.0));
        }
    }
}

TEST_CASE("Minkowski: lower and raise are inverse to each other") {
    const Minkowski m(0.0);
    const Point4<Real> x = kPoints[3];
    const auto g = m.metric(x);
    const auto g_inv = m.inverse_metric(x);

    const Vec4<Real> v{{1.5, -0.3, 2.0, 0.7}};
    const auto k = bh::lower(g, v);
    // Lowering flips only the sign of the time component.
    CHECK(k[0] == -v[0]);
    CHECK(k[1] == v[1]);
    CHECK(k[2] == v[2]);
    CHECK(k[3] == v[3]);

    const auto v2 = bh::raise(g_inv, k);
    for (size_t mu = 0; mu < 4; ++mu) CHECK(v2[mu] == v[mu]);
}

TEST_CASE("Minkowski: causal character of vectors") {
    const Minkowski m(0.0);
    const auto g = m.metric(kPoints[1]);
    auto norm2 = [&](const Vec4<Real>& v) { return bh::contract(bh::lower(g, v), v); };

    CHECK(norm2({{1.0, 0.0, 0.0, 0.0}}) == -1.0);                    // at rest: timelike
    CHECK(norm2({{1.0, 1.0, 0.0, 0.0}}) == 0.0);                     // light ray: null
    CHECK(norm2({{5.0, 3.0, 0.0, 4.0}}) == 0.0);                     // null in any direction
    CHECK(norm2({{1.0, 0.0, 0.0, 2.0}}) == 3.0);                     // faster than light: spacelike
    CHECK(norm2({{2.0, 1.0, 0.0, 0.0}}) == -3.0);                    // sublight: timelike
}

TEST_CASE("Minkowski: null covector has g^{mn} p_m p_n = 0 (the Hamiltonian vanishes)") {
    const Minkowski m(0.0);
    const auto g_inv = m.inverse_metric(kPoints[2]);
    // Photon with energy 1 moving along the unit vector n: p_mu = (-1, n).
    const Real n[3] = {0.6, 0.0, 0.8};
    const Covec4<Real> p{{-1.0, n[0], n[1], n[2]}};
    // 0.6^2 + 0.8^2 is not exactly 1 in floating point, hence the tolerance.
    CHECK(bh::contract(p, bh::raise(g_inv, p)) ==
          doctest::Approx(0.0).epsilon(1e-15).scale(1.0));
}

TEST_CASE("Minkowski: metric is constant, so Dual and Jet derivatives are exactly zero") {
    const Minkowski m(0.0);
    for (const auto& x : kPoints) {
        for (size_t a = 0; a < 4; ++a) {
            Point4<Dual<>> xd;
            Point4<J1> xj;
            for (size_t mu = 0; mu < 4; ++mu) {
                xd[mu] = (mu == a) ? Dual<>::variable(x[mu]) : Dual<>::constant(x[mu]);
                xj[mu] = (mu == a) ? J1::variable(x[mu]) : J1::constant(x[mu]);
            }
            const auto gd = m.metric(xd);
            const auto gid = m.inverse_metric(xd);
            const auto gj = m.metric(xj);
            const auto gij = m.inverse_metric(xj);
            for (size_t mu = 0; mu < 4; ++mu) {
                for (size_t nu = 0; nu < 4; ++nu) {
                    CHECK(gd(mu, nu).value == kEta[mu][nu]);
                    CHECK(gd(mu, nu).derivative == 0.0);
                    CHECK(gid(mu, nu).value == kEta[mu][nu]);
                    CHECK(gid(mu, nu).derivative == 0.0);
                    CHECK(gj(mu, nu).value() == kEta[mu][nu]);
                    CHECK(gj(mu, nu).derivative(1) == 0.0);
                    CHECK(gij(mu, nu).value() == kEta[mu][nu]);
                    CHECK(gij(mu, nu).derivative(1) == 0.0);
                }
            }
        }
    }
}

TEST_CASE("Minkowski: usable in constant expressions") {
    constexpr Minkowski m(0.0);
    constexpr auto g = m.metric(Point4<Real>{{0.0, 1.0, 2.0, 3.0}});
    static_assert(g(0, 0) == -1.0);
    static_assert(g(1, 1) == 1.0);
    static_assert(g(0, 1) == 0.0);
    static_assert(m.horizon_radius() == 0.0);
    CHECK(g(2, 2) == 1.0);
}
