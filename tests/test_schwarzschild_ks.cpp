// Schwarzschild in ingoing Kerr-Schild Cartesian coordinates:
//
//   g_{mn} = eta_{mn} + (2M/r) l_m l_n,   l_m = (1, x/r, y/r, z/r)   (lower index)
//   g^{mn} = eta^{mn} - (2M/r) l^m l^n,   l^m = eta^{mn} l_n = (-1, x/r, y/r, z/r)
//
// l is null for both eta and g, which is why the inverse is exactly this simple. Checks are
// grouped as: closed-form values, algebraic identities the metric must satisfy (g g^-1 = 1,
// det g = -1, ingoing rays are null, spherical symmetry), and automatic differentiation against
// finite differences and against the identity d(g^-1) = -g^-1 (dg) g^-1.
#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <cstddef>
#include <utility>

#include "bh/math/dual.hpp"
#include "bh/math/jets.hpp"
#include "bh/spacetime/schwarzschild_ks.hpp"

namespace {

using bh::Dual;
using bh::InverseMetricComponents;
using bh::Jet;
using bh::MetricComponents;
using bh::Point4;
using bh::Real;
using bh::SchwarzschildKS;
using bh::Vec4;
using std::size_t;

using J1 = Jet<Real, 1>;

constexpr Real kM = 1.0; // horizon at r = 2

// Outside the horizon (r = 6, 5, 7, 18.4...) and inside it (r = sqrt(3) < 2): Kerr-Schild is
// regular across the horizon, so the algebra must hold there too.
constexpr std::array<Point4<Real>, 6> kPoints = {{
    {{0.0, 6.0, 0.0, 0.0}},
    {{0.0, 3.0, 4.0, 0.0}},
    {{1.0, -2.0, 3.0, 6.0}},
    {{-4.0, 10.0, -6.0, 3.3}},
    {{0.0, 1.0, 1.0, 1.0}},
    {{0.0, 0.0, 0.0, 30.0}},
}};

constexpr Real kEta[4][4] = {
    {-1.0, 0.0, 0.0, 0.0},
    {0.0, 1.0, 0.0, 0.0},
    {0.0, 0.0, 1.0, 0.0},
    {0.0, 0.0, 0.0, 1.0},
};

Real radius_of(const Point4<Real>& x) { return std::sqrt(x[1] * x[1] + x[2] * x[2] + x[3] * x[3]); }

/// (g * g_inv)^m_n as a plain 4x4.
std::array<std::array<Real, 4>, 4> product(const MetricComponents<Real>& g,
                                           const InverseMetricComponents<Real>& g_inv) {
    std::array<std::array<Real, 4>, 4> out{};
    for (size_t m = 0; m < 4; ++m)
        for (size_t n = 0; n < 4; ++n)
            for (size_t a = 0; a < 4; ++a) out[m][n] += g(m, a) * g_inv(a, n);
    return out;
}

/// Determinant of a 4x4 by Gaussian elimination with partial pivoting.
Real determinant(const MetricComponents<Real>& g) {
    std::array<std::array<Real, 4>, 4> a{};
    for (size_t m = 0; m < 4; ++m)
        for (size_t n = 0; n < 4; ++n) a[m][n] = g(m, n);
    Real det = 1.0;
    for (size_t col = 0; col < 4; ++col) {
        size_t pivot = col;
        for (size_t row = col + 1; row < 4; ++row)
            if (std::abs(a[row][col]) > std::abs(a[pivot][col])) pivot = row;
        if (a[pivot][col] == 0.0) return 0.0;
        if (pivot != col) {
            std::swap(a[pivot], a[col]);
            det = -det;
        }
        det *= a[col][col];
        for (size_t row = col + 1; row < 4; ++row) {
            const Real f = a[row][col] / a[col][col];
            for (size_t k = col; k < 4; ++k) a[row][k] -= f * a[col][k];
        }
    }
    return det;
}

Real norm2(const MetricComponents<Real>& g, const Vec4<Real>& v) {
    return bh::contract(bh::lower(g, v), v);
}

} // namespace

// ---------------------------------------------------------------------------
// Closed-form values
// ---------------------------------------------------------------------------

TEST_CASE("SchwarzschildKS: basic properties") {
    const SchwarzschildKS s(kM);
    CHECK(SchwarzschildKS::chart == bh::Chart::KerrSchildCartesian);
    CHECK(s.mass() == kM);
    CHECK(s.horizon_radius() == 2.0 * kM);
    CHECK(SchwarzschildKS(0.37).horizon_radius() == doctest::Approx(0.74).epsilon(1e-15));
}

TEST_CASE("SchwarzschildKS: radius is the Euclidean distance and ignores t") {
    const SchwarzschildKS s(kM);
    CHECK(s.radius<Real>({{0.0, 3.0, 4.0, 0.0}}) == doctest::Approx(5.0).epsilon(1e-15));
    CHECK(s.radius<Real>({{50.0, 3.0, 4.0, 0.0}}) == doctest::Approx(5.0).epsilon(1e-15));
    CHECK(s.radius<Real>({{0.0, -1.0, -2.0, 2.0}}) == doctest::Approx(3.0).epsilon(1e-15));
}

TEST_CASE("SchwarzschildKS: radius with a DualN point has gradient x_i / r (and none in t)") {
    const SchwarzschildKS s(kM);
    const Real v[4] = {2.0, 3.0, -4.0, 12.0}; // r = 13
    bh::Point4<bh::DualN<Real, 4>> x;
    for (size_t a = 0; a < 4; ++a) {
        x[a] = bh::DualN<Real, 4>::variable(v[a], a);
    }
    const bh::DualN<Real, 4> r = s.radius(x);
    CHECK(r.value == doctest::Approx(13.0).epsilon(1e-15));
    CHECK(r.grad[0] == 0.0);
    for (size_t i = 1; i < 4; ++i) {
        CHECK(r.grad[i] == doctest::Approx(v[i] / 13.0).epsilon(1e-14));
    }
}

TEST_CASE("SchwarzschildKS: Cartesian maps are the identity") {
    const SchwarzschildKS s(kM);
    for (const auto& x : kPoints) {
        const auto c = s.to_cartesian(x);
        const auto back = s.from_cartesian(c);
        for (size_t mu = 0; mu < 4; ++mu) {
            CHECK(c[mu] == x[mu]);
            CHECK(back[mu] == x[mu]);
        }
    }
}

TEST_CASE("SchwarzschildKS: metric components match the Kerr-Schild formula") {
    const SchwarzschildKS s(kM);
    for (const auto& x : kPoints) {
        const auto g = s.metric(x);
        const Real r = radius_of(x);
        const Real h = 2.0 * kM / r;
        const Real n[3] = {x[1] / r, x[2] / r, x[3] / r};

        CHECK(g(0, 0) == doctest::Approx(-1.0 + h).epsilon(1e-14));
        for (size_t i = 0; i < 3; ++i) {
            CHECK(g(0, i + 1) == doctest::Approx(h * n[i]).epsilon(1e-14).scale(1.0));
            CHECK(g(i + 1, 0) == doctest::Approx(h * n[i]).epsilon(1e-14).scale(1.0));
            for (size_t j = 0; j < 3; ++j) {
                const Real expected = (i == j ? 1.0 : 0.0) + h * n[i] * n[j];
                CHECK(g(i + 1, j + 1) == doctest::Approx(expected).epsilon(1e-14).scale(1.0));
            }
        }
    }
}

TEST_CASE("SchwarzschildKS: inverse metric components match the Kerr-Schild formula") {
    // g^{mn} = eta^{mn} - h l^m l^n with l^m = (-1, n): note the sign of the g^{0i} block is
    // opposite to what l_m = (1, n) would give. That is the easy one to get wrong.
    const SchwarzschildKS s(kM);
    for (const auto& x : kPoints) {
        const auto g_inv = s.inverse_metric(x);
        const Real r = radius_of(x);
        const Real h = 2.0 * kM / r;
        const Real n[3] = {x[1] / r, x[2] / r, x[3] / r};

        CHECK(g_inv(0, 0) == doctest::Approx(-1.0 - h).epsilon(1e-14));
        for (size_t i = 0; i < 3; ++i) {
            CHECK(g_inv(0, i + 1) == doctest::Approx(h * n[i]).epsilon(1e-14).scale(1.0));
            CHECK(g_inv(i + 1, 0) == doctest::Approx(h * n[i]).epsilon(1e-14).scale(1.0));
            for (size_t j = 0; j < 3; ++j) {
                const Real expected = (i == j ? 1.0 : 0.0) - h * n[i] * n[j];
                CHECK(g_inv(i + 1, j + 1) ==
                      doctest::Approx(expected).epsilon(1e-14).scale(1.0));
            }
        }
    }
}

TEST_CASE("SchwarzschildKS: metric tends to Minkowski far away") {
    const SchwarzschildKS s(kM);
    const Point4<Real> far{{0.0, 3.0e8, 4.0e8, 0.0}}; // r = 5e8
    const auto g = s.metric(far);
    const auto g_inv = s.inverse_metric(far);
    for (size_t m = 0; m < 4; ++m) {
        for (size_t n = 0; n < 4; ++n) {
            CHECK(g(m, n) == doctest::Approx(kEta[m][n]).epsilon(1e-8).scale(1.0));
            CHECK(g_inv(m, n) == doctest::Approx(kEta[m][n]).epsilon(1e-8).scale(1.0));
        }
    }
}

TEST_CASE("SchwarzschildKS: zero mass is exactly Minkowski") {
    const SchwarzschildKS s(0.0);
    for (const auto& x : kPoints) {
        const auto g = s.metric(x);
        const auto g_inv = s.inverse_metric(x);
        for (size_t m = 0; m < 4; ++m) {
            for (size_t n = 0; n < 4; ++n) {
                CHECK(g(m, n) == kEta[m][n]);
                CHECK(g_inv(m, n) == kEta[m][n]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Algebraic identities
// ---------------------------------------------------------------------------

TEST_CASE("SchwarzschildKS: metric and inverse metric are symmetric") {
    const SchwarzschildKS s(kM);
    for (const auto& x : kPoints) {
        const auto g = s.metric(x);
        const auto g_inv = s.inverse_metric(x);
        for (size_t m = 0; m < 4; ++m) {
            for (size_t n = 0; n < m; ++n) {
                // Not bit-identical: (h l_m) l_n and (h l_n) l_m round differently.
                CHECK(g(m, n) == doctest::Approx(g(n, m)).epsilon(1e-15).scale(1.0));
                CHECK(g_inv(m, n) == doctest::Approx(g_inv(n, m)).epsilon(1e-15).scale(1.0));
            }
        }
    }
}

TEST_CASE("SchwarzschildKS: g g^-1 = identity, inside and outside the horizon") {
    const SchwarzschildKS s(kM);
    for (const auto& x : kPoints) {
        const auto id = product(s.metric(x), s.inverse_metric(x));
        for (size_t m = 0; m < 4; ++m)
            for (size_t n = 0; n < 4; ++n)
                CHECK(id[m][n] == doctest::Approx(m == n ? 1.0 : 0.0).epsilon(1e-13).scale(1.0));
    }
}

TEST_CASE("SchwarzschildKS: det g = -1 (a Kerr-Schild property), also inside the horizon") {
    const SchwarzschildKS s(kM);
    for (const auto& x : kPoints) {
        CHECK(determinant(s.metric(x)) == doctest::Approx(-1.0).epsilon(1e-13));
    }
}

TEST_CASE("SchwarzschildKS: g_tt vanishes on the horizon and changes sign across it") {
    const SchwarzschildKS s(kM);
    const Real r_h = s.horizon_radius();
    CHECK(s.metric(Point4<Real>{{0.0, r_h, 0.0, 0.0}})(0, 0) == doctest::Approx(0.0).scale(1.0).epsilon(1e-15));
    CHECK(s.metric(Point4<Real>{{0.0, 0.0, 1.5 * r_h, 0.0}})(0, 0) < 0.0); // outside: d/dt timelike
    CHECK(s.metric(Point4<Real>{{0.0, 0.0, 0.0, 0.5 * r_h}})(0, 0) > 0.0); // inside: d/dt spacelike
}

TEST_CASE("SchwarzschildKS: the metric stays finite across the horizon") {
    // The point of Kerr-Schild coordinates over Schwarzschild's: nothing blows up at r = 2M.
    const SchwarzschildKS s(kM);
    for (Real r : {2.5, 2.01, 2.0, 1.99, 1.5}) {
        const Point4<Real> x{{0.0, r, 0.0, 0.0}};
        const auto g = s.metric(x);
        const auto g_inv = s.inverse_metric(x);
        for (size_t m = 0; m < 4; ++m) {
            for (size_t n = 0; n < 4; ++n) {
                CHECK(std::isfinite(g(m, n)));
                CHECK(std::isfinite(g_inv(m, n)));
            }
        }
    }
}

TEST_CASE("SchwarzschildKS: radial ingoing light rays are null, outgoing ones are not") {
    // The ingoing family is dt = -dr: k^m = (1, -n). With l_m = (1, n) it is the ingoing
    // principal null direction, and this holds at any r, including inside the horizon.
    const SchwarzschildKS s(kM);
    for (const auto& x : kPoints) {
        const auto g = s.metric(x);
        const Real r = radius_of(x);
        const Vec4<Real> in{{1.0, -x[1] / r, -x[2] / r, -x[3] / r}};
        const Vec4<Real> out{{1.0, x[1] / r, x[2] / r, x[3] / r}};
        CHECK(norm2(g, in) == doctest::Approx(0.0).epsilon(1e-13).scale(1.0));
        CHECK(norm2(g, out) == doctest::Approx(8.0 * kM / r).epsilon(1e-13)); // = 4h, not null
    }
}

TEST_CASE("SchwarzschildKS: the Hamiltonian of a radially ingoing photon vanishes") {
    // k^m = (1, -n)  <=>  p_m = g_{mn} k^n. H = 1/2 g^{mn} p_m p_n must be 0 for a null ray.
    // This ties metric() and inverse_metric() together through lower() and raise().
    const SchwarzschildKS s(kM);
    for (const auto& x : kPoints) {
        const Real r = radius_of(x);
        const Vec4<Real> k{{1.0, -x[1] / r, -x[2] / r, -x[3] / r}};
        const auto p = bh::lower(s.metric(x), k);
        const Real H = 0.5 * bh::contract(p, bh::raise(s.inverse_metric(x), p));
        CHECK(H == doctest::Approx(0.0).epsilon(1e-13).scale(1.0));

        // And raising p again must give k back.
        const auto k2 = bh::raise(s.inverse_metric(x), p);
        for (size_t mu = 0; mu < 4; ++mu)
            CHECK(k2[mu] == doctest::Approx(k[mu]).epsilon(1e-13).scale(1.0));
    }
}

TEST_CASE("SchwarzschildKS: stationary, so the metric does not depend on t") {
    const SchwarzschildKS s(kM);
    const Point4<Real> a{{0.0, 3.0, 4.0, 1.0}};
    const Point4<Real> b{{123.0, 3.0, 4.0, 1.0}};
    const auto ga = s.metric(a), gb = s.metric(b);
    const auto ia = s.inverse_metric(a), ib = s.inverse_metric(b);
    for (size_t m = 0; m < 4; ++m) {
        for (size_t n = 0; n < 4; ++n) {
            CHECK(ga(m, n) == gb(m, n));
            CHECK(ia(m, n) == ib(m, n));
        }
    }
}

TEST_CASE("SchwarzschildKS: spherical symmetry (90 degree rotation about z)") {
    // R: (x, y, z) -> (-y, x, z). Scalars are invariant; the spatial indices rotate with R.
    const SchwarzschildKS s(kM);
    auto rotate = [](const Point4<Real>& x) {
        return Point4<Real>{{x[0], -x[2], x[1], x[3]}};
    };
    // Component map of R on an index: new index 1 <- old 2 (with sign), etc.
    // g'_{ab} = R^c_a... easiest is to compare against the formula applied to the rotated n,
    // done here via invariants: g_tt, and |g_{0i}| as a vector of length h.
    for (const auto& x : kPoints) {
        const auto g = s.metric(x);
        const auto gr = s.metric(rotate(x));
        CHECK(gr(0, 0) == doctest::Approx(g(0, 0)).epsilon(1e-14));
        // g_{0i} transforms as a vector: g_{0,1}' = -g_{0,2}, g_{0,2}' = g_{0,1}, g_{0,3}' = g_{0,3}.
        CHECK(gr(0, 1) == doctest::Approx(-g(0, 2)).epsilon(1e-14).scale(1.0));
        CHECK(gr(0, 2) == doctest::Approx(g(0, 1)).epsilon(1e-14).scale(1.0));
        CHECK(gr(0, 3) == doctest::Approx(g(0, 3)).epsilon(1e-14).scale(1.0));
        // g_{zz} is untouched by a rotation about z.
        CHECK(gr(3, 3) == doctest::Approx(g(3, 3)).epsilon(1e-14));
        // g_{xx}' = g_{yy}, g_{yy}' = g_{xx}.
        CHECK(gr(1, 1) == doctest::Approx(g(2, 2)).epsilon(1e-14));
        CHECK(gr(2, 2) == doctest::Approx(g(1, 1)).epsilon(1e-14));
    }
}

// ---------------------------------------------------------------------------
// Automatic differentiation
// ---------------------------------------------------------------------------

namespace {

using Field = std::array<std::array<Real, 4>, 4>;

enum class Which { Metric, Inverse };

/// grad[a][m][n] = d_a of the chosen metric component, via one Dual evaluation per direction.
std::array<Field, 4> gradient_dual(const SchwarzschildKS& s, const Point4<Real>& x, Which w) {
    std::array<Field, 4> grad{};
    for (size_t a = 0; a < 4; ++a) {
        Point4<Dual<>> xd;
        for (size_t mu = 0; mu < 4; ++mu)
            xd[mu] = (mu == a) ? Dual<>::variable(x[mu]) : Dual<>::constant(x[mu]);
        if (w == Which::Metric) {
            const auto f = s.metric(xd);
            for (size_t m = 0; m < 4; ++m)
                for (size_t n = 0; n < 4; ++n) grad[a][m][n] = f(m, n).derivative;
        } else {
            const auto f = s.inverse_metric(xd);
            for (size_t m = 0; m < 4; ++m)
                for (size_t n = 0; n < 4; ++n) grad[a][m][n] = f(m, n).derivative;
        }
    }
    return grad;
}

std::array<Field, 4> gradient_jet(const SchwarzschildKS& s, const Point4<Real>& x, Which w) {
    std::array<Field, 4> grad{};
    for (size_t a = 0; a < 4; ++a) {
        Point4<J1> xj;
        for (size_t mu = 0; mu < 4; ++mu)
            xj[mu] = (mu == a) ? J1::variable(x[mu]) : J1::constant(x[mu]);
        if (w == Which::Metric) {
            const auto f = s.metric(xj);
            for (size_t m = 0; m < 4; ++m)
                for (size_t n = 0; n < 4; ++n) grad[a][m][n] = f(m, n).derivative(1);
        } else {
            const auto f = s.inverse_metric(xj);
            for (size_t m = 0; m < 4; ++m)
                for (size_t n = 0; n < 4; ++n) grad[a][m][n] = f(m, n).derivative(1);
        }
    }
    return grad;
}

std::array<Field, 4> gradient_fd(const SchwarzschildKS& s, const Point4<Real>& x, Which w,
                                 Real h = 1e-5) {
    std::array<Field, 4> grad{};
    for (size_t a = 0; a < 4; ++a) {
        Point4<Real> xp = x, xm = x;
        xp[a] += h;
        xm[a] -= h;
        for (size_t m = 0; m < 4; ++m) {
            for (size_t n = 0; n < 4; ++n) {
                if (w == Which::Metric)
                    grad[a][m][n] = (s.metric(xp)(m, n) - s.metric(xm)(m, n)) / (2 * h);
                else
                    grad[a][m][n] =
                        (s.inverse_metric(xp)(m, n) - s.inverse_metric(xm)(m, n)) / (2 * h);
            }
        }
    }
    return grad;
}

} // namespace

TEST_CASE("SchwarzschildKS AD: Dual values equal the Real evaluation") {
    const SchwarzschildKS s(kM);
    for (const auto& x : kPoints) {
        Point4<Dual<>> xd;
        for (size_t mu = 0; mu < 4; ++mu) xd[mu] = Dual<>::variable(x[mu]);
        const auto g = s.metric(x);
        const auto g_inv = s.inverse_metric(x);
        const auto gd = s.metric(xd);
        const auto gid = s.inverse_metric(xd);
        for (size_t m = 0; m < 4; ++m) {
            for (size_t n = 0; n < 4; ++n) {
                CHECK(gd(m, n).value == doctest::Approx(g(m, n)).epsilon(1e-15).scale(1.0));
                CHECK(gid(m, n).value == doctest::Approx(g_inv(m, n)).epsilon(1e-15).scale(1.0));
            }
        }
    }
}

TEST_CASE("SchwarzschildKS AD: d_t of the metric is exactly zero (stationary)") {
    const SchwarzschildKS s(kM);
    for (const auto& x : kPoints) {
        for (Which w : {Which::Metric, Which::Inverse}) {
            const auto gd = gradient_dual(s, x, w);
            const auto gj = gradient_jet(s, x, w);
            for (size_t m = 0; m < 4; ++m) {
                for (size_t n = 0; n < 4; ++n) {
                    CHECK(gd[0][m][n] == 0.0);
                    CHECK(gj[0][m][n] == 0.0);
                }
            }
        }
    }
}

TEST_CASE("SchwarzschildKS AD: Dual and first-order Jet agree") {
    const SchwarzschildKS s(kM);
    for (const auto& x : kPoints) {
        for (Which w : {Which::Metric, Which::Inverse}) {
            const auto gd = gradient_dual(s, x, w);
            const auto gj = gradient_jet(s, x, w);
            for (size_t a = 0; a < 4; ++a)
                for (size_t m = 0; m < 4; ++m)
                    for (size_t n = 0; n < 4; ++n)
                        CHECK(gj[a][m][n] ==
                              doctest::Approx(gd[a][m][n]).epsilon(1e-13).scale(1.0));
        }
    }
}

TEST_CASE("SchwarzschildKS AD: gradients match central finite differences") {
    const SchwarzschildKS s(kM);
    for (const auto& x : kPoints) {
        for (Which w : {Which::Metric, Which::Inverse}) {
            const auto gd = gradient_dual(s, x, w);
            const auto gf = gradient_fd(s, x, w);
            for (size_t a = 0; a < 4; ++a)
                for (size_t m = 0; m < 4; ++m)
                    for (size_t n = 0; n < 4; ++n)
                        CHECK(gd[a][m][n] ==
                              doctest::Approx(gf[a][m][n]).epsilon(1e-6).scale(1.0));
        }
    }
}

TEST_CASE("SchwarzschildKS AD: g_tt gradient matches the analytic d_i(2M/r) = -2M x_i / r^3") {
    const SchwarzschildKS s(kM);
    for (const auto& x : kPoints) {
        const auto gd = gradient_dual(s, x, Which::Metric);
        const Real r = radius_of(x);
        for (size_t i = 1; i < 4; ++i)
            CHECK(gd[i][0][0] ==
                  doctest::Approx(-2.0 * kM * x[i] / (r * r * r)).epsilon(1e-13).scale(1.0));
    }
}

TEST_CASE("SchwarzschildKS AD: d(g^-1) = -g^-1 (dg) g^-1") {
    // Independent of any hand-derived derivative: differentiate g g^-1 = 1 to get
    // d_a g^{mn} = -g^{mp} (d_a g_{pq}) g^{qn}. Passes only if metric() and inverse_metric()
    // are consistent with each other *including their derivatives*.
    const SchwarzschildKS s(kM);
    for (const auto& x : kPoints) {
        const auto dg = gradient_dual(s, x, Which::Metric);
        const auto dgi = gradient_dual(s, x, Which::Inverse);
        const auto g_inv = s.inverse_metric(x);
        for (size_t a = 1; a < 4; ++a) {
            for (size_t m = 0; m < 4; ++m) {
                for (size_t n = 0; n < 4; ++n) {
                    Real expected = 0.0;
                    for (size_t p = 0; p < 4; ++p)
                        for (size_t q = 0; q < 4; ++q)
                            expected -= g_inv(m, p) * dg[a][p][q] * g_inv(q, n);
                    CHECK(dgi[a][m][n] == doctest::Approx(expected).epsilon(1e-12).scale(1.0));
                }
            }
        }
    }
}
