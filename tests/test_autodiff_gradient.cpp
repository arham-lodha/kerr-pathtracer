// The use case Dual and Jet exist for: the gradient d_a F^{mn}(x) of a symmetric-matrix-valued
// field of four coordinates, the way the integrator will need d_a g^{mn}(x).
//
// Three ways to get it, which must agree:
//   * Dual seeded once per coordinate direction (4 evaluations)
//   * Jet<Real, 1> (first-order jet), likewise one evaluation per direction
//   * central finite differences (independent reference, ~1e-8 accurate)
// Second derivatives d_a d_b F^{mn} come from nested jets, Jet<Jet<Real, 1>, 1>.
//
// The field below is an arbitrary smooth test function, NOT a metric. It is t-independent, like
// a stationary metric, so d_t must come out exactly zero.
#include <doctest/doctest.h>

#include <array>
#include <cmath>
#include <cstddef>

#include "bh/math/dual.hpp"
#include "bh/math/jets.hpp"
#include "bh/spacetime/spacetime.hpp"

namespace {

using bh::Covec4;
using bh::Dual;
using bh::InverseMetricComponents;
using bh::Jet;
using bh::Point4;
using bh::Real;
using bh::Vec4;
using std::size_t;

using J1 = Jet<Real, 1>;     // first-order jet (a dual number)
using J11 = Jet<J1, 1>;      // nested: outer and inner level seed different coordinates
using Field = std::array<std::array<Real, 4>, 4>;

/// A smooth, symmetric, t-independent 4x4 field built only from operations Dual and Jet support.
/// Written generically, the way a metric's inverse_metric<T> will be.
template <class T> InverseMetricComponents<T> toy_field(const Point4<T>& p) {
    using std::exp;
    using std::sin;
    using std::sqrt;
    const T& x = p[1];
    const T& y = p[2];
    const T& z = p[3];
    const T r = sqrt(x * x + y * y + z * z);
    const T h = 1.0 / r;

    InverseMetricComponents<T> f;
    f(0, 0) = -1.0 + 2.0 * h;
    f(1, 1) = 1.0 + x * x * h / (r * r);
    f(2, 2) = 1.0 + sin(y) * h;
    f(3, 3) = exp(-z * z) + r;
    f(0, 1) = f(1, 0) = x * h;
    f(0, 2) = f(2, 0) = y * h;
    f(0, 3) = f(3, 0) = z * h;
    f(1, 2) = f(2, 1) = x * y / (r * r);
    f(1, 3) = f(3, 1) = x * z * h;
    f(2, 3) = f(3, 2) = sqrt(1.0 + y * y * z * z);
    return f;
}

constexpr std::array<Point4<Real>, 3> kPoints = {{
    {{0.0, 3.0, 1.5, -2.0}},
    {{7.0, -0.4, 2.2, 0.9}},
    {{-1.0, 10.0, -6.0, 3.3}},
}};

/// grad[a][m][n] = d_a F^{mn}, via one Dual evaluation per direction a.
std::array<Field, 4> gradient_dual(const Point4<Real>& x) {
    std::array<Field, 4> grad{};
    for (size_t a = 0; a < 4; ++a) {
        Point4<Dual<>> xd;
        for (size_t mu = 0; mu < 4; ++mu) {
            xd[mu] = (mu == a) ? Dual<>::variable(x[mu]) : Dual<>::constant(x[mu]);
        }
        const auto f = toy_field(xd);
        for (size_t m = 0; m < 4; ++m)
            for (size_t n = 0; n < 4; ++n) grad[a][m][n] = f(m, n).derivative;
    }
    return grad;
}

/// Same, via one first-order Jet evaluation per direction.
std::array<Field, 4> gradient_jet(const Point4<Real>& x) {
    std::array<Field, 4> grad{};
    for (size_t a = 0; a < 4; ++a) {
        Point4<J1> xj;
        for (size_t mu = 0; mu < 4; ++mu)
            xj[mu] = (mu == a) ? J1::variable(x[mu]) : J1::constant(x[mu]);
        const auto f = toy_field(xj);
        for (size_t m = 0; m < 4; ++m)
            for (size_t n = 0; n < 4; ++n) grad[a][m][n] = f(m, n).derivative(1);
    }
    return grad;
}

/// hess[a][b][m][n] = d_a d_b F^{mn}, via nested jets (outer seeds a, inner seeds b).
std::array<std::array<Field, 4>, 4> hessian_nested(const Point4<Real>& x) {
    std::array<std::array<Field, 4>, 4> hess{};
    for (size_t a = 0; a < 4; ++a) {
        for (size_t b = 0; b < 4; ++b) {
            Point4<J11> xj;
            for (size_t mu = 0; mu < 4; ++mu) {
                const J1 inner = (mu == b) ? J1::variable(x[mu]) : J1::constant(x[mu]);
                xj[mu] = (mu == a) ? J11::variable(inner) : J11::constant(inner);
            }
            const auto f = toy_field(xj);
            for (size_t m = 0; m < 4; ++m)
                for (size_t n = 0; n < 4; ++n) hess[a][b][m][n] = f(m, n).taylor[1].derivative(1);
        }
    }
    return hess;
}

/// Central differences, step h along each coordinate.
std::array<Field, 4> gradient_fd(const Point4<Real>& x, Real h = 1e-5) {
    std::array<Field, 4> grad{};
    for (size_t a = 0; a < 4; ++a) {
        Point4<Real> xp = x, xm = x;
        xp[a] += h;
        xm[a] -= h;
        const auto fp = toy_field(xp);
        const auto fm = toy_field(xm);
        for (size_t m = 0; m < 4; ++m)
            for (size_t n = 0; n < 4; ++n) grad[a][m][n] = (fp(m, n) - fm(m, n)) / (2 * h);
    }
    return grad;
}

} // namespace

TEST_CASE("Gradient: Dual and Jet values match the plain Real evaluation") {
    for (const auto& x : kPoints) {
        const auto f = toy_field(x);

        Point4<Dual<>> xd;
        Point4<J1> xj;
        for (size_t mu = 0; mu < 4; ++mu) {
            xd[mu] = Dual<>::variable(x[mu]);
            xj[mu] = J1::variable(x[mu]);
        }
        const auto fd = toy_field(xd);
        const auto fj = toy_field(xj);
        for (size_t m = 0; m < 4; ++m) {
            for (size_t n = 0; n < 4; ++n) {
                CHECK(fd(m, n).value == doctest::Approx(f(m, n)).epsilon(1e-15));
                CHECK(fj(m, n).value() == doctest::Approx(f(m, n)).epsilon(1e-15));
            }
        }
    }
}

TEST_CASE("Gradient: Dual and first-order Jet agree to rounding") {
    for (const auto& x : kPoints) {
        const auto gd = gradient_dual(x);
        const auto gj = gradient_jet(x);
        for (size_t a = 0; a < 4; ++a)
            for (size_t m = 0; m < 4; ++m)
                for (size_t n = 0; n < 4; ++n)
                    CHECK(gj[a][m][n] ==
                          doctest::Approx(gd[a][m][n]).epsilon(1e-13).scale(1.0));
    }
}

TEST_CASE("Gradient: AD matches central finite differences") {
    for (const auto& x : kPoints) {
        const auto gj = gradient_jet(x);
        const auto gf = gradient_fd(x);
        for (size_t a = 0; a < 4; ++a)
            for (size_t m = 0; m < 4; ++m)
                for (size_t n = 0; n < 4; ++n)
                    CHECK(gj[a][m][n] == doctest::Approx(gf[a][m][n]).epsilon(1e-7).scale(1.0));
    }
}

TEST_CASE("Gradient: time derivative of a t-independent field is exactly zero") {
    for (const auto& x : kPoints) {
        const auto gd = gradient_dual(x);
        const auto gj = gradient_jet(x);
        for (size_t m = 0; m < 4; ++m) {
            for (size_t n = 0; n < 4; ++n) {
                CHECK(gd[0][m][n] == 0.0);
                CHECK(gj[0][m][n] == 0.0);
            }
        }
    }
}

TEST_CASE("Gradient: AD preserves symmetry of the field exactly") {
    for (const auto& x : kPoints) {
        const auto gj = gradient_jet(x);
        for (size_t a = 0; a < 4; ++a)
            for (size_t m = 0; m < 4; ++m)
                for (size_t n = 0; n < m; ++n) CHECK(gj[a][m][n] == gj[a][n][m]);
    }
}

TEST_CASE("Gradient: raise/lower/contract work with Dual and Jet scalars") {
    // contract(p, raise(F, p)) = F^{mn} p_m p_n, the shape of the Hamiltonian. With Dual inputs
    // its derivative must match differentiating the Real version by finite differences.
    const Covec4<Real> p{{-1.0, 0.3, -0.8, 0.5}};
    for (const auto& x : kPoints) {
        for (size_t a = 1; a < 4; ++a) {
            Point4<Dual<>> xd;
            for (size_t mu = 0; mu < 4; ++mu)
                xd[mu] = (mu == a) ? Dual<>::variable(x[mu]) : Dual<>::constant(x[mu]);
            Covec4<Dual<>> pd;
            for (size_t mu = 0; mu < 4; ++mu) pd[mu] = Dual<>::constant(p[mu]);

            const Dual<> q = bh::contract(pd, bh::raise(toy_field(xd), pd));

            // Same computation with a first-order Jet.
            Point4<J1> xj;
            Covec4<J1> pj;
            for (size_t mu = 0; mu < 4; ++mu) {
                xj[mu] = (mu == a) ? J1::variable(x[mu]) : J1::constant(x[mu]);
                pj[mu] = J1::constant(p[mu]);
            }
            const J1 qj = bh::contract(pj, bh::raise(toy_field(xj), pj));

            auto q_real = [&](const Point4<Real>& y) {
                return bh::contract(p, bh::raise(toy_field(y), p));
            };
            const Real h = 1e-5;
            Point4<Real> xp = x, xm = x;
            xp[a] += h;
            xm[a] -= h;
            const Real fd = (q_real(xp) - q_real(xm)) / (2 * h);

            CHECK(q.value == doctest::Approx(q_real(x)).epsilon(1e-14));
            CHECK(q.derivative == doctest::Approx(fd).epsilon(1e-7));
            CHECK(qj.value() == doctest::Approx(q.value).epsilon(1e-14));
            CHECK(qj.derivative(1) == doctest::Approx(q.derivative).epsilon(1e-13).scale(1.0));
        }
    }
}

TEST_CASE("Hessian: nested jets match finite differences of the AD gradient") {
    for (const auto& x : kPoints) {
        const auto hess = hessian_nested(x);
        const Real h = 1e-5;
        for (size_t b = 0; b < 4; ++b) {
            Point4<Real> xp = x, xm = x;
            xp[b] += h;
            xm[b] -= h;
            const auto gp = gradient_dual(xp);
            const auto gm = gradient_dual(xm);
            for (size_t a = 0; a < 4; ++a)
                for (size_t m = 0; m < 4; ++m)
                    for (size_t n = 0; n < 4; ++n) {
                        const Real fd = (gp[a][m][n] - gm[a][m][n]) / (2 * h);
                        CHECK(hess[a][b][m][n] == doctest::Approx(fd).epsilon(1e-6).scale(1.0));
                    }
        }
    }
}

TEST_CASE("Hessian: mixed partials commute and t-derivatives vanish") {
    for (const auto& x : kPoints) {
        const auto hess = hessian_nested(x);
        for (size_t a = 0; a < 4; ++a)
            for (size_t b = 0; b < 4; ++b)
                for (size_t m = 0; m < 4; ++m)
                    for (size_t n = 0; n < 4; ++n)
                        CHECK(hess[a][b][m][n] ==
                              doctest::Approx(hess[b][a][m][n]).epsilon(1e-12).scale(1.0));
        // t-independent field: every second derivative involving t vanishes exactly.
        for (size_t b = 0; b < 4; ++b)
            for (size_t m = 0; m < 4; ++m)
                for (size_t n = 0; n < 4; ++n) {
                    CHECK(hess[0][b][m][n] == 0.0);
                    CHECK(hess[b][0][m][n] == 0.0);
                }
    }
}

TEST_CASE("Hessian: contract/raise work with nested jets (the Hamiltonian's second derivative)") {
    // q(x) = F^{mn}(x) p_m p_n. Its second derivative from nested jets must match a finite
    // difference of the Dual gradient. contract() once did `T result = 0`, which cannot convert
    // an int to Jet<Jet<Real,1>,1>.
    const Covec4<Real> p{{-1.0, 0.3, -0.8, 0.5}};

    auto dq_dual = [&](const Point4<Real>& y, size_t a) {
        Point4<Dual<>> yd;
        Covec4<Dual<>> pd;
        for (size_t mu = 0; mu < 4; ++mu) {
            yd[mu] = (mu == a) ? Dual<>::variable(y[mu]) : Dual<>::constant(y[mu]);
            pd[mu] = Dual<>::constant(p[mu]);
        }
        return bh::contract(pd, bh::raise(toy_field(yd), pd)).derivative;
    };

    for (const auto& x : kPoints) {
        for (size_t a = 1; a < 4; ++a) {
            for (size_t b = 1; b < 4; ++b) {
                Point4<J11> xj;
                Covec4<J11> pj;
                for (size_t mu = 0; mu < 4; ++mu) {
                    const J1 inner = (mu == b) ? J1::variable(x[mu]) : J1::constant(x[mu]);
                    xj[mu] = (mu == a) ? J11::variable(inner) : J11::constant(inner);
                    pj[mu] = J11::constant(J1::constant(p[mu]));
                }
                const J11 q = bh::contract(pj, bh::raise(toy_field(xj), pj));
                const Real d2 = q.taylor[1].derivative(1);

                const Real h = 1e-5;
                Point4<Real> xp = x, xm = x;
                xp[b] += h;
                xm[b] -= h;
                const Real fd = (dq_dual(xp, a) - dq_dual(xm, a)) / (2 * h);
                CHECK(d2 == doctest::Approx(fd).epsilon(1e-6));
            }
        }
    }
}
