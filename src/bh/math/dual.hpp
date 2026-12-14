#include "bh/config.hpp"
#include <math.h>

namespace bh {

template <class T = Real> struct Dual {
    T value;      // The real part of the dual number
    T derivative; // The infinitesimal part of the dual number

    // Constructors
    constexpr Dual() : value(0), derivative(0) {}
    constexpr Dual(T val, T der = 0) : value(val), derivative(der) {}

    // Operator overloads for arithmetic operations
    constexpr Dual operator+(const Dual& other) const {
        return Dual(value + other.value, derivative + other.derivative);
    }

    constexpr Dual operator-(const Dual& other) const {
        return Dual(value - other.value, derivative - other.derivative);
    }

    constexpr Dual operator*(const Dual& other) const {
        return Dual(value * other.value, value * other.derivative + derivative * other.value);
    }

    constexpr Dual operator/(const Dual& other) const {
        return Dual(value / other.value, (derivative * other.value - value * other.derivative) /
                                             (other.value * other.value));
    }
};

template <class T> constexpr Dual<T> sin(const Dual<T>& d) {
    return Dual<T>(sin(d.value), d.derivative * cos(d.value));
}

template <class T> constexpr Dual<T> cos(const Dual<T>& d) {
    return Dual<T>(cos(d.value), -d.derivative * sin(d.value));
}

template <class T> constexpr Dual<T> exp(const Dual<T>& d) {
    const T value = exp(d.value);
    return Dual<T>(value, d.derivative * value);
}

template <class T> constexpr Dual<T> log(const Dual<T>& d) {
    return Dual<T>(log(d.value), d.derivative / d.value);
}

template <class T> constexpr Dual<T> pow(const Dual<T>& d, const T& exponent) {
    const T value = pow(d.value, exponent);
    return Dual<T>(value, d.derivative * exponent * pow(d.value, exponent - 1));
}

template <class T> constexpr Dual<T> sqrt(const Dual<T>& d) {
    const T value = sqrt(d.value);
    return Dual<T>(value, d.derivative / (2 * value));
}

} // namespace bh
