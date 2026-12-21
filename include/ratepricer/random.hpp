#pragma once

#include <cmath>
#include <cstdint>
#include <random>

namespace ratepricer {

constexpr double kSqrt2 = 1.41421356237309504880;
constexpr double kInvSqrt2Pi = 0.39894228040143267794;

inline double norm_pdf(double x) { return kInvSqrt2Pi * std::exp(-0.5 * x * x); }
inline double norm_cdf(double x) { return 0.5 * std::erfc(-x / kSqrt2); }

// Inverse normal CDF: Acklam's rational approximation, then one Halley step.
double norm_inv(double p);

// std::normal_distribution gives different numbers on different compilers.
// Inverting the CDF keeps results reproducible for a given seed.
class NormalGenerator {
public:
    explicit NormalGenerator(std::uint64_t seed) : engine_(seed) {}

    double operator()() { return norm_inv(uniform()); }

    // Uniform on the open interval (0, 1).
    double uniform() { return (static_cast<double>(engine_() >> 11) + 0.5) * 0x1.0p-53; }

    std::mt19937_64& engine() { return engine_; }

private:
    std::mt19937_64 engine_;
};

}  // namespace ratepricer
