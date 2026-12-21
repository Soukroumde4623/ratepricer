#pragma once

#include <cstdint>
#include <vector>

#include "ratepricer/options.hpp"

namespace ratepricer {

// Vasicek: dr = kappa (theta - r) dt + sigma dW
// CIR:     dr = kappa (theta - r) dt + sigma sqrt(r) dW
// Parameters are under the risk-neutral measure.
struct ShortRateParams {
    double r0;
    double kappa;
    double theta;
    double sigma;
};

class Vasicek {
public:
    explicit Vasicek(ShortRateParams params);

    double bond(double maturity) const;
    double yield(double maturity) const;

    // European option on a zero-coupon bond (Jamshidian, 1989).
    double bond_option(double strike, double expiry, double bond_maturity, OptionType type) const;

    // Rates on an equally spaced grid, r0 included. Exact transitions, no discretisation bias.
    std::vector<double> simulate(double horizon, int steps, std::uint64_t seed) const;

    // Bond price by simulating the short rate, with trapezoidal integration of r.
    McResult mc_bond(double maturity, int steps, std::uint64_t paths, std::uint64_t seed) const;

private:
    ShortRateParams p_;
};

class Cir {
public:
    explicit Cir(ShortRateParams params);

    double bond(double maturity) const;
    double yield(double maturity) const;

    // 2 kappa theta >= sigma^2: the rate never reaches zero.
    bool feller() const;

    // Exact transitions: noncentral chi-square drawn as a Poisson mixture of gammas.
    std::vector<double> simulate(double horizon, int steps, std::uint64_t seed) const;
    McResult mc_bond(double maturity, int steps, std::uint64_t paths, std::uint64_t seed) const;

private:
    ShortRateParams p_;
};

}  // namespace ratepricer
