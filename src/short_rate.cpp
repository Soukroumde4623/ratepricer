#include "ratepricer/short_rate.hpp"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>

#include "ratepricer/random.hpp"

namespace ratepricer {

namespace {

void check_common(const ShortRateParams& p) {
    if (!(p.kappa > 0.0 && p.sigma > 0.0) || !std::isfinite(p.r0) || !std::isfinite(p.theta) ||
        !std::isfinite(p.kappa * p.sigma)) {
        throw std::invalid_argument("kappa and sigma must be positive, all parameters finite");
    }
}

void check_maturity(double t) {
    if (!(t > 0.0) || !std::isfinite(t)) throw std::invalid_argument("maturity must be positive");
}

void check_grid(double horizon, int steps) {
    check_maturity(horizon);

    if (steps < 1) throw std::invalid_argument("steps must be positive");
}

// Exact one-step transition of the Vasicek process.
struct VasicekStep {
    double decay, shift, sd;
    VasicekStep(const ShortRateParams& p, double dt)
        : decay(std::exp(-p.kappa * dt)),
          shift(p.theta * -std::expm1(-p.kappa * dt)),
          sd(p.sigma * std::sqrt(-std::expm1(-2.0 * p.kappa * dt) / (2.0 * p.kappa))) {}
    double operator()(double r, NormalGenerator& g) const { return r * decay + shift + sd * g(); }
};

// Exact one-step transition of CIR: r' = c * chi2(df, lambda),
// with chi2(df, lambda) = chi2(df + 2 N) and N ~ Poisson(lambda / 2).
struct CirStep {
    double c, half_df, half_lambda_per_r;
    CirStep(const ShortRateParams& p, double dt)
        : c(p.sigma * p.sigma * -std::expm1(-p.kappa * dt) / (4.0 * p.kappa)),
          half_df(2.0 * p.kappa * p.theta / (p.sigma * p.sigma)),
          half_lambda_per_r(0.5 * std::exp(-p.kappa * dt) / c) {}
    double operator()(double r, NormalGenerator& g) const {
        const double mean = r * half_lambda_per_r;
        const double n = mean > 0.0
                             ? static_cast<double>(std::poisson_distribution<long long>(mean)(g.engine()))
                             : 0.0;
        return 2.0 * c * std::gamma_distribution<double>(half_df + n, 1.0)(g.engine());
    }
};

template <class Step>
std::vector<double> simulate_path(double r0, const Step& step, int steps, std::uint64_t seed) {
    NormalGenerator g(seed);
    std::vector<double> path(static_cast<std::size_t>(steps) + 1);
    path[0] = r0;

    for (std::size_t i = 1; i < path.size(); ++i) path[i] = step(path[i - 1], g);
    return path;
}

template <class Step>
McResult mc_discount(double r0, const Step& step, double dt, int steps, std::uint64_t paths,
                     std::uint64_t seed) {
    if (paths < 2) throw std::invalid_argument("need at least 2 paths");

    NormalGenerator g(seed);
    double mean = 0.0, m2 = 0.0;

    for (std::uint64_t i = 0; i < paths; ++i) {
        double r = r0, integral = 0.0;

        for (int k = 0; k < steps; ++k) {
            const double next = step(r, g);
            integral += 0.5 * (r + next) * dt;
            r = next;
        }

        const double y = std::exp(-integral);
        const double delta = y - mean;
        mean += delta / static_cast<double>(i + 1);
        m2 += delta * (y - mean);
    }

    const double n = static_cast<double>(paths);
    return {mean, std::sqrt(m2 / (n - 1.0) / n), paths};
}

}  // namespace

Vasicek::Vasicek(ShortRateParams params) : p_(params) { check_common(p_); }

double Vasicek::bond(double t) const {
    check_maturity(t);
    const double b = -std::expm1(-p_.kappa * t) / p_.kappa;
    const double s2 = p_.sigma * p_.sigma;
    const double log_a = (p_.theta - s2 / (2.0 * p_.kappa * p_.kappa)) * (b - t) -
                         s2 * b * b / (4.0 * p_.kappa);
    return std::exp(log_a - b * p_.r0);
}

double Vasicek::yield(double t) const { return -std::log(bond(t)) / t; }

double Vasicek::bond_option(double strike, double expiry, double bond_maturity,
                            OptionType type) const {
    check_maturity(expiry);

    if (!(bond_maturity > expiry)) throw std::invalid_argument("the bond must outlive the option");
    if (!(strike > 0.0)) throw std::invalid_argument("strike must be positive");

    const double b = -std::expm1(-p_.kappa * (bond_maturity - expiry)) / p_.kappa;
    const double sd =
        p_.sigma * b * std::sqrt(-std::expm1(-2.0 * p_.kappa * expiry) / (2.0 * p_.kappa));
    const double long_bond = bond(bond_maturity);
    const double pv_strike = strike * bond(expiry);
    const double h = std::log(long_bond / pv_strike) / sd + 0.5 * sd;
    const double w = type == OptionType::Call ? 1.0 : -1.0;

    return w * (long_bond * norm_cdf(w * h) - pv_strike * norm_cdf(w * (h - sd)));
}

std::vector<double> Vasicek::simulate(double horizon, int steps, std::uint64_t seed) const {
    check_grid(horizon, steps);
    return simulate_path(p_.r0, VasicekStep(p_, horizon / steps), steps, seed);
}

McResult Vasicek::mc_bond(double t, int steps, std::uint64_t paths, std::uint64_t seed) const {
    check_grid(t, steps);
    const double dt = t / steps;

    return mc_discount(p_.r0, VasicekStep(p_, dt), dt, steps, paths, seed);
}

Cir::Cir(ShortRateParams params) : p_(params) {
    check_common(p_);

    if (!(p_.r0 >= 0.0 && p_.theta > 0.0)) {
        throw std::invalid_argument("CIR needs r0 >= 0 and theta > 0");
    }
}

double Cir::bond(double t) const {
    check_maturity(t);
    // Written with exp(-h t) instead of exp(h t) to avoid overflow at long maturities.
    const double h = std::sqrt(p_.kappa * p_.kappa + 2.0 * p_.sigma * p_.sigma);
    const double one_minus = -std::expm1(-h * t);
    const double denominator = (h + p_.kappa) * one_minus + 2.0 * h * std::exp(-h * t);
    const double b = 2.0 * one_minus / denominator;
    const double log_a = 2.0 * p_.kappa * p_.theta / (p_.sigma * p_.sigma) *
                         (std::log(2.0 * h / denominator) + 0.5 * (p_.kappa - h) * t);
    return std::exp(log_a - b * p_.r0);
}

double Cir::yield(double t) const { return -std::log(bond(t)) / t; }

bool Cir::feller() const { return 2.0 * p_.kappa * p_.theta >= p_.sigma * p_.sigma; }

std::vector<double> Cir::simulate(double horizon, int steps, std::uint64_t seed) const {
    check_grid(horizon, steps);
    return simulate_path(p_.r0, CirStep(p_, horizon / steps), steps, seed);
}

McResult Cir::mc_bond(double t, int steps, std::uint64_t paths, std::uint64_t seed) const {
    check_grid(t, steps);
    const double dt = t / steps;

    return mc_discount(p_.r0, CirStep(p_, dt), dt, steps, paths, seed);
}

}  // namespace ratepricer
