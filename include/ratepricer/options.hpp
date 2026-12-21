#pragma once

#include <cstdint>

namespace ratepricer {

enum class OptionType { Call, Put };
enum class Exercise { European, American };

// Black-Scholes market and contract. Rates are continuously compounded, time is in years.
struct Option {
    double spot;
    double strike;
    double rate;
    double dividend;
    double vol;
    double maturity;
    OptionType type;

    void validate() const;
    double payoff(double s) const;
};

struct Greeks {
    double delta;
    double gamma;
    double vega;   // per unit of volatility
    double theta;  // per year
    double rho;    // per unit of rate
};

struct McResult {
    double price;
    double std_error;
    std::uint64_t paths;
};

double black_scholes(const Option& option);
Greeks black_scholes_greeks(const Option& option);

// Newton iterations kept inside a bisection bracket. Throws if the price breaks no-arbitrage bounds.
double implied_volatility(Option option, double price);

// Cox-Ross-Rubinstein tree.
double binomial(const Option& option, int steps, Exercise exercise);

// European option. `antithetic` pairs Z with -Z, `control` uses the discounted terminal spot.
McResult mc_european(const Option& option, std::uint64_t paths, std::uint64_t seed,
                     bool antithetic, bool control);

// Arithmetic-average Asian option observed on `fixings` equally spaced dates.
// `control` uses the geometric-average option, which has a closed form.
McResult mc_asian(const Option& option, int fixings, std::uint64_t paths, std::uint64_t seed,
                  bool control);
double geometric_asian(const Option& option, int fixings);

// Central finite differences with common random numbers.
Greeks mc_greeks(const Option& option, std::uint64_t paths, std::uint64_t seed);

}  // namespace ratepricer
