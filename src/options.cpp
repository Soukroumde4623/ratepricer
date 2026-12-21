#include "ratepricer/options.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <vector>

#include "ratepricer/random.hpp"

namespace ratepricer {

double norm_inv(double p) {
    if (!(p > 0.0 && p < 1.0)) throw std::domain_error("norm_inv needs 0 < p < 1");

    static constexpr double a[] = {-3.969683028665376e+01, 2.209460984245205e+02,
                                   -2.759285104469687e+02, 1.383577518672690e+02,
                                   -3.066479806614716e+01, 2.506628277459239e+00};
    static constexpr double b[] = {-5.447609879822406e+01, 1.615858368580409e+02,
                                   -1.556989798598866e+02, 6.680131188771972e+01,
                                   -1.328068155288572e+01};
    static constexpr double c[] = {-7.784894002430293e-03, -3.223964580411365e-01,
                                   -2.400758277161838e+00, -2.549732539343734e+00,
                                   4.374664141464968e+00,  2.938163982698783e+00};
    static constexpr double d[] = {7.784695709041462e-03, 3.224671290700398e-01,
                                   2.445134137142996e+00, 3.754408661907416e+00};
    constexpr double low = 0.02425;

    // Work in the lower half: 1 - p loses digits when p is close to 1.
    if (p > 0.5) return -norm_inv(1.0 - p);

    double x;

    if (p < low) {
        const double q = std::sqrt(-2.0 * std::log(p));
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    } else {
        const double q = p - 0.5;
        const double r = q * q;
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0);
    }

    const double u = (norm_cdf(x) - p) / norm_pdf(x);
    return x - u / (1.0 + 0.5 * x * u);
}

namespace {

double sign(OptionType type) { return type == OptionType::Call ? 1.0 : -1.0; }

struct D {
    double d1, d2, df_rate, df_div, root_t;
};

D compute_d(const Option& o) {
    const double root_t = std::sqrt(o.maturity);
    const double d1 = (std::log(o.spot / o.strike) +
                       (o.rate - o.dividend + 0.5 * o.vol * o.vol) * o.maturity) /
                      (o.vol * root_t);
    return {d1, d1 - o.vol * root_t, std::exp(-o.rate * o.maturity),
            std::exp(-o.dividend * o.maturity), root_t};
}

// Running means and co-moments (Welford), so that long runs do not lose precision.
class Accumulator {
public:
    void add(double y, double x) {
        ++n_;
        const double dy = y - mean_y_;
        const double dx = x - mean_x_;
        mean_y_ += dy / static_cast<double>(n_);
        mean_x_ += dx / static_cast<double>(n_);
        syy_ += dy * (y - mean_y_);
        sxx_ += dx * (x - mean_x_);
        sxy_ += dy * (x - mean_x_);
    }

    // Estimate of E[y] using x as a control with known mean. Without control, pass use = false.
    McResult result(double x_mean, bool use, std::uint64_t paths) const {
        const double n = static_cast<double>(n_);
        const double beta = use && sxx_ > 0.0 ? sxy_ / sxx_ : 0.0;
        const double variance =
            std::max(0.0, syy_ - 2.0 * beta * sxy_ + beta * beta * sxx_) / (n - 1.0);
        return {mean_y_ - beta * (mean_x_ - x_mean), std::sqrt(variance / n), paths};
    }

private:
    std::uint64_t n_ = 0;
    double mean_y_ = 0.0, mean_x_ = 0.0, syy_ = 0.0, sxx_ = 0.0, sxy_ = 0.0;
};

void check_paths(std::uint64_t paths) {
    if (paths < 4) throw std::invalid_argument("need at least 4 paths");
}

}  // namespace

void Option::validate() const {
    if (!(spot > 0.0 && strike > 0.0 && vol > 0.0 && maturity > 0.0) || !std::isfinite(rate) ||
        !std::isfinite(dividend) || !std::isfinite(spot * strike * vol * maturity)) {
        throw std::invalid_argument("spot, strike, vol and maturity must be positive and finite");
    }
}

double Option::payoff(double s) const { return std::max(sign(type) * (s - strike), 0.0); }

double black_scholes(const Option& o) {
    o.validate();
    const D d = compute_d(o);
    const double w = sign(o.type);

    return w * (o.spot * d.df_div * norm_cdf(w * d.d1) - o.strike * d.df_rate * norm_cdf(w * d.d2));
}

Greeks black_scholes_greeks(const Option& o) {
    o.validate();
    const D d = compute_d(o);
    const double w = sign(o.type);
    const double pdf = norm_pdf(d.d1);
    Greeks g{};
    g.delta = w * d.df_div * norm_cdf(w * d.d1);
    g.gamma = d.df_div * pdf / (o.spot * o.vol * d.root_t);
    g.vega = o.spot * d.df_div * pdf * d.root_t;
    g.theta = -o.spot * d.df_div * pdf * o.vol / (2.0 * d.root_t) -
              w * o.rate * o.strike * d.df_rate * norm_cdf(w * d.d2) +
              w * o.dividend * o.spot * d.df_div * norm_cdf(w * d.d1);
    g.rho = w * o.strike * o.maturity * d.df_rate * norm_cdf(w * d.d2);

    return g;
}

double implied_volatility(Option o, double price) {
    o.vol = 0.2;
    o.validate();
    const double w = sign(o.type);
    const double fwd_spot = o.spot * std::exp(-o.dividend * o.maturity);
    const double pv_strike = o.strike * std::exp(-o.rate * o.maturity);
    const double lower = std::max(w * (fwd_spot - pv_strike), 0.0);
    const double upper = o.type == OptionType::Call ? fwd_spot : pv_strike;

    if (!(price > lower && price < upper)) {
        throw std::domain_error("price outside no-arbitrage bounds");
    }

    double lo = 1e-8, hi = 1.0;

    for (o.vol = hi; black_scholes(o) < price; o.vol = hi) {
        lo = hi;
        hi *= 2.0;

        if (hi > 1e3) throw std::domain_error("implied volatility above 1000");
    }

    double vol = 0.5 * (lo + hi);

    for (int i = 0; i < 200; ++i) {
        o.vol = vol;
        const double error = black_scholes(o) - price;
        (error > 0.0 ? hi : lo) = vol;
        const double vega = black_scholes_greeks(o).vega;
        double next = vega > 0.0 ? vol - error / vega : lo;

        if (!(next > lo && next < hi)) next = 0.5 * (lo + hi);
        if (std::abs(next - vol) < 1e-13 * std::max(1.0, vol)) return next;

        vol = next;
    }

    return vol;
}

double binomial(const Option& o, int steps, Exercise exercise) {
    o.validate();

    if (steps < 1) throw std::invalid_argument("steps must be positive");

    const double dt = o.maturity / steps;
    const double up = std::exp(o.vol * std::sqrt(dt));
    const double down = 1.0 / up;
    const double p = (std::exp((o.rate - o.dividend) * dt) - down) / (up - down);

    if (!(p > 0.0 && p < 1.0)) {
        throw std::domain_error("risk-neutral probability outside (0, 1): use more steps");
    }

    const double discount = std::exp(-o.rate * dt);
    const double pu = discount * p;
    const double pd = discount * (1.0 - p);

    // Node j of a level with n steps has spot S * up^(2j - n).
    const auto n_nodes = static_cast<std::size_t>(steps) + 1;
    std::vector<double> value(n_nodes), spot(n_nodes);

    for (std::size_t j = 0; j < n_nodes; ++j) {
        spot[j] = o.spot * std::pow(up, 2.0 * static_cast<double>(j) - steps);
        value[j] = o.payoff(spot[j]);
    }

    for (std::size_t level = n_nodes - 1; level > 0; --level) {
        for (std::size_t j = 0; j < level; ++j) {
            value[j] = pd * value[j] + pu * value[j + 1];

            if (exercise == Exercise::American) {
                spot[j] *= up;
                value[j] = std::max(value[j], o.payoff(spot[j]));
            }
        }
    }

    return value[0];
}

McResult mc_european(const Option& o, std::uint64_t paths, std::uint64_t seed, bool antithetic,
                     bool control) {
    o.validate();
    check_paths(paths);
    NormalGenerator normal(seed);
    const double drift = (o.rate - o.dividend - 0.5 * o.vol * o.vol) * o.maturity;
    const double diffusion = o.vol * std::sqrt(o.maturity);
    const double discount = std::exp(-o.rate * o.maturity);

    // An antithetic pair is one sample: its two halves are not independent.
    const std::uint64_t samples = antithetic ? paths / 2 : paths;
    Accumulator acc;

    for (std::uint64_t i = 0; i < samples; ++i) {
        const double z = normal();
        const double s = o.spot * std::exp(drift + diffusion * z);
        double y = o.payoff(s);
        double x = s;

        if (antithetic) {
            const double s2 = o.spot * std::exp(drift - diffusion * z);
            y = 0.5 * (y + o.payoff(s2));
            x = 0.5 * (x + s2);
        }

        acc.add(discount * y, discount * x);
    }

    return acc.result(o.spot * std::exp(-o.dividend * o.maturity), control,
                      antithetic ? 2 * samples : samples);
}

double geometric_asian(const Option& o, int fixings) {
    o.validate();

    if (fixings < 1) throw std::invalid_argument("fixings must be positive");

    const double n = fixings;
    const double mean_time = o.maturity * (n + 1.0) / (2.0 * n);
    const double variance =
        o.vol * o.vol * o.maturity * (n + 1.0) * (2.0 * n + 1.0) / (6.0 * n * n);
    const double mean_log = std::log(o.spot) + (o.rate - o.dividend - 0.5 * o.vol * o.vol) * mean_time;
    const double sd = std::sqrt(variance);
    const double d2 = (mean_log - std::log(o.strike)) / sd;
    const double w = sign(o.type);

    return std::exp(-o.rate * o.maturity) * w *
           (std::exp(mean_log + 0.5 * variance) * norm_cdf(w * (d2 + sd)) -
            o.strike * norm_cdf(w * d2));
}

McResult mc_asian(const Option& o, int fixings, std::uint64_t paths, std::uint64_t seed,
                  bool control) {
    check_paths(paths);
    const double geometric_price = geometric_asian(o, fixings);  // also validates inputs
    NormalGenerator normal(seed);
    const double dt = o.maturity / fixings;
    const double drift = (o.rate - o.dividend - 0.5 * o.vol * o.vol) * dt;
    const double diffusion = o.vol * std::sqrt(dt);
    const double discount = std::exp(-o.rate * o.maturity);
    const double log_spot = std::log(o.spot);
    Accumulator acc;

    for (std::uint64_t i = 0; i < paths; ++i) {
        double x = log_spot, sum = 0.0, sum_log = 0.0;

        for (int k = 0; k < fixings; ++k) {
            x += drift + diffusion * normal();
            sum += std::exp(x);
            sum_log += x;
        }

        acc.add(discount * o.payoff(sum / fixings), discount * o.payoff(std::exp(sum_log / fixings)));
    }

    return acc.result(geometric_price, control, paths);
}

Greeks mc_greeks(const Option& o, std::uint64_t paths, std::uint64_t seed) {
    o.validate();
    const auto price = [&](const Option& bumped) {
        return mc_european(bumped, paths, seed, true, true).price;
    };
    const auto bumped = [&](double Option::*field, double h) {
        Option copy = o;
        copy.*field += h;

        return price(copy);
    };
    const double hs = 0.01 * o.spot;
    const double hv = std::min(0.005, 0.5 * o.vol);
    const double hr = 1e-3;
    const double ht = std::min(1.0 / 365.0, 0.5 * o.maturity);
    const double s_up = bumped(&Option::spot, hs), s_down = bumped(&Option::spot, -hs);
    Greeks g{};
    g.delta = (s_up - s_down) / (2.0 * hs);
    g.gamma = (s_up - 2.0 * price(o) + s_down) / (hs * hs);
    g.vega = (bumped(&Option::vol, hv) - bumped(&Option::vol, -hv)) / (2.0 * hv);
    g.rho = (bumped(&Option::rate, hr) - bumped(&Option::rate, -hr)) / (2.0 * hr);
    // Theta is the change in value as time passes, hence the minus sign.
    g.theta = -(bumped(&Option::maturity, ht) - bumped(&Option::maturity, -ht)) / (2.0 * ht);

    return g;
}

}  // namespace ratepricer
