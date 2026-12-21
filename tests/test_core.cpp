// Dependency-free checks of the C++ core. The Python tests cover more ground.
#include <cmath>
#include <cstdio>

#include "ratepricer/options.hpp"
#include "ratepricer/random.hpp"
#include "ratepricer/short_rate.hpp"

using namespace ratepricer;

static int failures = 0;

static void near(const char* name, double actual, double expected, double tolerance) {
    if (!(std::abs(actual - expected) <= tolerance)) {
        std::printf("FAIL %s: got %.12g, expected %.12g\n", name, actual, expected);
        ++failures;
    }
}

int main() {
    for (double p : {1e-15, 1e-6, 0.02, 0.3, 0.5, 0.8, 0.999999}) {
        near("norm_inv round trip", norm_cdf(norm_inv(p)) / p, 1.0, 1e-9);
    }

    const Option call{100, 100, 0.05, 0.0, 0.2, 1.0, OptionType::Call};
    Option put = call;
    put.type = OptionType::Put;
    // Reference values for this textbook case.
    near("BS call", black_scholes(call), 10.450583572185565, 1e-10);
    near("BS put", black_scholes(put), 5.573526022256971, 1e-10);
    near("parity", black_scholes(call) - black_scholes(put), 100 - 100 * std::exp(-0.05), 1e-12);
    near("CRR", binomial(call, 2000, Exercise::European), black_scholes(call), 2e-3);
    near("implied vol", implied_volatility(call, black_scholes(call)), 0.2, 1e-10);

    const McResult mc = mc_european(call, 400000, 1, true, true);
    near("MC", mc.price, black_scholes(call), 4 * mc.std_error);

    const Vasicek vasicek({0.03, 0.4, 0.05, 0.01});
    const Cir cir({0.03, 0.4, 0.05, 0.08});
    const McResult v = vasicek.mc_bond(5, 100, 20000, 7);
    const McResult c = cir.mc_bond(5, 100, 20000, 7);
    near("Vasicek bond", v.price, vasicek.bond(5), 4 * v.std_error);
    near("CIR bond", c.price, cir.bond(5), 4 * c.std_error);

    if (failures == 0) std::puts("all C++ checks passed");

    return failures == 0 ? 0 : 1;
}
