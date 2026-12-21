"""Accuracy and speed of the option pricers. Run: python examples/convergence.py"""

import time

import ratepricer as rp

option = rp.Option(spot=100, strike=100, rate=0.05, vol=0.2, maturity=1)
exact = rp.black_scholes(option)
print(f"Black-Scholes call: {exact:.6f}\n")

print("CRR steps      error")
for steps in (50, 200, 800, 3200):
    print(f"{steps:9d}  {rp.binomial(option, steps) - exact:+.6f}")

print("\nEuropean Monte Carlo, 1,000,000 paths   std error   variance ratio")
base = None
for label, antithetic, control in (
    ("plain", False, False),
    ("antithetic", True, False),
    ("control variate", False, True),
    ("both", True, True),
):
    r = rp.mc_european(option, 1_000_000, 42, antithetic, control)
    base = base or r.std_error
    print(f"{label:38s} {r.std_error:9.5f}   {(base / r.std_error) ** 2:10.1f}")

plain = rp.mc_asian(option, 12, 200_000, control=False)
control = rp.mc_asian(option, 12, 200_000)
print(f"\nAsian, 12 fixings, plain   {plain}")
print(f"Asian, geometric control   {control}")
print(f"variance ratio             {(plain.std_error / control.std_error) ** 2:.0f}")

start = time.perf_counter()
rp.mc_european(option, 10_000_000)
print(f"\n10 million paths: {time.perf_counter() - start:.2f} s on one core")
