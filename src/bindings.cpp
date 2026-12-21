#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "ratepricer/options.hpp"
#include "ratepricer/short_rate.hpp"

namespace py = pybind11;
using namespace ratepricer;
using release = py::call_guard<py::gil_scoped_release>;

PYBIND11_MODULE(_core, m) {
    m.doc() = "C++ pricing core";

    py::enum_<OptionType>(m, "OptionType")
        .value("Call", OptionType::Call)
        .value("Put", OptionType::Put);
    py::enum_<Exercise>(m, "Exercise")
        .value("European", Exercise::European)
        .value("American", Exercise::American);

    py::class_<Option>(m, "Option")
        .def(py::init([](double spot, double strike, double rate, double vol, double maturity,
                         OptionType type, double dividend) {
                 Option o{spot, strike, rate, dividend, vol, maturity, type};
                 o.validate();

                 return o;
             }),
             py::arg("spot"), py::arg("strike"), py::arg("rate"), py::arg("vol"),
             py::arg("maturity"), py::arg("type") = OptionType::Call, py::arg("dividend") = 0.0)
        .def_readonly("spot", &Option::spot)
        .def_readonly("strike", &Option::strike)
        .def_readonly("rate", &Option::rate)
        .def_readonly("dividend", &Option::dividend)
        .def_readonly("vol", &Option::vol)
        .def_readonly("maturity", &Option::maturity)
        .def_readonly("type", &Option::type);

    py::class_<Greeks>(m, "Greeks")
        .def_readonly("delta", &Greeks::delta)
        .def_readonly("gamma", &Greeks::gamma)
        .def_readonly("vega", &Greeks::vega)
        .def_readonly("theta", &Greeks::theta)
        .def_readonly("rho", &Greeks::rho);

    py::class_<McResult>(m, "McResult")
        .def_readonly("price", &McResult::price)
        .def_readonly("std_error", &McResult::std_error)
        .def_readonly("paths", &McResult::paths)
        .def("__repr__", [](const McResult& r) {
            return py::str("McResult(price={:.6f}, std_error={:.2e}, paths={})")
                .format(r.price, r.std_error, r.paths);
        });

    m.def("black_scholes", &black_scholes, py::arg("option"));
    m.def("black_scholes_greeks", &black_scholes_greeks, py::arg("option"));
    m.def("implied_volatility", &implied_volatility, py::arg("option"), py::arg("price"),
          "The volatility stored in `option` is ignored.");
    m.def("binomial", &binomial, py::arg("option"), py::arg("steps") = 1000,
          py::arg("exercise") = Exercise::European, release());
    m.def("mc_european", &mc_european, py::arg("option"), py::arg("paths") = 100000,
          py::arg("seed") = 42, py::arg("antithetic") = true, py::arg("control") = true, release());
    m.def("mc_asian", &mc_asian, py::arg("option"), py::arg("fixings"), py::arg("paths") = 100000,
          py::arg("seed") = 42, py::arg("control") = true, release());
    m.def("geometric_asian", &geometric_asian, py::arg("option"), py::arg("fixings"));
    m.def("mc_greeks", &mc_greeks, py::arg("option"), py::arg("paths") = 200000,
          py::arg("seed") = 42, release());

    py::class_<Vasicek>(m, "Vasicek")
        .def(py::init([](double r0, double kappa, double theta, double sigma) {
                 return Vasicek({r0, kappa, theta, sigma});
             }),
             py::arg("r0"), py::arg("kappa"), py::arg("theta"), py::arg("sigma"))
        .def("bond", py::vectorize(&Vasicek::bond), py::arg("maturity"))
        .def("zero_yield", py::vectorize(&Vasicek::yield), py::arg("maturity"))
        .def("bond_option", &Vasicek::bond_option, py::arg("strike"), py::arg("expiry"),
             py::arg("bond_maturity"), py::arg("type") = OptionType::Call)
        .def("simulate", &Vasicek::simulate, py::arg("horizon"), py::arg("steps"),
             py::arg("seed") = 42)
        .def("mc_bond", &Vasicek::mc_bond, py::arg("maturity"), py::arg("steps") = 100,
             py::arg("paths") = 20000, py::arg("seed") = 42, release());

    py::class_<Cir>(m, "Cir")
        .def(py::init([](double r0, double kappa, double theta, double sigma) {
                 return Cir({r0, kappa, theta, sigma});
             }),
             py::arg("r0"), py::arg("kappa"), py::arg("theta"), py::arg("sigma"))
        .def("bond", py::vectorize(&Cir::bond), py::arg("maturity"))
        .def("zero_yield", py::vectorize(&Cir::yield), py::arg("maturity"))
        .def_property_readonly("feller", &Cir::feller)
        .def("simulate", &Cir::simulate, py::arg("horizon"), py::arg("steps"), py::arg("seed") = 42)
        .def("mc_bond", &Cir::mc_bond, py::arg("maturity"), py::arg("steps") = 100,
             py::arg("paths") = 20000, py::arg("seed") = 42, release());
}
