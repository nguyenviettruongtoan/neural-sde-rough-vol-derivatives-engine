#include <algorithm>
#include <cmath>
#include <pybind11/numpy.h>
#include <vector>
namespace py = pybind11;
using Array = py::array_t<double, py::array::c_style | py::array::forcecast>;

void check(const Array &shocks, int drivers, double maturity) {
  if (shocks.ndim() != 3 || shocks.shape(2) != drivers || shocks.shape(1) < 1 ||
      !(maturity > 0))
    throw py::value_error(
        "expected paths x steps x drivers and positive maturity");
}

// Unit spot. Return spot, variance, integrated variance and the W integral.
Array rough(Array shocks, double maturity, double h, double eta, double rho,
            double xi) {
  check(shocks, 3, maturity);
  if (!(h > 0 && h <= 0.5 && eta >= 0 && std::abs(rho) <= 1 && xi > 0))
    throw py::value_error("invalid rough parameters");
  auto z = shocks.unchecked<3>();
  const int paths = z.shape(0), n = z.shape(1);
  Array result({paths, n + 1, 4});
  auto out = result.mutable_unchecked<3>();
  py::gil_scoped_release release;
  const double dt = maturity / n, scale = std::pow(dt, h),
               orth = std::sqrt(1 - rho * rho);
  const double beta = h + 0.5, corr = std::sqrt(2 * h) / beta;
  const double bridge = std::sqrt(std::max(0., 1 - corr * corr));
  std::vector<double> weight(n), correction(n), history(n);
  // Store the tail reversed for contiguous dot products.
  double variance = 1;
  for (int lag = 0; lag < n; ++lag) {
    if (lag) {
      double w = corr * (std::pow(lag + 1, beta) - std::pow(lag, beta));
      weight[n - lag] = w;
      variance += w * w;
    }
    correction[lag] = 0.5 * eta * eta * scale * scale * variance;
  }
  for (int p = 0; p < paths; ++p) {
    double spot = 1, v = xi, q = 0, i = 0;
    out(p, 0, 0) = 1;
    out(p, 0, 1) = xi;
    out(p, 0, 2) = out(p, 0, 3) = 0;
    for (int j = 0; j < n; ++j) {
      history[j] = z(p, j, 0);
      double increment = std::sqrt(v * dt);
      spot *= std::exp(increment * (rho * history[j] + orth * z(p, j, 2)) -
                       0.5 * v * dt);
      q += v * dt;
      i += increment * history[j];
      double y = corr * history[j] + bridge * z(p, j, 1);
      for (int k = 0; k < j; ++k)
        y += weight[n - j + k] * history[k];
      v = xi * std::exp(eta * scale * y - correction[j]);
      out(p, j + 1, 0) = spot;
      out(p, j + 1, 1) = v;
      out(p, j + 1, 2) = q;
      out(p, j + 1, 3) = i;
    }
  }
  return result;
}

// Andersen QE-M with trapezoidal integrated variance.
Array qe(Array shocks, double maturity, double v0, double kappa, double theta,
         double sigma, double rho) {
  check(shocks, 2, maturity);
  if (!(v0 >= 0 && kappa > 0 && theta > 0 && sigma > 0 && std::abs(rho) <= 1))
    throw py::value_error("invalid Heston parameters");
  auto z = shocks.unchecked<3>();
  int paths = z.shape(0), n = z.shape(1);
  Array result({paths, 2});
  auto out = result.mutable_unchecked<2>();
  py::gil_scoped_release release;
  double dt = maturity / n, decay = std::exp(-kappa * dt),
         loss = -std::expm1(-kappa * dt);
  double b = 0.5 * dt * (kappa * rho / sigma - 0.5) + rho / sigma;
  double d = 0.5 * dt * (1 - rho * rho), a = b + d / 2;
  for (int p = 0; p < paths; ++p) {
    double v = v0, x = 0;
    for (int j = 0; j < n; ++j) {
      double m = theta * loss + v * decay;
      double psi = sigma * sigma * loss * (v * decay + 0.5 * theta * loss) /
                   (kappa * m * m);
      double next, log_mgf;
      if (psi <= 1.5) {
        double r = 2 / psi;
        double b2 = r - 1 + std::sqrt(r * (r - 1));
        double scale = m / (1 + b2), denominator = 1 - 2 * a * scale;
        if (denominator <= 0)
          throw std::domain_error("QE moment undefined; refine grid");
        double normal = std::sqrt(b2) + z(p, j, 0);
        next = scale * normal * normal;
        log_mgf = a * scale * b2 / denominator - 0.5 * std::log(denominator);
      } else {
        double mass = (psi - 1) / (psi + 1), rate = (1 - mass) / m;
        if (rate <= a)
          throw std::domain_error("QE moment undefined; refine grid");
        double survival = 0.5 * std::erfc(z(p, j, 0) / std::sqrt(2.));
        next =
            survival >= 1 - mass ? 0 : std::log((1 - mass) / survival) / rate;
        log_mgf = std::log(mass + (1 - mass) * rate / (rate - a));
      }
      x += b * next - log_mgf - 0.5 * d * v +
           std::sqrt(d * (v + next)) * z(p, j, 1);
      v = next;
    }
    out(p, 0) = std::exp(x);
    out(p, 1) = v;
  }
  return result;
}
PYBIND11_MODULE(native, m) {
  m.def("rough", &rough);
  m.def("qe", &qe);
}
