#pragma once
#include <torch/torch.h>
#include <cmath>
#include <memory>
#include <string>
#include <vector>

namespace ckan {

// Complex values are represented as a pair of real tensors (re, im).
struct Cx
{
    torch::Tensor re;
    torch::Tensor im;

    Cx() = default;

    Cx(const torch::Tensor& r,
       const torch::Tensor& i)
        : re(r), im(i)
    {
    }
    void createFromTensor (const torch::Tensor& t)
    {
        re = t[0];
        im = t[1];
    }

    explicit Cx(const torch::Tensor& r)
        : re(r), im(torch::zeros_like(r))
    {
    }
    torch::Tensor tensor()
    {
        return torch::stack({re, im});
    }
};

//--------------------------------------------------
// Basic operators
//--------------------------------------------------

inline Cx operator+(const Cx& a, const Cx& b)
{
    return {
        a.re + b.re,
        a.im + b.im
    };
}

inline Cx operator-(const Cx& a, const Cx& b)
{
    return {
        a.re - b.re,
        a.im - b.im
    };
}

inline Cx operator-(const Cx& z)
{
    return {
        -z.re,
        -z.im
    };
}

inline Cx operator*(const Cx& a, const Cx& b)
{
    return {
        a.re * b.re - a.im * b.im,
        a.re * b.im + a.im * b.re
    };
}

inline Cx operator/(const Cx& a, const Cx& b)
{
    auto den = b.re * b.re + b.im * b.im;

    return {
        (a.re * b.re + a.im * b.im) / den,
        (a.im * b.re - a.re * b.im) / den
    };
}

//--------------------------------------------------
// Scalar operators
//--------------------------------------------------

inline Cx operator*(const Cx& z, double s)
{
    return {
        z.re * s,
        z.im * s
    };
}

inline Cx operator*(double s, const Cx& z)
{
    return z * s;
}

inline Cx operator/(const Cx& z, double s)
{
    return {
        z.re / s,
        z.im / s
    };
}

inline Cx operator+(const Cx& z, double s)
{
    return {
        z.re + s,
        z.im
    };
}

inline Cx operator+(double s, const Cx& z)
{
    return z + s;
}

inline Cx operator-(const Cx& z, double s)
{
    return {
        z.re - s,
        z.im
    };
}

inline Cx operator-(double s, const Cx& z)
{
    return {
        s - z.re,
        -z.im
    };
}

//--------------------------------------------------
// Compound assignment
//--------------------------------------------------

inline Cx& operator+=(Cx& a, const Cx& b)
{
    a.re += b.re;
    a.im += b.im;
    return a;
}

inline Cx& operator-=(Cx& a, const Cx& b)
{
    a.re -= b.re;
    a.im -= b.im;
    return a;
}

inline Cx& operator*=(Cx& a, const Cx& b)
{
    auto re = a.re * b.re - a.im * b.im;
    auto im = a.re * b.im + a.im * b.re;

    a.re = re;
    a.im = im;

    return a;
}

//--------------------------------------------------
// Complex helpers
//--------------------------------------------------

inline Cx conj(const Cx& z)
{
    return {
        z.re,
        -z.im
    };
}

inline torch::Tensor abs2(const Cx& z)
{
    return z.re * z.re + z.im * z.im;
}

inline torch::Tensor abs(const Cx& z)
{
    return torch::sqrt(abs2(z));
}

inline torch::Tensor arg(const Cx& z)
{
    return torch::atan2(z.im, z.re);
}

//--------------------------------------------------
// Integer powers
//--------------------------------------------------

inline Cx pow(Cx z, int n)
{
    if (n == 0)
    {
        auto one = torch::ones_like(z.re);

        return {
            one,
            torch::zeros_like(one)
        };
    }

    if (n < 0)
    {
        auto one = torch::ones_like(z.re);

        Cx inv{
            one,
            torch::zeros_like(one)
        };

        inv = inv / z;

        return pow(inv, -n);
    }

    auto one = torch::ones_like(z.re);

    Cx result{
        one,
        torch::zeros_like(one)
    };

    while (n)
    {
        if (n & 1)
            result *= z;

        z *= z;
        n >>= 1;
    }

    return result;
}

//--------------------------------------------------
// exp(z)
// exp(a+ib)=exp(a)(cos b+i sin b)
//--------------------------------------------------

inline Cx exp(const Cx& z)
{
    auto e = torch::exp(z.re);

    return {
        e * torch::cos(z.im),
        e * torch::sin(z.im)
    };
}

//--------------------------------------------------
// log(z)
// log(r e^(iθ)) = log(r)+iθ
//--------------------------------------------------

inline Cx log(const Cx& z)
{
    return {
        torch::log(abs(z)),
        arg(z)
    };
}

//--------------------------------------------------
// sin(z)
//--------------------------------------------------

inline Cx sin(const Cx& z)
{
    return {
        torch::sin(z.re) * torch::cosh(z.im),
        torch::cos(z.re) * torch::sinh(z.im)
    };
}

//--------------------------------------------------
// cos(z)
//--------------------------------------------------

inline Cx cos(const Cx& z)
{
    return {
        torch::cos(z.re) * torch::cosh(z.im),
        -torch::sin(z.re) * torch::sinh(z.im)
    };
}

//--------------------------------------------------
// tan(z)
//--------------------------------------------------

inline Cx tan(const Cx& z)
{
    return sin(z) / cos(z);
}

inline Cx add(const Cx& a, const Cx& b) {
    return {a.re + b.re, a.im + b.im};
}
inline Cx cmul(const Cx& a, const Cx& b) {
    return {a.re * b.re - a.im * b.im,
            a.re * b.im + a.im * b.re};
}

inline Cx zeros_like(const torch::Tensor& t) {
    return {torch::zeros_like(t), torch::zeros_like(t)};
}
inline torch::Tensor squared_abs(const Cx& a) {
    return a.re.square() + a.im.square();
}

// Variant A: holomorphic polynomial edge functions.
// Each edge phi_ji(z) = sum_k c_jik z^k is entire. Sums and
// compositions of these edges remain holomorphic.
struct HolomorphicKANImpl : torch::nn::Module {
    int64_t in_features, out_features, degree;
    std::vector<torch::Tensor> ar, ai; // [degree+1] per edge

    HolomorphicKANImpl(int64_t in_f, int64_t out_f, int64_t deg)
        : in_features(in_f), out_features(out_f), degree(deg) {
        TORCH_CHECK(in_f > 0 && out_f > 0 && deg >= 1, "Invalid HolomorphicKAN dimensions");
        for (int64_t j = 0; j < out_features; ++j) {
            for (int64_t i = 0; i < in_features; ++i) {
                auto r = torch::zeros({degree + 1}, torch::kFloat32);
                auto im = torch::zeros({degree + 1}, torch::kFloat32);
                // Small random higher-order coefficients; nonzero linear term.
                r[1] = 0.1 * torch::randn({});
                im[1] = 0.1 * torch::randn({});
                if (degree >= 2) {
                    r.slice(0, 2).normal_(0.0, 0.01);
                    im.slice(0, 2).normal_(0.0, 0.01);
                }
                ar.push_back(register_parameter("ar_" + std::to_string(j) + "_" + std::to_string(i), r));
                ai.push_back(register_parameter("ai_" + std::to_string(j) + "_" + std::to_string(i), im));
            }
        }
    }

    Cx forward(const Cx& z) {
        TORCH_CHECK(z.re.dim() == 2 && z.im.sizes() == z.re.sizes(), "Expected [batch, features] real/imag tensors");
        TORCH_CHECK(z.re.size(1) == in_features, "Incorrect input feature count");
        std::vector<torch::Tensor> out_r, out_i;
        for (int64_t j = 0; j < out_features; ++j) {
            auto yr = torch::zeros({z.re.size(0)}, z.re.options());
            auto yi = torch::zeros({z.re.size(0)}, z.re.options());
            for (int64_t i = 0; i < in_features; ++i) {
                const auto idx = j * in_features + i;
                auto xr = z.re.select(1, i);
                auto xi = z.im.select(1, i);
                auto pr = torch::ones_like(xr);
                auto pi = torch::zeros_like(xi);
                auto er = torch::zeros_like(xr);
                auto ei = torch::zeros_like(xi);
                for (int64_t k = 0; k <= degree; ++k) {
                    er = er + ar[idx][k] * pr - ai[idx][k] * pi;
                    ei = ei + ar[idx][k] * pi + ai[idx][k] * pr;
                    auto nr = pr * xr - pi * xi;
                    auto ni = pr * xi + pi * xr;
                    pr = nr; pi = ni;
                }
                yr = yr + er; yi = yi + ei;
            }
            out_r.push_back(yr);
            out_i.push_back(yi);
        }
        return {torch::stack(out_r, 1), torch::stack(out_i, 1)};
    }
};
TORCH_MODULE(HolomorphicKAN);

// Cubic cardinal B-spline basis B3(t), compact support [-2,2].
inline torch::Tensor cubic_bspline(const torch::Tensor& t) {
    auto a = torch::abs(t);
    auto inner = (2.0 / 3.0) - a.square() + 0.5 * a.pow(3);
    auto outer = torch::pow(torch::clamp_min(2.0 - a, 0.0), 3) / 6.0;
    return torch::where(a < 1.0, inner,
           torch::where(a < 2.0, outer, torch::zeros_like(t)));
}

// Variant B: general C -> C map, treated as R^2 -> R^2.
// Each edge is a tensor-product cubic B-spline in (Re(z), Im(z)).
struct ComplexSplineKANImpl : torch::nn::Module {
    int64_t in_features, out_features, intervals, basis_count;
    double xmin, xmax, ymin, ymax;
    torch::Tensor coeff_re, coeff_im; // [out, in, basis_count*basis_count]

    ComplexSplineKANImpl(int64_t in_f, int64_t out_f, int64_t n_intervals = 8,
                         double x_min = -1.5, double x_max = 1.5,
                         double y_min = -1.5, double y_max = 1.5)
        : in_features(in_f), out_features(out_f), intervals(n_intervals),
          basis_count(n_intervals + 3), xmin(x_min), xmax(x_max), ymin(y_min), ymax(y_max) {
        TORCH_CHECK(in_f > 0 && out_f > 0 && n_intervals >= 2, "Invalid spline KAN dimensions");
        TORCH_CHECK(xmax > xmin && ymax > ymin, "Invalid spline domain");
        std::vector<int64_t> shape{out_features, in_features, basis_count * basis_count};
        coeff_re = register_parameter("coeff_re", torch::zeros(shape).normal_(0.0, 0.02));
        coeff_im = register_parameter("coeff_im", torch::zeros(shape).normal_(0.0, 0.02));
    }

    torch::Tensor basis(const torch::Tensor& x, double lo, double hi) {
        const double h = (hi - lo) / static_cast<double>(intervals);
        auto q = (x - lo) / h;
        std::vector<torch::Tensor> cols;
        // Shifted cardinal basis; the extra three functions cover both boundaries.
        for (int64_t k = -1; k < intervals + 2; ++k)
            cols.push_back(cubic_bspline(q - static_cast<double>(k)));
        return torch::stack(cols, 1); // [batch, basis_count]
    }

    Cx forward(const Cx& z) {
        TORCH_CHECK(z.re.dim() == 2 && z.im.sizes() == z.re.sizes(), "Expected [batch, features] tensors");
        TORCH_CHECK(z.re.size(1) == in_features, "Incorrect input feature count");
        std::vector<torch::Tensor> yr, yi;
        for (int64_t j = 0; j < out_features; ++j) {
            auto sum_r = torch::zeros({z.re.size(0)}, z.re.options());
            auto sum_i = torch::zeros({z.re.size(0)}, z.re.options());
            for (int64_t i = 0; i < in_features; ++i) {
                auto bx = basis(z.re.select(1, i), xmin, xmax);
                auto by = basis(z.im.select(1, i), ymin, ymax);
                auto features = (bx.unsqueeze(2) * by.unsqueeze(1)).reshape({z.re.size(0), -1});
                sum_r = sum_r + torch::matmul(features, coeff_re[j][i]);
                sum_i = sum_i + torch::matmul(features, coeff_im[j][i]);
            }
            yr.push_back(sum_r); yi.push_back(sum_i);
        }
        return {torch::stack(yr, 1), torch::stack(yi, 1)};
    }
};
TORCH_MODULE(ComplexSplineKAN);

// Finite-difference Cauchy-Riemann penalty for scalar-output maps.
// CR: u_x = v_y and u_y = -v_x. Differentiable w.r.t. model parameters.
template <typename Model>
torch::Tensor cr_penalty(Model& model, const torch::Tensor& x,
                         const torch::Tensor& y, double h = 1e-3) {
    auto eval = [&](const torch::Tensor& xx, const torch::Tensor& yy) {
        return model->forward({xx, yy});
    };
    auto xp = eval(x + h, y), xm = eval(x - h, y);
    auto yp = eval(x, y + h), ym = eval(x, y - h);
    auto ux = (xp.re - xm.re) / (2.0 * h);
    auto vx = (xp.im - xm.im) / (2.0 * h);
    auto uy = (yp.re - ym.re) / (2.0 * h);
    auto vy = (yp.im - ym.im) / (2.0 * h);
    return (ux - vy).square().mean() + (uy + vx).square().mean();
}

inline torch::Tensor mse_complex(const Cx& pred, const Cx& target) {
    return (pred.re - target.re).square().mean() +
           (pred.im - target.im).square().mean();
}

} // namespace ckan
