"""
    MaternKernel(; ν::Real=1.5, metric=Euclidean())

Matérn kernel of order `ν` with respect to the `metric`.

# Definition

For inputs ``x, x'`` and metric ``d(\\cdot, \\cdot)``, the Matérn kernel of order
``\\nu > 0`` is defined as
```math
k(x,x';\\nu) = \\frac{2^{1-\\nu}}{\\Gamma(\\nu)}\\big(\\sqrt{2\\nu} d(x, x')\\big)^{\\nu} K_\\nu\\big(\\sqrt{2\\nu} d(x, x')\\big),
```
where ``\\Gamma`` is the Gamma function and ``K_{\\nu}`` is the modified Bessel function of
the second kind of order ``\\nu``.
By default, ``d`` is the Euclidean metric ``d(x, x') = \\|x - x'\\|_2``.

A Gaussian process with a Matérn kernel is ``\\lceil \\nu \\rceil - 1``-times
differentiable in the mean-square sense.

!!! note

    Differentiation with respect to the order ν is not currently supported.

$METRIC_WARNING
See also: [`Matern12Kernel`](@ref), [`Matern32Kernel`](@ref), [`Matern52Kernel`](@ref), [`Matern72Kernel`](@ref)
"""
struct MaternKernel{Tν<:Real,M} <: SimpleKernel
    ν::Tν
    metric::M

    function MaternKernel(ν::Real, metric)
        @check_args(MaternKernel, ν, ν > zero(ν), "ν > 0")
        return new{typeof(ν),typeof(metric)}(ν, metric)
    end
end

MaternKernel(; nu::Real = 1.5, ν::Real = nu, metric = Euclidean()) = MaternKernel(ν, metric)

@functor MaternKernel

@inline kappa(k::MaternKernel, d::Real) = _matern(k.ν, d)

function _matern(ν::Real, d::Real)
    if iszero(_primal(d))
        # Taylor expansion, for correct first and second derivatives. The latter only exists
        # for `ν > 1`.
        c = ν > 1 ? -ν / (ν - 1) : zero(float(ν))
        return one(d) + c * d^2 / 2
    else
        y = sqrt(2ν) * d
        b = log(besselk(ν, y))
        return exp((one(d) - ν) * oftype(y, logtwo) - loggamma(ν) + ν * log(y) + b)
    end
end

metric(k::MaternKernel) = k.metric

# Broadcast instead of `map`, which is used for other kernels: on Julia < 1.13 Enzyme does not
# detect in `map` that `ν` is constant, and there is no derivative of `besselk` with respect to
# its order.
function kernelmatrix(k::MaternKernel, x::AbstractVector, y::AbstractVector)
    validate_inputs(k, x, y)
    return Base.Fix1(kappa, k).(pairwise(metric(k), x, y))
end

function kernelmatrix(k::MaternKernel, x::AbstractVector)
    return Base.Fix1(kappa, k).(pairwise(metric(k), x))
end

function kernelmatrix_diag(k::MaternKernel, x::AbstractVector, y::AbstractVector)
    return Base.Fix1(kappa, k).(colwise(metric(k), x, y))
end

function kernelmatrix_diag(k::MaternKernel, x::AbstractVector)
    return Base.Fix1(kappa, k).(colwise(metric(k), x))
end

function Base.show(io::IO, κ::MaternKernel)
    return print(io, "Matern Kernel (ν = ", κ.ν, ", metric = ", κ.metric, ")")
end

## Matern12Kernel = ExponentialKernel aliased in exponential.jl

"""
    Matern32Kernel(; metric=Euclidean())

Matérn kernel of order ``3/2`` with respect to the `metric`.

# Definition

For inputs ``x, x'`` and metric ``d(\\cdot, \\cdot)``, the Matérn kernel of order ``3/2`` is
 given by
```math
k(x, x') = \\big(1 + \\sqrt{3} d(x, x') \\big) \\exp\\big(- \\sqrt{3} d(x, x') \\big).
```
By default, ``d`` is the Euclidean metric ``d(x, x') = \\|x - x'\\|_2``.

$METRIC_WARNING
See also: [`MaternKernel`](@ref)
"""
@kwdef struct Matern32Kernel{M} <: SimpleKernel
    metric::M = Euclidean()
end

function kappa(::Matern32Kernel, d::Real)
    s = sqrt(3 * one(d))
    return (1 + s * d) * exp(-s * d)
end

metric(k::Matern32Kernel) = k.metric

function Base.show(io::IO, k::Matern32Kernel)
    return print(io, "Matern 3/2 Kernel (metric = ", k.metric, ")")
end

"""
    Matern52Kernel(; metric=Euclidean())

Matérn kernel of order ``5/2`` with respect to the `metric`.

# Definition

For inputs ``x, x'`` and metric ``d(\\cdot, \\cdot)``, the Matérn kernel of order ``5/2`` is
given by
```math
k(x, x') = \\bigg(1 + \\sqrt{5} d(x, x') + \\frac{5}{3} d(x, x')^2\\bigg)
           \\exp\\big(- \\sqrt{5} d(x, x') \\big).
```
By default, ``d`` is the Euclidean metric ``d(x, x') = \\|x - x'\\|_2``.

$METRIC_WARNING
See also: [`MaternKernel`](@ref)
"""
@kwdef struct Matern52Kernel{M} <: SimpleKernel
    metric::M = Euclidean()
end

function kappa(::Matern52Kernel, d::Real)
    s = sqrt(5 * one(d))
    return (1 + s * d + 5 * d^2 / 3) * exp(-s * d)
end

metric(k::Matern52Kernel) = k.metric

function Base.show(io::IO, k::Matern52Kernel)
    return print(io, "Matern 5/2 Kernel (metric = ", k.metric, ")")
end

"""
    Matern72Kernel(; metric=Euclidean())

Matérn kernel of order ``7/2`` with respect to the `metric`.

# Definition

For inputs ``x, x'`` and metric ``d(\\cdot, \\cdot)``, the Matérn kernel of order ``7/2`` is
given by
```math
k(x, x') = \\bigg(1 + \\sqrt{7} d(x, x') + \\frac{14}{5} d(x, x')^2 + 
           \\frac{7\\sqrt{7}}{15} d(x, x')^3\\bigg)\\exp\\big(- \\sqrt{7} d(x, x') \\big).
```
By default, ``d`` is the Euclidean metric ``d(x, x') = \\|x - x'\\|_2``.

$METRIC_WARNING
See also: [`MaternKernel`](@ref)
"""
@kwdef struct Matern72Kernel{M} <: SimpleKernel
    metric::M = Euclidean()
end

function kappa(::Matern72Kernel, d::Real)
    s = sqrt(7 * one(d))
    return (1 + s * d + 14 * d^2 / 5 + 7 * s * d^3 / 15) * exp(-s * d)
end

metric(k::Matern72Kernel) = k.metric

function Base.show(io::IO, k::Matern72Kernel)
    return print(io, "Matern 7/2 Kernel (metric = ", k.metric, ")")
end
