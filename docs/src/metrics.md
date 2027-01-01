# Metrics

`SimpleKernel` implementations rely on [Distances.jl](https://github.com/JuliaStats/Distances.jl) for efficiently computing the pairwise matrix.
This requires a distance measure or metric, such as the commonly used `SqEuclidean` and `Euclidean`.

The metric used by a given kernel type is specified as
```julia
KernelFunctions.metric(::CustomKernel) = SqEuclidean()
```

The metrics `Euclidean`, `SqEuclidean` and `DotProduct`, which most kernels are based on, are an exception: for matrices of `Float32` and `Float64` numbers, they are evaluated with [Tullio.jl](https://github.com/mcabbott/Tullio.jl).
For large inputs this uses all threads that Julia was started with.

However, there are kernels that can be implemented efficiently using "metrics" that do not respect all the definitions expected by Distances.jl. For this reason, KernelFunctions.jl provides additional "metrics" such as `DotProduct` ($\langle x, y \rangle$) and `Delta` ($\delta(x,y)$).

## Metrics and positive definiteness

A valid kernel must be positive definite, i.e., all of its kernel matrices must be positive semi-definite.
Using a metric, even one that satisfies all the axioms of a distance, does **not** guarantee this.
Whether `k(x, y) = f(d(x, y))` is positive definite depends on the function `f`, the metric `d`, and the input space.
KernelFunctions.jl does not check it for you.

For example, the squared exponential kernel is positive definite with the default `Euclidean` metric but not with the `Cityblock` metric:

```jldoctest
julia> using KernelFunctions, Distances, LinearAlgebra

julia> x = vec([[a, b] for a in -1.0:1.0, b in -1.0:1.0]);

julia> isposdef(kernelmatrix(SqExponentialKernel(), x))
true

julia> isposdef(kernelmatrix(SqExponentialKernel(; metric=Cityblock()), x))
false
```

The `ExponentialKernel`, on the other hand, is positive definite with both of these metrics.

The input space matters as well: even with the default `Euclidean` metric, the [`CosineKernel`](@ref) is positive definite only for one-dimensional inputs.

Geodesic distances on curved spaces are another common pitfall: a squared exponential kernel based on the geodesic distance of a non-flat manifold is not positive definite for all length scales[^FLH].
In particular, `SqExponentialKernel(; metric=SphericalAngle())` is not a valid kernel on the sphere.

Unless you have a proof that a specific combination of kernel and metric is positive definite, you should assume that it is not.
A positive definite kernel matrix for some set of inputs is not a proof.
If you want to compare inputs in a different geometry, a safe alternative is to apply a [transformation](@ref input_transforms) to the inputs of a valid kernel, which always preserves positive definiteness.

[^FLH]: A. Feragen, F. Lauze & S. Hauberg (2015). [Geodesic Exponential Kernels: When Curvature and Linearity Conflict](https://www.cv-foundation.org/openaccess/content_cvpr_2015/papers/Feragen_Geodesic_Exponential_Kernels_2015_CVPR_paper.pdf). CVPR.

## Adding a new metric

If you want to create a new "metric" just implement the following:

```julia
struct Delta <: Distances.PreMetric
end

@inline function Distances._evaluate(::Delta,a::AbstractVector{T},b::AbstractVector{T}) where {T}
    @boundscheck if length(a) != length(b)
        throw(DimensionMismatch("first array has length $(length(a)) which does not match the length of the second, $(length(b))."))
    end
    return a==b
end

@inline (dist::Delta)(a::AbstractArray,b::AbstractArray) = Distances._evaluate(dist,a,b)
@inline (dist::Delta)(a::Number,b::Number) = a==b
```
