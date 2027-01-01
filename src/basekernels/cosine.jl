"""
    CosineKernel(; metric=Euclidean())

Cosine kernel with respect to the `metric`.

# Definition

For inputs ``x, x'`` and metric ``d(\\cdot, \\cdot)``, the cosine kernel is defined as
```math
k(x, x') = \\cos(\\pi d(x, x')).
```
By default, ``d`` is the Euclidean metric ``d(x, x') = \\|x - x'\\|_2``.

!!! warning "Only valid for one-dimensional inputs"
    With the default Euclidean metric, this kernel is positive definite only for
    one-dimensional inputs. For example, for three points in ``\\mathbb{R}^2`` with pairwise
    distances of 1, the kernel matrix has the eigenvalue ``-1``. Changing the length scale
    does not fix this.

    Valid alternatives for multi-dimensional inputs are
    - `CosineKernel() ∘ LinearTransform(W)` with a matrix `W` of size `(1, dim)`, which
      projects the inputs to one dimension,
    - `CosineKernel() ∘ SelectTransform([i])`, which uses only the `i`th dimension,
    - a [`KernelTensorProduct`](@ref) with one `CosineKernel` per dimension (for inputs
      given as [`ColVecs`](@ref) or [`RowVecs`](@ref)).

$METRIC_WARNING
"""
struct CosineKernel{M} <: SimpleKernel
    metric::M
end

CosineKernel(; metric=Euclidean()) = CosineKernel(metric)

kappa(::CosineKernel, d::Real) = cospi(d)

metric(k::CosineKernel) = k.metric

Base.show(io::IO, k::CosineKernel) = print(io, "Cosine Kernel (metric = ", k.metric, ")")
