"""
    kernelmatrix!(K::AbstractMatrix, κ::Kernel, x::AbstractVector)
    kernelmatrix!(K::AbstractMatrix, κ::Kernel, x::AbstractVector, y::AbstractVector)

In-place version of [`kernelmatrix`](@ref) where pre-allocated matrix `K` will be
overwritten with the kernel matrix.

    kernelmatrix!(K::AbstractMatrix, κ::Kernel, X::AbstractMatrix; obsdim)
    kernelmatrix!(
        K::AbstractMatrix,
        κ::Kernel,
        X::AbstractMatrix,
        Y::AbstractMatrix;
        obsdim,
    )

If `obsdim=1`, equivalent to `kernelmatrix!(K, κ, RowVecs(X))` and
`kernelmatrix(K, κ, RowVecs(X), RowVecs(Y))`, respectively.
If `obsdim=2`, equivalent to `kernelmatrix!(K, κ, ColVecs(X))` and
`kernelmatrix(K, κ, ColVecs(X), ColVecs(Y))`, respectively.

See also: [`ColVecs`](@ref), [`RowVecs`](@ref)
"""
kernelmatrix!

"""
    kernelmatrix([T::Type,] κ::Kernel, x::AbstractVector)

Compute the kernel `κ` for each pair of inputs in `x`.
Returns a matrix of size `(length(x), length(x))` satisfying
`kernelmatrix(κ, x)[p, q] == κ(x[p], x[q])`.

    kernelmatrix([T::Type,] κ::Kernel, x::AbstractVector, y::AbstractVector)

Compute the kernel `κ` for each pair of inputs in `x` and `y`.
Returns a matrix of size `(length(x), length(y))` satisfying
`kernelmatrix(κ, x, y)[p, q] == κ(x[p], y[q])`.

    kernelmatrix([T::Type,] κ::Kernel, X::AbstractMatrix; obsdim)
    kernelmatrix([T::Type,] κ::Kernel, X::AbstractMatrix, Y::AbstractMatrix; obsdim)

If `obsdim=1`, equivalent to `kernelmatrix([T,] κ, RowVecs(X))` and
`kernelmatrix([T,] κ, RowVecs(X), RowVecs(Y))`, respectively.
If `obsdim=2`, equivalent to `kernelmatrix([T,] κ, ColVecs(X))` and
`kernelmatrix([T,] κ, ColVecs(X), ColVecs(Y))`, respectively.

The optional first argument `T` is the desired type of the returned matrix, for example
`Matrix{Float32}`. If it is omitted, the output type is determined by the kernel and the
inputs. If it is given, the kernel matrix is computed as without `T` and then converted with
`convert(T, K)`, so its entries can differ from the values above, e.g. due to rounding.

Package extensions add specialized methods for some types:
- `PDMat` (requires PDMats.jl): only for a single collection of inputs; a small term is
  added to the diagonal to ensure positive definiteness.
- `Kronecker.KroneckerProduct` (requires Kronecker.jl): a lazy Kronecker product, only for
  some multi-output kernels and inputs.

# Examples

```jldoctest
julia> x = [0.0, 1.0, 2.0];

julia> kernelmatrix(LinearKernel(), x)
3×3 Matrix{Float64}:
 0.0  0.0  0.0
 0.0  1.0  2.0
 0.0  2.0  4.0

julia> kernelmatrix(Matrix{Float32}, LinearKernel(), x)
3×3 Matrix{Float32}:
 0.0  0.0  0.0
 0.0  1.0  2.0
 0.0  2.0  4.0
```

See also: [`ColVecs`](@ref), [`RowVecs`](@ref)
"""
kernelmatrix

"""
    kernelmatrix_diag!(K::AbstractVector, κ::Kernel, x::AbstractVector)
    kernelmatrix_diag!(K::AbstractVector, κ::Kernel, x::AbstractVector, y::AbstractVector)

In place version of [`kernelmatrix_diag`](@ref).

    kernelmatrix_diag!(K::AbstractVector, κ::Kernel, X::AbstractMatrix; obsdim)
    kernelmatrix_diag!(
        K::AbstractVector,
        κ::Kernel,
        X::AbstractMatrix,
        Y::AbstractMatrix;
        obsdim
    )

If `obsdim=1`, equivalent to `kernelmatrix_diag!(K, κ, RowVecs(X))` and
`kernelmatrix_diag!(K, κ, RowVecs(X), RowVecs(Y))`, respectively.
If `obsdim=2`, equivalent to `kernelmatrix_diag!(K, κ, ColVecs(X))` and
`kernelmatrix_diag!(K, κ, ColVecs(X), ColVecs(Y))`, respectively.

See also: [`ColVecs`](@ref), [`RowVecs`](@ref)
"""
kernelmatrix_diag!

"""
    kernelmatrix_diag(κ::Kernel, x::AbstractVector)

Compute the diagonal of `kernelmatrix(κ, x)` efficiently.

    kernelmatrix_diag(κ::Kernel, x::AbstractVector, y::AbstractVector)

Compute the diagonal of `kernelmatrix(κ, x, y)` efficiently.
Requires that `x` and `y` are the same length.

    kernelmatrix_diag(κ::Kernel, X::AbstractMatrix; obsdim)
    kernelmatrix_diag(κ::Kernel, X::AbstractMatrix, Y::AbstractMatrix; obsdim)

If `obsdim=1`, equivalent to `kernelmatrix_diag(κ, RowVecs(X))` and
`kernelmatrix_diag(κ, RowVecs(X), RowVecs(Y))`, respectively.
If `obsdim=2`, equivalent to `kernelmatrix_diag(κ, ColVecs(X))` and
`kernelmatrix_diag(κ, ColVecs(X), ColVecs(Y))`, respectively.

See also: [`ColVecs`](@ref), [`RowVecs`](@ref)
"""
kernelmatrix_diag

#
# Kernel implementations. Generic fallbacks that depend only on kernel evaluation.
#

kernelmatrix!(K::AbstractMatrix, κ::Kernel, x::AbstractVector) = kernelmatrix!(K, κ, x, x)

function kernelmatrix!(K::AbstractMatrix, κ::Kernel, x::AbstractVector, y::AbstractVector)
    validate_inplace_dims(κ, K, x, y)
    K .= κ.(x, permutedims(y))
    return K
end

kernelmatrix(κ::Kernel, x::AbstractVector) = kernelmatrix(κ, x, x)

function kernelmatrix(::Type{T}, κ::Kernel, x::AbstractVector) where {T}
    return convert(T, kernelmatrix(κ, x))
end

function kernelmatrix(κ::Kernel, x::AbstractVector, y::AbstractVector)
    validate_inputs(κ, x, y)
    return κ.(_elements(x), permutedims(_elements(y)))
end

function kernelmatrix(::Type{T}, κ::Kernel, x::AbstractVector, y::AbstractVector) where {T}
    return convert(T, kernelmatrix(κ, x, y))
end

function kernelmatrix_diag!(K::AbstractVector, κ::Kernel, x::AbstractVector)
    validate_inplace_dims(κ, K, x)
    return map!(x -> κ(x, x), K, x)
end

function kernelmatrix_diag!(
    K::AbstractVector, κ::Kernel, x::AbstractVector, y::AbstractVector
)
    return map!(κ, K, x, y)
end

kernelmatrix_diag(κ::Kernel, x::AbstractVector) = map(x -> κ(x, x), _elements(x))

function kernelmatrix_diag(κ::Kernel, x::AbstractVector, y::AbstractVector)
    return map(κ, _elements(x), _elements(y))
end

#
# SimpleKernel optimisations.
#

function kernelmatrix!(K::AbstractMatrix, κ::SimpleKernel, x::AbstractVector)
    validate_inplace_dims(κ, K, x)
    pairwise!(metric(κ), K, x)
    return map!(x -> kappa(κ, x), K, K)
end

function kernelmatrix!(
    K::AbstractMatrix, κ::SimpleKernel, x::AbstractVector, y::AbstractVector
)
    validate_inplace_dims(κ, K, x, y)
    pairwise!(metric(κ), K, x, y)
    return map!(x -> kappa(κ, x), K, K)
end

function kernelmatrix(κ::SimpleKernel, x::AbstractVector)
    return map(x -> kappa(κ, x), pairwise(metric(κ), x))
end

function kernelmatrix(κ::SimpleKernel, x::AbstractVector, y::AbstractVector)
    validate_inputs(κ, x, y)
    return map(x -> kappa(κ, x), pairwise(metric(κ), x, y))
end

function kernelmatrix_diag(κ::SimpleKernel, x::AbstractVector)
    return map(x -> kappa(κ, x), colwise(metric(κ), x))
end

function kernelmatrix_diag(κ::SimpleKernel, x::AbstractVector, y::AbstractVector)
    return map(x -> kappa(κ, x), colwise(metric(κ), x, y))
end

#
# Wrapper methods for AbstractMatrix inputs to maintain obsdim interface.
#

const defaultobs = nothing

function kernelmatrix!(
    K::AbstractMatrix, κ::Kernel, X::AbstractMatrix; obsdim::Union{Int,Nothing}=defaultobs
)
    return kernelmatrix!(K, κ, vec_of_vecs(X; obsdim=obsdim))
end

function kernelmatrix!(
    K::AbstractMatrix,
    κ::Kernel,
    X::AbstractMatrix,
    Y::AbstractMatrix;
    obsdim::Union{Int,Nothing}=defaultobs,
)
    return kernelmatrix!(K, κ, vec_of_vecs(X; obsdim=obsdim), vec_of_vecs(Y; obsdim=obsdim))
end

function kernelmatrix(κ::Kernel, X::AbstractMatrix; obsdim::Union{Int,Nothing}=defaultobs)
    return kernelmatrix(κ, vec_of_vecs(X; obsdim=obsdim))
end

function kernelmatrix(
    ::Type{T}, κ::Kernel, X::AbstractMatrix; obsdim::Union{Int,Nothing}=defaultobs
) where {T}
    return kernelmatrix(T, κ, vec_of_vecs(X; obsdim=obsdim))
end

function kernelmatrix(κ::Kernel, X::AbstractMatrix, Y::AbstractMatrix; obsdim=defaultobs)
    return kernelmatrix(κ, vec_of_vecs(X; obsdim=obsdim), vec_of_vecs(Y; obsdim=obsdim))
end

function kernelmatrix(
    ::Type{T},
    κ::Kernel,
    X::AbstractMatrix,
    Y::AbstractMatrix;
    obsdim::Union{Int,Nothing}=defaultobs,
) where {T}
    return kernelmatrix(T, κ, vec_of_vecs(X; obsdim=obsdim), vec_of_vecs(Y; obsdim=obsdim))
end

function kernelmatrix_diag!(
    K::AbstractVector, κ::Kernel, X::AbstractMatrix; obsdim::Union{Int,Nothing}=defaultobs
)
    return kernelmatrix_diag!(K, κ, vec_of_vecs(X; obsdim=obsdim))
end

function kernelmatrix_diag!(
    K::AbstractVector,
    κ::Kernel,
    X::AbstractMatrix,
    Y::AbstractMatrix;
    obsdim::Union{Int,Nothing}=defaultobs,
)
    return kernelmatrix_diag!(
        K, κ, vec_of_vecs(X; obsdim=obsdim), vec_of_vecs(Y; obsdim=obsdim)
    )
end

function kernelmatrix_diag(
    κ::Kernel, X::AbstractMatrix; obsdim::Union{Int,Nothing}=defaultobs
)
    return kernelmatrix_diag(κ, vec_of_vecs(X; obsdim=obsdim))
end

function kernelmatrix_diag(
    κ::Kernel, X::AbstractMatrix, Y::AbstractMatrix; obsdim::Union{Int,Nothing}=defaultobs
)
    return kernelmatrix_diag(
        κ, vec_of_vecs(X; obsdim=obsdim), vec_of_vecs(Y; obsdim=obsdim)
    )
end
