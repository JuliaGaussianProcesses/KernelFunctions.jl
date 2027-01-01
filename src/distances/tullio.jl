# Evaluation of metrics for all pairs of columns (or rows) of matrices.

"""
    PairwiseBackend

Trait that describes which package evaluates a metric for all pairs of observations, see
[`KernelFunctions.pairwise_backend`](@ref).
"""
abstract type PairwiseBackend end

"""
    DistancesBackend()

Evaluate metrics with Distances.jl. Supports all metrics and types of arrays.
"""
struct DistancesBackend <: PairwiseBackend end

"""
    TullioBackend()

Evaluate metrics with Tullio.jl, which is multi-threaded for large inputs and does not suffer
from the cancellation errors of the `gemm`-based algorithm in Distances.jl.
"""
struct TullioBackend <: PairwiseBackend end

"""
    pairwise_backend(d::PreMetric)
    pairwise_backend(A::AbstractMatrix)
    pairwise_backend(::Type{T}) where {T}

Return the [`KernelFunctions.PairwiseBackend`](@ref) that is supported by the metric `d`, the
matrix `A`, or matrices with elements of type `T`.

It is `DistancesBackend()` by default. `TullioBackend()` is only used if it is supported by
the metric and all matrices. A metric `MyMetric` supports it if a method of
`KernelFunctions.tullio_pairwise!`, and for reverse-mode AD of
`KernelFunctions.pairwise_cotangents`, is implemented.
"""
pairwise_backend(::PreMetric) = DistancesBackend()
pairwise_backend(::Euclidean) = TullioBackend()
pairwise_backend(::SqEuclidean) = TullioBackend()
pairwise_backend(::DotProduct) = TullioBackend()

pairwise_backend(::AbstractMatrix) = DistancesBackend()
pairwise_backend(::StridedMatrix{T}) where {T} = pairwise_backend(T)

# Only for plain numbers. In particular, tracked numbers have to be handled by Distances.jl
# since the tape of ReverseDiff is not thread-safe.
pairwise_backend(::Type) = DistancesBackend()
pairwise_backend(::Type{Float32}) = TullioBackend()
pairwise_backend(::Type{Float64}) = TullioBackend()

function pairwise_backend(d::PreMetric, A::AbstractMatrix, As::AbstractMatrix...)
    return foldl(combine_backends, map(pairwise_backend, (d, A, As...)))
end

combine_backends(::PairwiseBackend, ::PairwiseBackend) = DistancesBackend()
combine_backends(::TullioBackend, ::TullioBackend) = TullioBackend()

for f in (:pairwise_cols, :pairwise_rows)
    f! = Symbol(f, :!)
    @eval begin
        $f(d::PreMetric, X::AbstractMatrix) = $f(pairwise_backend(d, X), d, X)
        function $f(d::PreMetric, X::AbstractMatrix, Y::AbstractMatrix)
            return $f(pairwise_backend(d, X, Y), d, X, Y)
        end
        function $f!(d::PreMetric, out::AbstractMatrix, X::AbstractMatrix)
            return $f!(pairwise_backend(d, out, X), d, out, X)
        end
        function $f!(
            d::PreMetric, out::AbstractMatrix, X::AbstractMatrix, Y::AbstractMatrix
        )
            return $f!(pairwise_backend(d, out, X, Y), d, out, X, Y)
        end
    end
end

## Distances.jl

pairwise_cols(::DistancesBackend, d, X) = Distances_pairwise(d, X; dims=2)
pairwise_cols(::DistancesBackend, d, X, Y) = Distances_pairwise(d, X, Y; dims=2)
pairwise_cols!(::DistancesBackend, d, out, X) = Distances.pairwise!(d, out, X; dims=2)
pairwise_cols!(::DistancesBackend, d, out, X, Y) = Distances.pairwise!(d, out, X, Y; dims=2)

pairwise_rows(::DistancesBackend, d, X) = Distances_pairwise(d, X; dims=1)
pairwise_rows(::DistancesBackend, d, X, Y) = Distances_pairwise(d, X, Y; dims=1)
pairwise_rows!(::DistancesBackend, d, out, X) = Distances.pairwise!(d, out, X; dims=1)
pairwise_rows!(::DistancesBackend, d, out, X, Y) = Distances.pairwise!(d, out, X, Y; dims=1)

## Tullio.jl

pairwise_cols(b::TullioBackend, d, X) = pairwise_cols(b, d, X, X)
function pairwise_cols(b::TullioBackend, d, X, Y)
    T = Distances.result_type(d, eltype(X), eltype(Y))
    return pairwise_cols!(b, d, Matrix{T}(undef, size(X, 2), size(Y, 2)), X, Y)
end
pairwise_cols!(b::TullioBackend, d, out, X) = pairwise_cols!(b, d, out, X, X)
function pairwise_cols!(::TullioBackend, d, out, X, Y)
    if size(X, 1) != size(Y, 1) || size(out) != (size(X, 2), size(Y, 2))
        throw(
            DimensionMismatch(
                "sizes of the inputs $(size(X)) and $(size(Y)) and of the output " *
                "$(size(out)) do not match",
            ),
        )
    end
    return tullio_pairwise!(d, out, X, Y)
end

# Reductions over rows are slow since they are not contiguous in memory
pairwise_rows(b::TullioBackend, d, X) = pairwise_cols(b, d, permutedims(X))
function pairwise_rows(b::TullioBackend, d, X, Y)
    return pairwise_cols(b, d, permutedims(X), permutedims(Y))
end
pairwise_rows!(b::TullioBackend, d, out, X) = pairwise_cols!(b, d, out, permutedims(X))
function pairwise_rows!(b::TullioBackend, d, out, X, Y)
    return pairwise_cols!(b, d, out, permutedims(X), permutedims(Y))
end

# `grad=false` since gradients are defined in KernelFunctionsChainRulesCoreExt
function tullio_pairwise!(::SqEuclidean, out, X, Y)
    return @tullio out[i, j] = (X[k, i] - Y[k, j])^2 grad = false
end
function tullio_pairwise!(::Euclidean, out, X, Y)
    return @tullio out[i, j] = sqrt <| (X[k, i] - Y[k, j])^2 grad = false
end
function tullio_pairwise!(::DotProduct, out, X, Y)
    return @tullio out[i, j] = X[k, i] * Y[k, j] grad = false
end

"""
    pairwise_cotangents(d::PreMetric, D, Δ, X, Y)

Cotangents of `X` and `Y` for the cotangent `Δ` of the matrix `D` of the metric `d` evaluated
for all pairs of columns of `X` and `Y`.
"""
function pairwise_cotangents end

pairwise_cotangents(::DotProduct, D, Δ, X, Y) = (Y * Δ', X * Δ)
pairwise_cotangents(::SqEuclidean, D, Δ, X, Y) = difference_cotangents(2 .* Δ, X, Y)
function pairwise_cotangents(::Euclidean, D, Δ, X, Y)
    # As in the rule for pairs of vectors, the derivative is defined as 0 for x == y
    W = map((δ, d) -> iszero(d) ? zero(δ / d) : δ / d, Δ, D)
    return difference_cotangents(W, X, Y)
end

# X̄[:, i] = ∑ⱼ W[i, j] (X[:, i] - Y[:, j]) and Ȳ[:, j] = ∑ᵢ W[i, j] (Y[:, j] - X[:, i])
function difference_cotangents(W, X, Y)
    X̄ = X .* sum(W; dims=2)' .- Y * W'
    Ȳ = Y .* sum(W; dims=1) .- X * W
    return X̄, Ȳ
end
