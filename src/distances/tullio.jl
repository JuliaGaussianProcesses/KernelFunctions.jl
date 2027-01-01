# Evaluation of metrics for all pairs of columns (or rows) of matrices.
#
# Distances.jl is used by default. The metrics of most kernels are evaluated with Tullio.jl
# instead, which is multi-threaded for large inputs and does not suffer from the
# cancellation errors of the `gemm`-based algorithm in Distances.jl.
#
# This is restricted to matrices of `Float32` and `Float64`. In particular, arrays of dual
# or tracked numbers are handled by Distances.jl: the tape of ReverseDiff is not thread-safe.

const TullioMetric = Union{Euclidean,SqEuclidean,DotProduct}
const TullioMatrix = StridedMatrix{<:Union{Float32,Float64}}

pairwise_cols(d::PreMetric, X::AbstractMatrix) = Distances_pairwise(d, X; dims=2)
function pairwise_cols(d::PreMetric, X::AbstractMatrix, Y::AbstractMatrix)
    return Distances_pairwise(d, X, Y; dims=2)
end
function pairwise_cols!(d::PreMetric, out::AbstractMatrix, X::AbstractMatrix)
    return Distances.pairwise!(d, out, X; dims=2)
end
function pairwise_cols!(
    d::PreMetric, out::AbstractMatrix, X::AbstractMatrix, Y::AbstractMatrix
)
    return Distances.pairwise!(d, out, X, Y; dims=2)
end

pairwise_rows(d::PreMetric, X::AbstractMatrix) = Distances_pairwise(d, X; dims=1)
function pairwise_rows(d::PreMetric, X::AbstractMatrix, Y::AbstractMatrix)
    return Distances_pairwise(d, X, Y; dims=1)
end
function pairwise_rows!(d::PreMetric, out::AbstractMatrix, X::AbstractMatrix)
    return Distances.pairwise!(d, out, X; dims=1)
end
function pairwise_rows!(
    d::PreMetric, out::AbstractMatrix, X::AbstractMatrix, Y::AbstractMatrix
)
    return Distances.pairwise!(d, out, X, Y; dims=1)
end

# `false` while differentiating with Mooncake, see KernelFunctionsMooncakeExt
tullio_enabled() = true

function pairwise_cols(d::TullioMetric, X::TullioMatrix)
    tullio_enabled() || return Distances_pairwise(d, X; dims=2)
    return pairwise_cols(d, X, X)
end
function pairwise_cols(d::TullioMetric, X::TullioMatrix, Y::TullioMatrix)
    tullio_enabled() || return Distances_pairwise(d, X, Y; dims=2)
    T = Distances.result_type(d, eltype(X), eltype(Y))
    return pairwise_cols!(d, Matrix{T}(undef, size(X, 2), size(Y, 2)), X, Y)
end
function pairwise_cols!(d::TullioMetric, out::StridedMatrix, X::TullioMatrix)
    tullio_enabled() || return Distances.pairwise!(d, out, X; dims=2)
    return pairwise_cols!(d, out, X, X)
end
function pairwise_cols!(
    d::TullioMetric, out::StridedMatrix, X::TullioMatrix, Y::TullioMatrix
)
    tullio_enabled() || return Distances.pairwise!(d, out, X, Y; dims=2)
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
pairwise_rows(d::TullioMetric, X::TullioMatrix) = pairwise_cols(d, permutedims(X))
function pairwise_rows(d::TullioMetric, X::TullioMatrix, Y::TullioMatrix)
    return pairwise_cols(d, permutedims(X), permutedims(Y))
end
function pairwise_rows!(d::TullioMetric, out::StridedMatrix, X::TullioMatrix)
    return pairwise_cols!(d, out, permutedims(X))
end
function pairwise_rows!(
    d::TullioMetric, out::StridedMatrix, X::TullioMatrix, Y::TullioMatrix
)
    return pairwise_cols!(d, out, permutedims(X), permutedims(Y))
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
