module KernelFunctionsGPUArraysCoreExt

# Distances.jl computes `pairwise` and `colwise` with loops over the elements of `Array`s.
# The methods in this extension express them as array operations that run on the GPU.

using KernelFunctions:
    KernelFunctions,
    ARDTransform,
    ColVecs,
    RowVecs,
    DotProduct,
    Sinus,
    PairwiseStyle,
    ReductionStyle,
    metric_style
using KernelFunctions.Distances: Distances, PreMetric, UnionPreMetric
using GPUArraysCore: AbstractGPUArray, AnyGPUMatrix, AnyGPUVector

const GPUColVecs = ColVecs{<:Real,<:AnyGPUMatrix}
const GPURowVecs = RowVecs{<:Real,<:AnyGPUMatrix}
const GPUReals = AnyGPUVector{<:Real}

# Dense matrix on the GPU in which every column is an observation
features(x::GPUColVecs) = dense(x.X)
features(x::GPURowVecs) = permutedims(x.X)
features(x::GPUReals) = reshape(dense(x), 1, :)

dense(X::AbstractGPUArray) = X
dense(X::AbstractArray) = identity.(X) # wrappers such as views and adjoints

function check_dims(X, Y)
    size(X, 1) == size(Y, 1) || throw(
        DimensionMismatch(
            "dimensionality of x ($(size(X, 1))) is not equal to that of y ($(size(Y, 1)))",
        ),
    )
    return nothing
end

# Reduce over the first dimension without materializing the broadcasted array
function reduce_features(op, init, f, args...)
    bc = Broadcast.instantiate(Broadcast.broadcasted(f, args...))
    return dropdims(reduce(op, bc; dims=1, init); dims=1)
end

neutral_element(::typeof(+), ::Type{T}) where {T} = zero(T)
neutral_element(::typeof(&), ::Type{Bool}) = true

# Distances between observations along the first dimension, broadcasted over the others
evaluate_features(d::PreMetric, A, B) = evaluate_features(metric_style(d), d, A, B)
function evaluate_features(style::ReductionStyle, d::PreMetric, A, B)
    init = neutral_element(style.op, Distances.result_type(d, eltype(A), eltype(B)))
    S = reduce_features(style.op, init, (a, b) -> Distances.eval_op(d, a, b), A, B)
    return map(s -> Distances.eval_end(d, s), S)
end
function evaluate_features(style::ReductionStyle, d::Sinus, A, B)
    size(A, 1) == length(d.r) || throw(
        DimensionMismatch(
            "dimensionality of the inputs ($(size(A, 1))) is not equal to the number of " *
            "parameters ($(length(d.r)))",
        ),
    )
    init = neutral_element(style.op, Distances.result_type(d, eltype(A), eltype(B)))
    # `d` can't be captured by functions that run on the GPU since `d.r` is a `Vector`
    r = copyto!(similar(A, eltype(d.r), length(d.r)), d.r)
    return reduce_features(style.op, init, (a, b, p) -> abs2(sinpi(a - b) / p), A, B, r)
end
function evaluate_features(::PairwiseStyle, d::PreMetric, A, B)
    msg = "the metric $(nameof(typeof(d))) is not supported on the GPU, see `KernelFunctions.metric_style`"
    throw(ArgumentError(msg))
end

function pairwise_features(d::PreMetric, X, Y)
    check_dims(X, Y)
    return evaluate_features(d, X, reshape(Y, size(Y, 1), 1, size(Y, 2)))
end
function pairwise_features(::DotProduct, X, Y)
    check_dims(X, Y)
    return X' * Y
end

function colwise_features(d::PreMetric, X, Y)
    check_dims(X, Y)
    size(X, 2) == size(Y, 2) || throw(
        DimensionMismatch(
            "length of x ($(size(X, 2))) is not equal to that of y ($(size(Y, 2)))"
        ),
    )
    return evaluate_features(d, X, Y)
end

for T in (:GPUColVecs, :GPURowVecs, :GPUReals)
    @eval begin
        function KernelFunctions.pairwise(d::PreMetric, x::$T, y::$T)
            return pairwise_features(d, features(x), features(y))
        end
        function KernelFunctions.pairwise(d::PreMetric, x::$T)
            X = features(x)
            return pairwise_features(d, X, X)
        end
        function KernelFunctions.pairwise!(d::PreMetric, out::AbstractMatrix, x::$T, y::$T)
            return copyto!(out, KernelFunctions.pairwise(d, x, y))
        end
        function KernelFunctions.pairwise!(d::PreMetric, out::AbstractMatrix, x::$T)
            return copyto!(out, KernelFunctions.pairwise(d, x))
        end
        function KernelFunctions.colwise(d::PreMetric, x::$T, y::$T)
            return colwise_features(d, features(x), features(y))
        end
    end
    # KernelFunctions has separate methods for `UnionPreMetric`s
    for M in (:PreMetric, :UnionPreMetric)
        @eval function KernelFunctions.colwise(d::$M, x::$T)
            X = features(x)
            return colwise_features(d, X, X)
        end
    end
end

function KernelFunctions._map(t::ARDTransform{<:GPUReals}, x::GPUReals)
    length(t.v) == 1 || throw(
        DimensionMismatch("expected a single scale for real inputs, got $(length(t.v))")
    )
    return t.v .* x # `only(t.v)` would be scalar indexing
end

end # module
