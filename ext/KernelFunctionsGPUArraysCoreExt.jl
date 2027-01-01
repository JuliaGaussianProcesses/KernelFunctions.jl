module KernelFunctionsGPUArraysCoreExt

# Distances.jl computes `pairwise` and `colwise` with loops over the elements of `Array`s.
# The methods in this extension express them as array operations that run on the GPU.
# The same applies to transforms whose generic methods allocate `Array`s.

using KernelFunctions:
    KernelFunctions, ARDTransform, ColVecs, RowVecs, Delta, DotProduct, Sinus
using KernelFunctions.Distances: Distances, Cityblock, Euclidean, SqEuclidean
using GPUArraysCore: AbstractGPUArray, AnyGPUMatrix, AnyGPUVector

const GPUColVecs = ColVecs{<:Real,<:AnyGPUMatrix}
const GPURowVecs = RowVecs{<:Real,<:AnyGPUMatrix}
const GPUReals = AnyGPUVector{<:Real}

# Metrics of the form `eval_end(d, sum(eval_op.(d, a, b)))` with `d(a, a) == 0`
const SumMetric = Union{Cityblock,Euclidean,SqEuclidean,Sinus}
const GPUMetric = Union{SumMetric,Delta,DotProduct}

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

# Distances between observations along the first dimension, broadcasted over the others
function evaluate_features(d::Union{Cityblock,Euclidean,SqEuclidean}, A, B)
    T = Distances.result_type(d, eltype(A), eltype(B))
    S = reduce_features(+, zero(T), (a, b) -> Distances.eval_op(d, a, b), A, B)
    return map(s -> Distances.eval_end(d, s), S)
end
function evaluate_features(d::Sinus, A, B)
    size(A, 1) == length(d.r) || throw(
        DimensionMismatch(
            "dimensionality of the inputs ($(size(A, 1))) is not equal to the number of " *
            "parameters ($(length(d.r)))",
        ),
    )
    T = Distances.result_type(d, eltype(A), eltype(B))
    r = copyto!(similar(A, eltype(d.r), length(d.r)), d.r)
    return reduce_features(+, zero(T), (a, b, p) -> abs2(sinpi(a - b) / p), A, B, r)
end
evaluate_features(::Delta, A, B) = reduce_features(&, true, ==, A, B)
function evaluate_features(d::DotProduct, A, B)
    T = Distances.result_type(d, eltype(A), eltype(B))
    return reduce_features(+, zero(T), *, A, B)
end

function pairwise_features(d::GPUMetric, X, Y)
    check_dims(X, Y)
    return evaluate_features(d, X, reshape(Y, size(Y, 1), 1, size(Y, 2)))
end
function pairwise_features(::DotProduct, X, Y)
    check_dims(X, Y)
    return X' * Y
end

function colwise_features(d::GPUMetric, X, Y)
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
        function KernelFunctions.pairwise(d::GPUMetric, x::$T, y::$T)
            return pairwise_features(d, features(x), features(y))
        end
        function KernelFunctions.pairwise(d::GPUMetric, x::$T)
            X = features(x)
            return pairwise_features(d, X, X)
        end
        function KernelFunctions.pairwise!(d::GPUMetric, out::AbstractMatrix, x::$T, y::$T)
            return copyto!(out, KernelFunctions.pairwise(d, x, y))
        end
        function KernelFunctions.pairwise!(d::GPUMetric, out::AbstractMatrix, x::$T)
            return copyto!(out, KernelFunctions.pairwise(d, x))
        end
        function KernelFunctions.colwise(d::GPUMetric, x::$T, y::$T)
            return colwise_features(d, features(x), features(y))
        end
        function KernelFunctions.colwise(d::GPUMetric, x::$T)
            X = features(x)
            return colwise_features(d, X, X)
        end
    end
end

# The generic methods multiply with a `Matrix` of `ones`
const GPUARDTransform = ARDTransform{<:AnyGPUVector{<:Real}}

KernelFunctions._map(t::GPUARDTransform, x::GPUColVecs) = ColVecs(t.v .* x.X)
KernelFunctions._map(t::GPUARDTransform, x::GPURowVecs) = RowVecs(x.X .* t.v')
function KernelFunctions._map(t::GPUARDTransform, x::GPUReals)
    length(t.v) == 1 || throw(
        DimensionMismatch("expected a single scale for real inputs, got $(length(t.v))")
    )
    return t.v .* x # `only(t.v)` would be scalar indexing
end

end # module
