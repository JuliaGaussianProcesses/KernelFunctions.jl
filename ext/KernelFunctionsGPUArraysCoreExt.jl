module KernelFunctionsGPUArraysCoreExt

# Distances.jl computes `pairwise` and `colwise` with loops over the elements of `Array`s.
# The methods in this extension express them as array operations that run on the GPU.

using KernelFunctions: KernelFunctions, ARDTransform, ColVecs, RowVecs, DotProduct, Sinus
using KernelFunctions.Distances:
    Distances,
    CorrDist,
    CosineDist,
    Euclidean,
    PreMetric,
    SemiMetric,
    SqEuclidean,
    UnionMetrics,
    UnionPreMetric,
    WeightedEuclidean,
    WeightedSqEuclidean
using KernelFunctions.LinearAlgebra: diagind
using GPUArraysCore: AbstractGPUArray, Adapt, AnyGPUMatrix, AnyGPUVector
using GPUArraysCore.Adapt: adapt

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

# Metrics that contain arrays have to be moved to the GPU. `to` is a type of array, e.g.
# `CuArray`, or describes how arguments of functions on the GPU are converted.
adapt_metric(to, d::PreMetric) = adapt(to, d)
adapt_metric(to, d::Sinus) = Sinus(adapt(to, d.r))
function adapt_metric(to, d::Distances.WeightedMinkowski)
    return Distances.WeightedMinkowski(adapt(to, d.weights), d.p)
end
for D in (
    :PeriodicEuclidean,
    :WeightedCityblock,
    :WeightedEuclidean,
    :WeightedHamming,
    :WeightedSqEuclidean,
)
    @eval adapt_metric(to, d::Distances.$D) =
        Distances.$D(adapt(to, Distances.parameters(d)))
end

array_type(X::AbstractGPUArray) = Base.typename(typeof(X)).wrapper

# Distance between a column of `X` and a column of `Y` as a function of their indices, which is
# called on the GPU. It corresponds to `Distances._evaluate`, which can't be compiled for the GPU
# because of its error messages.
struct EvaluateColumns{D<:UnionMetrics,TX,TY}
    metric::D
    X::TX
    Y::TY
end
function Adapt.adapt_structure(to, f::EvaluateColumns)
    return EvaluateColumns(adapt_metric(to, f.metric), adapt(to, f.X), adapt(to, f.Y))
end

@inline function (f::EvaluateColumns)(i, j)
    d = f.metric
    p = Distances.parameters(d)
    x = view(f.X, :, i)
    y = view(f.Y, :, j)
    @inbounds begin
        s = eval_start(d, x, y)
        for k in 1:size(f.X, 1)
            v = if p === nothing
                Distances.eval_op(d, x[k], y[k])
            else
                Distances.eval_op(d, x[k], y[k], p[k])
            end
            s = Distances.eval_reduce(d, s, v)
        end
    end
    return Distances.eval_end(d, s)
end

Base.@propagate_inbounds eval_start(d, x, y) = Distances.eval_start(d, x, y)
# `sum` is recursive, which is not supported by all GPUs
Base.@propagate_inbounds function eval_start(::Distances.RenyiDivergence, x, y)
    T = promote_type(eltype(x), eltype(y))
    sx = sy = zero(T)
    for k in 1:length(x)
        sx += x[k]
        sy += y[k]
    end
    return zero(T), zero(T), sx, sy
end

# Distances between the columns `i` of `X` and the columns `j` of `Y`
function evaluate_columns(d::UnionMetrics, X, Y, i, j)
    check_parameters(d, X)
    K = similar(
        X, Distances.result_type(d, X, Y), Broadcast.broadcast_shape(size(i), size(j))
    )
    K .= EvaluateColumns(adapt_metric(array_type(X), d), X, Y).(i, j)
    return K
end
function evaluate_columns(::CorrDist, X, Y, i, j)
    return evaluate_columns(CosineDist(), centralize(X), centralize(Y), i, j)
end
function evaluate_columns(d::PreMetric, X, Y, i, j)
    return throw(
        ArgumentError("the metric $(nameof(typeof(d))) is not supported on the GPU")
    )
end

function check_parameters(d, X)
    p = Distances.parameters(d)
    p === nothing ||
        size(X, 1) == length(p) ||
        throw(
            DimensionMismatch(
                "dimensionality of the inputs ($(size(X, 1))) is not equal to the number " *
                "of parameters of the metric ($(length(p)))",
            ),
        )
    return nothing
end

centralize(X) = X .- sum(X; dims=1) ./ size(X, 1)

function colwise_features(d::PreMetric, X, Y)
    check_dims(X, Y)
    size(X, 2) == size(Y, 2) || throw(
        DimensionMismatch(
            "length of x ($(size(X, 2))) is not equal to that of y ($(size(Y, 2)))"
        ),
    )
    return evaluate_columns(d, X, Y, axes(X, 2), axes(Y, 2))
end

function pairwise_features(d::PreMetric, X, Y)
    check_dims(X, Y)
    return pairwise_columns(d, X, Y)
end
function pairwise_features(d::PreMetric, X)
    K = pairwise_columns(d, X, X)
    if d isa SemiMetric # could be affected by rounding errors
        view(K, diagind(K)) .= zero(eltype(K))
    end
    return K
end

pairwise_columns(d::PreMetric, X, Y) = evaluate_columns(d, X, Y, axes(X, 2), axes(Y, 2)')
pairwise_columns(::DotProduct, X, Y) = X' * Y

# As in Distances.jl, matrix multiplication is used if possible: it is much faster for a large
# number of features.
const GPUMatrix{T} = AbstractGPUArray{T,2}

function pairwise_columns(
    d::Union{Euclidean,SqEuclidean}, X::GPUMatrix{T}, Y::GPUMatrix{T}
) where {T<:AbstractFloat}
    X2 = sum(abs2, X; dims=1)
    Y2 = X === Y ? X2 : sum(abs2, Y; dims=1)
    if d.thresh > 0
        return EvaluateSqDistances(d, X, Y).(X' * Y, X2', Y2, axes(X, 2), axes(Y, 2)')
    end
    return sq_distance.(Ref(d), X' * Y, X2', Y2)
end

@inline function sq_distance(d, xy, x2, y2)
    return Distances.eval_end(d, max(x2 + y2 - 2 * xy, zero(xy)))
end

# Recalculate distances that are likely to be inaccurate, see `SqEuclidean`
struct EvaluateSqDistances{D,TX,TY}
    metric::D
    X::TX
    Y::TY
end
function Adapt.adapt_structure(to, f::EvaluateSqDistances)
    return EvaluateSqDistances(f.metric, adapt(to, f.X), adapt(to, f.Y))
end
@inline function (f::EvaluateSqDistances)(xy, x2, y2, i, j)
    v = max(x2 + y2 - 2 * xy, zero(xy))
    if v < f.metric.thresh * (x2 + y2)
        v = zero(v)
        @inbounds for k in 1:size(f.X, 1)
            v += abs2(f.X[k, i] - f.Y[k, j])
        end
    end
    return Distances.eval_end(f.metric, v)
end

function pairwise_columns(
    d::Union{WeightedEuclidean,WeightedSqEuclidean}, X::GPUMatrix{T}, Y::GPUMatrix{T}
) where {T<:AbstractFloat}
    check_parameters(d, X)
    w = adapt(array_type(X), d.weights)
    wY = w .* Y
    X2 = sum(w .* abs2.(X); dims=1)
    Y2 = X === Y ? X2 : sum(wY .* Y; dims=1)
    f = d isa WeightedEuclidean ? Euclidean() : SqEuclidean()
    return sq_distance.(Ref(f), X' * wY, X2', Y2)
end

function pairwise_columns(
    ::CosineDist, X::GPUMatrix{T}, Y::GPUMatrix{T}
) where {T<:AbstractFloat}
    nX = sqrt.(sum(abs2, X; dims=1))
    nY = X === Y ? nX : sqrt.(sum(abs2, Y; dims=1))
    return max.(1 .- (X' * Y) ./ (nX' .* nY), zero(T))
end

function pairwise_columns(::CorrDist, X, Y)
    Xc = centralize(X)
    return pairwise_columns(CosineDist(), Xc, X === Y ? Xc : centralize(Y))
end

for T in (:GPUColVecs, :GPURowVecs, :GPUReals)
    @eval begin
        function KernelFunctions.pairwise(d::PreMetric, x::$T, y::$T)
            return pairwise_features(d, features(x), features(y))
        end
        function KernelFunctions.pairwise(d::PreMetric, x::$T)
            return pairwise_features(d, features(x))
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
