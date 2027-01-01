module KernelFunctionsChainRulesCoreExt

using ChainRulesCore:
    ChainRulesCore,
    AbstractThunk,
    AbstractZero,
    NoTangent,
    ProjectTo,
    Tangent,
    ZeroTangent,
    @non_differentiable,
    @thunk,
    unthunk
using Distances: Distances, Euclidean, SqEuclidean
using IrrationalConstants: twoπ
using KernelFunctions: KernelFunctions, Delta, DotProduct, Sinus, ColVecs, RowVecs
using LinearAlgebra: dot

@non_differentiable KernelFunctions._is_possemidef(::Any)

## Forward Rules

# Note that this is type piracy as the derivative should be NaN for x == y.
function ChainRulesCore.frule(
    (_, Δx, Δy)::Tuple{<:Any,<:Any,<:Any},
    d::Euclidean,
    x::AbstractVector,
    y::AbstractVector,
)
    Δ = x - y
    D = sqrt(sum(abs2, Δ))
    if !iszero(D)
        Δ ./= D
    end
    return D, dot(Δ, Δx) - dot(Δ, Δy)
end

## Reverse Rules Delta

function ChainRulesCore.rrule(dist::Delta, x::AbstractVector, y::AbstractVector)
    d = dist(x, y)
    function evaluate_pullback(::Any)
        return NoTangent(), ZeroTangent(), ZeroTangent()
    end
    return d, evaluate_pullback
end

function ChainRulesCore.rrule(
    ::typeof(Distances.pairwise), d::Delta, X::AbstractMatrix, Y::AbstractMatrix; dims=2
)
    P = Distances.pairwise(d, X, Y; dims=dims)
    function pairwise_pullback(::Any)
        return NoTangent(), NoTangent(), ZeroTangent(), ZeroTangent()
    end
    return P, pairwise_pullback
end

function ChainRulesCore.rrule(
    ::typeof(Distances.pairwise), d::Delta, X::AbstractMatrix; dims=2
)
    P = Distances.pairwise(d, X; dims=dims)
    function pairwise_pullback(::Any)
        return NoTangent(), NoTangent(), ZeroTangent()
    end
    return P, pairwise_pullback
end

function ChainRulesCore.rrule(
    ::typeof(Distances.colwise), d::Delta, X::AbstractMatrix, Y::AbstractMatrix
)
    C = Distances.colwise(d, X, Y)
    function colwise_pullback(::Any)
        return NoTangent(), NoTangent(), ZeroTangent(), ZeroTangent()
    end
    return C, colwise_pullback
end

## Reverse Rules DotProduct

function ChainRulesCore.rrule(dist::DotProduct, x::AbstractVector, y::AbstractVector)
    d = dist(x, y)
    function evaluate_pullback(Δ::Any)
        return NoTangent(), Δ .* y, Δ .* x
    end
    return d, evaluate_pullback
end

function ChainRulesCore.rrule(
    ::typeof(Distances.pairwise),
    d::DotProduct,
    X::AbstractMatrix,
    Y::AbstractMatrix;
    dims=2,
)
    P = Distances.pairwise(d, X, Y; dims=dims)
    function pairwise_pullback_cols(Δ::Any)
        if dims == 1
            return NoTangent(), NoTangent(), Δ * Y, Δ' * X
        else
            return NoTangent(), NoTangent(), Y * Δ', X * Δ
        end
    end
    return P, pairwise_pullback_cols
end

function ChainRulesCore.rrule(
    ::typeof(Distances.pairwise), d::DotProduct, X::AbstractMatrix; dims=2
)
    P = Distances.pairwise(d, X; dims=dims)
    function pairwise_pullback_cols(Δ::Any)
        if dims == 1
            return NoTangent(), NoTangent(), 2 * Δ * X
        else
            return NoTangent(), NoTangent(), 2 * X * Δ
        end
    end
    return P, pairwise_pullback_cols
end

function ChainRulesCore.rrule(
    ::typeof(Distances.colwise), d::DotProduct, X::AbstractMatrix, Y::AbstractMatrix
)
    C = Distances.colwise(d, X, Y)
    function colwise_pullback(Δ::Any)
        return NoTangent(), NoTangent(), Δ' .* Y, Δ' .* X
    end
    return C, colwise_pullback
end

## Reverse Rules Sinus

function ChainRulesCore.rrule(s::Sinus, x::AbstractVector, y::AbstractVector)
    d = x - y
    abs2_sind_r = (sinpi.(d) ./ s.r) .^ 2
    val = sum(abs2_sind_r)
    gradx = π .* sinpi.(2 .* d) ./ s.r .^ 2
    function evaluate_pullback(Δ::Any)
        r̄ = -2Δ .* abs2_sind_r ./ s.r
        s̄ = Tangent{typeof(s)}(; r=r̄)
        return s̄, Δ * gradx, -Δ * gradx
    end
    return val, evaluate_pullback
end

function ChainRulesCore.rrule(
    ::typeof(Distances.pairwise), d::Sinus, x::AbstractMatrix; dims=2
)
    project_x = ProjectTo(x)
    function pairwise_pullback(z̄)
        Δ = unthunk(z̄)
        n = size(x, dims)
        x̄ = collect(zero(x))
        r̄ = zero(d.r)
        if dims == 1
            for j in 1:n, i in 1:n
                xi = view(x, i, :)
                xj = view(x, j, :)
                ds = π .* Δ[i, j] .* sinpi.(2 .* (xi .- xj)) ./ d.r .^ 2
                r̄ .-= 2 .* Δ[i, j] .* sinpi.(xi .- xj) .^ 2 ./ d.r .^ 3
                x̄[i, :] += ds
                x̄[j, :] -= ds
            end
        elseif dims == 2
            for j in 1:n, i in 1:n
                xi = view(x, :, i)
                xj = view(x, :, j)
                ds = twoπ .* Δ[i, j] .* sinpi.(xi .- xj) .* cospi.(xi .- xj) ./ d.r .^ 2
                r̄ .-= 2 .* Δ[i, j] .* sinpi.(xi .- xj) .^ 2 ./ d.r .^ 3
                x̄[:, i] .+= ds
                x̄[:, j] .-= ds
            end
        end
        d̄ = Tangent{typeof(d)}(; r=r̄)
        return NoTangent(), d̄, @thunk(project_x(x̄))
    end
    return Distances.pairwise(d, x; dims), pairwise_pullback
end

function ChainRulesCore.rrule(
    ::typeof(Distances.pairwise), d::Sinus, x::AbstractMatrix, y::AbstractMatrix; dims=2
)
    project_x = ProjectTo(x)
    project_y = ProjectTo(y)
    function pairwise_pullback(z̄)
        Δ = unthunk(z̄)
        n = size(x, dims)
        m = size(y, dims)
        x̄ = collect(zero(x))
        ȳ = collect(zero(y))
        r̄ = zero(d.r)
        if dims == 1
            for j in 1:m, i in 1:n
                xi = view(x, i, :)
                yj = view(y, j, :)
                ds = π .* Δ[i, j] .* sinpi.(2 .* (xi .- yj)) ./ d.r .^ 2
                r̄ .-= 2 .* Δ[i, j] .* sinpi.(xi .- yj) .^ 2 ./ d.r .^ 3
                x̄[i, :] .+= ds
                ȳ[j, :] .-= ds
            end
        elseif dims == 2
            for j in 1:m, i in 1:n
                xi = view(x, :, i)
                yj = view(y, :, j)
                ds = π .* Δ[i, j] .* sinpi.(2 .* (xi .- yj)) ./ d.r .^ 2
                r̄ .-= 2 .* Δ[i, j] .* sinpi.(xi .- yj) .^ 2 ./ d.r .^ 3
                x̄[:, i] .+= ds
                ȳ[:, j] .-= ds
            end
        end
        d̄ = Tangent{typeof(d)}(; r=r̄)
        return NoTangent(), d̄, @thunk(project_x(x̄)), @thunk(project_y(ȳ))
    end
    return Distances.pairwise(d, x, y; dims), pairwise_pullback
end

function ChainRulesCore.rrule(
    ::typeof(Distances.colwise), d::Sinus, x::AbstractMatrix, y::AbstractMatrix
)
    project_x = ProjectTo(x)
    project_y = ProjectTo(y)
    function colwise_pullback(z̄)
        Δ = unthunk(z̄)
        n = size(x, 2)
        x̄ = collect(zero(x))
        ȳ = collect(zero(y))
        r̄ = zero(d.r)
        for i in 1:n
            xi = view(x, :, i)
            yi = view(y, :, i)
            ds = π .* Δ[i] .* sinpi.(2 .* (xi .- yi)) ./ d.r .^ 2
            r̄ .-= 2 .* Δ[i] .* sinpi.(xi .- yi) .^ 2 ./ d.r .^ 3
            x̄[:, i] .+= ds
            ȳ[:, i] .-= ds
        end
        d̄ = Tangent{typeof(d)}(; r=r̄)
        return NoTangent(), d̄, @thunk(project_x(x̄)), @thunk(project_y(ȳ))
    end
    return Distances.colwise(d, x, y), colwise_pullback
end

## Reverse Rules for matrix wrappers

# Methods that act on the individual vectors of a collection, such as the generic
# `kernelmatrix`, yield a vector of cotangents of these vectors instead of a `Tangent`.
function _collect_cotangents(X::AbstractMatrix, Δ::AbstractVector; dims)
    X̄ = collect(float(zero(X)))
    for (x̄, δ) in zip(eachslice(X̄; dims), Δ)
        δ isa AbstractZero || (x̄ .+= unthunk(δ))
    end
    return ProjectTo(X)(X̄)
end

function ChainRulesCore.rrule(::Type{<:ColVecs}, X::AbstractMatrix)
    ColVecs_pullback(Δ::Tangent) = (NoTangent(), Δ.X)
    ColVecs_pullback(Δ::AbstractVector) = (NoTangent(), _collect_cotangents(X, Δ; dims=2))
    ColVecs_pullback(Δ::AbstractThunk) = ColVecs_pullback(unthunk(Δ))
    ColVecs_pullback(Δ::AbstractZero) = (NoTangent(), Δ)
    return ColVecs(X), ColVecs_pullback
end

function ChainRulesCore.rrule(::Type{<:RowVecs}, X::AbstractMatrix)
    RowVecs_pullback(Δ::Tangent) = (NoTangent(), Δ.X)
    RowVecs_pullback(Δ::AbstractVector) = (NoTangent(), _collect_cotangents(X, Δ; dims=1))
    RowVecs_pullback(Δ::AbstractThunk) = RowVecs_pullback(unthunk(Δ))
    RowVecs_pullback(Δ::AbstractZero) = (NoTangent(), Δ)
    return RowVecs(X), RowVecs_pullback
end

end
