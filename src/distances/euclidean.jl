# Distances between coinciding inputs
#
# `sqrt(d)` and, for `p < 1`, `d^p` have an infinite derivative at `d == 0`. Multiplied with
# zero perturbations it turns into `NaN`, e.g. for two coinciding inputs or for the constant
# diagonal that `pairwise` fills in. The functions below have a zero derivative there
# instead, which is a valid subgradient and consistent with the rules in ChainRules.

# Whether `d` is zero, ignoring first derivatives. The ForwardDiff extension adds a method for
# dual numbers, since `iszero` takes their partials into account.
_is_primal_zero(d::Real) = iszero(d)

# Value of a number without any derivatives. Also extended for ForwardDiff.
_primal(x::Real) = x

# Square root of a squared distance or norm
_sqrt_sqdist(d²::Real) = _is_primal_zero(d²) ? float(zero(d²)) : sqrt(d²)

# Power `d^p` of a (squared) distance
function _pow_dist(d::Real, p::Real)
    _is_primal_zero(d) || return d^p
    # The value of `0^p`. `^` is avoided since `0^p` is `NaN`-prone for dual numbers, too. `z`
    # depends on `d` such that its derivative in Zygote is zero instead of `nothing`, which is
    # not supported by the pullbacks of the distances.
    z = d * zero(p)
    return _is_primal_zero(p) ? one(z) : z
end

_norm(x) = _sqrt_sqdist(sum(abs2, x))

_evaluate(d, x, y) = d(x, y)
function _evaluate(d::Euclidean, x::AbstractVector{<:Real}, y::AbstractVector{<:Real})
    return _sqrt_sqdist(SqEuclidean(d.thresh)(x, y))
end

# `sqrt(abs2(x - y))` in Distances has no second derivative at `x == y`, but `abs(x - y)` has
function _evaluate(::Euclidean, x::Real, y::Real)
    d = float(x - y)
    return _is_primal_zero(d) ? zero(d) : abs(d)
end

_euclidean(x, y) = _evaluate(Euclidean(), x, y)

_distances_pairwise(d::PreMetric, X...; dims) = Distances.pairwise(d, X...; dims)
function _distances_pairwise(d::Euclidean, X...; dims)
    return _sqrt_sqdist.(Distances.pairwise(SqEuclidean(d.thresh), X...; dims))
end

_distances_colwise(d::PreMetric, X, Y) = Distances.colwise(d, X, Y)
function _distances_colwise(d::Euclidean, X, Y)
    return _sqrt_sqdist.(Distances.colwise(SqEuclidean(d.thresh), X, Y))
end
