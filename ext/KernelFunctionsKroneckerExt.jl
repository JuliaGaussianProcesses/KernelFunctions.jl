module KernelFunctionsKroneckerExt

using KernelFunctions:
    KernelFunctions,
    Kernel,
    MOKernel,
    IndependentMOKernel,
    IntrinsicCoregionMOKernel,
    IsotopicMOInputsUnion,
    MOInputIsotopicByFeatures,
    MOInputIsotopicByOutputs,
    kernelmatrix,
    _mo_output_covariance
using Kronecker: Kronecker

# Since Kronecker does not implement `TensorCore.:⊗` but instead exports its own function
# `Kronecker.:⊗`, only the module is imported and Kronecker.:⊗ and Kronecker.kronecker are
# called explicitly.

@doc raw"""
    kernelkronmat(κ::Kernel, X::AbstractVector{<:Real}, dims::Int) -> KroneckerPower

Return a `KroneckerPower` matrix on the `D`-dimensional input grid constructed by ``\otimes_{i=1}^D X``,
where `D` is given by `dims`.

!!! warning

    Requires `Kronecker.jl` and for `iskroncompatible(κ)` to return `true`.
"""
function KernelFunctions.kernelkronmat(κ::Kernel, X::AbstractVector{<:Real}, dims::Int)
    KernelFunctions.checkkroncompatible(κ)
    K = kernelmatrix(κ, X)
    return Kronecker.kronecker(K, dims)
end

@doc raw"""

    kernelkronmat(κ::Kernel, X::AbstractVector{<:AbstractVector}) -> KroneckerProduct

Returns a `KroneckerProduct` matrix on the grid built with the collection of vectors ``\{X_i\}_{i=1}^D``: ``\otimes_{i=1}^D X_i``.

!!! warning

    Requires `Kronecker.jl` and for `iskroncompatible(κ)` to return `true`.
"""
function KernelFunctions.kernelkronmat(κ::Kernel, X::AbstractVector{<:AbstractVector})
    KernelFunctions.checkkroncompatible(κ)
    Ks = kernelmatrix.(κ, X)
    return reduce(Kronecker.:⊗, Ks)
end

function _kernelmatrix_kroneckerjl_helper(
    ::Type{<:MOInputIsotopicByFeatures}, Kfeatures, Koutputs
)
    return Kronecker.kronecker(Kfeatures, Koutputs)
end

function _kernelmatrix_kroneckerjl_helper(
    ::Type{<:MOInputIsotopicByOutputs}, Kfeatures, Koutputs
)
    return Kronecker.kronecker(Koutputs, Kfeatures)
end

"""
    kernelmatrix(
        ::Type{<:Kronecker.KroneckerProduct},
        k::Union{IndependentMOKernel,IntrinsicCoregionMOKernel},
        x::MOI,
        y::MOI,
    ) where {MOI<:IsotopicMOInputsUnion}

Compute the [`kernelmatrix`](@ref) for the multi-output kernel `k` with inputs `x` and `y`
as a lazy Kronecker product.

If `y` is omitted, the kernel matrix of `x` with itself is computed. The returned kernel
matrix can be inverted or decomposed efficiently.

!!! note
    You have to load [Kronecker.jl](https://github.com/MichielStock/Kronecker.jl) to use this method.

# Examples

Pass the type `Kronecker.KroneckerProduct` as the first argument:

```jldoctest
julia> using Kronecker: Kronecker

julia> k = IndependentMOKernel(SqExponentialKernel());

julia> x = KernelFunctions.MOInputIsotopicByOutputs([0.0, 1.0, 2.0], 2);

julia> K = kernelmatrix(Kronecker.KroneckerProduct, k, x);

julia> K isa Kronecker.KroneckerProduct
true

julia> size(K)
(6, 6)
```
"""
function KernelFunctions.kernelmatrix(
    ::Type{T}, k::Union{IndependentMOKernel,IntrinsicCoregionMOKernel}, x::MOI, y::MOI
)::T where {T<:Kronecker.KroneckerProduct,MOI<:IsotopicMOInputsUnion}
    x.out_dim == y.out_dim ||
        throw(DimensionMismatch("`x` and `y` must have the same `out_dim`"))
    Kfeatures = kernelmatrix(k.kernel, x.x, y.x)
    Koutputs = _mo_output_covariance(k, x.out_dim)
    return _kernelmatrix_kroneckerjl_helper(MOI, Kfeatures, Koutputs)
end

function KernelFunctions.kernelmatrix(
    ::Type{T}, k::Union{IndependentMOKernel,IntrinsicCoregionMOKernel}, x::MOI
)::T where {T<:Kronecker.KroneckerProduct,MOI<:IsotopicMOInputsUnion}
    Kfeatures = kernelmatrix(k.kernel, x.x)
    Koutputs = _mo_output_covariance(k, x.out_dim)
    return _kernelmatrix_kroneckerjl_helper(MOI, Kfeatures, Koutputs)
end

function KernelFunctions.kernelmatrix(
    ::Type{<:Kronecker.KroneckerProduct}, k::Kernel, x::AbstractVector, y::AbstractVector=x
)
    return throw(
        ArgumentError(
            "computation of the kernel matrix as a lazy Kronecker product is not " *
            "supported for the given kernel and inputs",
        ),
    )
end

# Deprecations
function KernelFunctions.kronecker_kernelmatrix(
    k::MOKernel, x::IsotopicMOInputsUnion, y::IsotopicMOInputsUnion
)
    Base.depwarn(
        "`kronecker_kernelmatrix(k, x, y)` is deprecated, use " *
        "`kernelmatrix(Kronecker.KroneckerProduct, k, x, y)` instead.",
        :kronecker_kernelmatrix,
    )
    return kernelmatrix(Kronecker.KroneckerProduct, k, x, y)
end

function KernelFunctions.kronecker_kernelmatrix(k::MOKernel, x::IsotopicMOInputsUnion)
    Base.depwarn(
        "`kronecker_kernelmatrix(k, x)` is deprecated, use " *
        "`kernelmatrix(Kronecker.KroneckerProduct, k, x)` instead.",
        :kronecker_kernelmatrix,
    )
    return kernelmatrix(Kronecker.KroneckerProduct, k, x)
end

end
