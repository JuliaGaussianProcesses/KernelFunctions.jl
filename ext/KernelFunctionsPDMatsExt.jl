module KernelFunctionsPDMatsExt

using KernelFunctions: KernelFunctions, Kernel, kernelmatrix, defaultobs
using LinearAlgebra: I, isposdef
using PDMats: PDMat

"""
    kernelmatrix(::Type{<:PDMat}, k::Kernel, x::AbstractVector)

Compute the positive-definite [`kernelmatrix`](@ref) as a `PDMat` matrix with the Cholesky
decomposition precomputed.

The algorithm adds a diagonal "nugget" term to the kernel matrix which is increased until
positive definiteness is achieved. The algorithm gives up with an error if the nugget
becomes larger than 1% of the largest value in the kernel matrix.

!!! note
    You have to load [PDMats.jl](https://github.com/JuliaStats/PDMats.jl) to use this method.

# Examples

Pass the type `PDMat` as the first argument:

```jldoctest
julia> using PDMats

julia> K = kernelmatrix(PDMat, SqExponentialKernel(), [0.0, 1.0, 2.0]);

julia> K isa PDMat
true
```

Inputs stored in a matrix are supported as well:

```jldoctest
julia> using PDMats

julia> X = [0.0 1.0 2.0; 0.0 1.0 0.0];

julia> K = kernelmatrix(PDMat, SqExponentialKernel(), X; obsdim=2);

julia> size(K)
(3, 3)
```
"""
function KernelFunctions.kernelmatrix(
    ::Type{T}, κ::Kernel, x::AbstractVector
) where {T<:PDMat}
    K = kernelmatrix(κ, x)
    threshold = maximum(K) / 100
    α = eps(eltype(K))
    while !isposdef(K + α * I) && α < threshold
        α *= 2
    end
    if α >= threshold
        error(
            "Adding noise on the diagonal was not sufficient to build a positive-definite" *
            " matrix:\n\t- Check that your kernel parameters are not extreme\n\t- Check" *
            " that your data is sufficiently sparse\n\t- Maybe use a different kernel",
        )
    end
    return convert(T, PDMat(K + α * I))
end

function KernelFunctions.kernelmatrix(
    ::Type{<:PDMat}, ::Kernel, ::AbstractVector, ::AbstractVector
)
    return throw(
        ArgumentError(
            "a kernel matrix of type `PDMat` can only be computed for a single collection " *
            "of inputs",
        ),
    )
end

# Deprecations
function KernelFunctions.kernelpdmat(κ::Kernel, x::AbstractVector)
    Base.depwarn(
        "`kernelpdmat(k, x)` is deprecated, use `kernelmatrix(PDMat, k, x)` instead.",
        :kernelpdmat,
    )
    return kernelmatrix(PDMat, κ, x)
end

function KernelFunctions.kernelpdmat(
    κ::Kernel, X::AbstractMatrix; obsdim::Union{Int,Nothing}=defaultobs
)
    Base.depwarn(
        "`kernelpdmat(k, X; obsdim)` is deprecated, use " *
        "`kernelmatrix(PDMat, k, X; obsdim)` instead.",
        :kernelpdmat,
    )
    return kernelmatrix(PDMat, κ, X; obsdim=obsdim)
end

end
