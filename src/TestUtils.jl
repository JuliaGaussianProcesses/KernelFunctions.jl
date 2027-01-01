module TestUtils

using KernelFunctions
using Random

# The methods of `test_interface`, `test_type_stability`, and `test_with_type` are defined in
# the extension KernelFunctionsTestExt, which is loaded together with Test.

"""
    test_interface(
        k::Kernel,
        x0::AbstractVector,
        x1::AbstractVector,
        x2::AbstractVector;
        rtol=1e-6,
        atol=rtol,
    )

Run various consistency checks on `k` at the inputs `x0`, `x1`, and `x2`.
`x0` and `x1` should be of the same length with different values, while `x0` and `x2` should
be of different lengths.

These tests are intended to pick up on really substantial issues with a kernel implementation
(e.g. substantial asymmetry in the kernel matrix, large negative eigenvalues), rather than to
test the numerics in detail, which can be kernel-specific.
"""
function test_interface end

"""
    test_interface([rng::AbstractRNG], k::Kernel, ::Type{T}=Float64; kwargs...) where {T}

Run the [`test_interface`](@ref) tests for randomly generated inputs of types `Vector{T}`,
`Vector{Vector{T}}`, `ColVecs{T}`, and `RowVecs{T}`.

For other input types, please provide the data manually.

The keyword arguments are forwarded to the invocations of [`test_interface`](@ref) with the
randomly generated inputs.
"""
test_interface(::Kernel, ::Type)

"""
    test_type_stability(
        k::Kernel,
        x0::AbstractVector,
        x1::AbstractVector,
        x2::AbstractVector,
    )

Run type stability checks over `k(x,y)` and the different functions of the API 
(`kernelmatrix`, `kernelmatrix_diag`). `x0` and `x1` should be of the same 
length with different values, while `x0` and `x2` should be of different lengths.
"""
function test_type_stability end

"""
    test_with_type(f, rng::AbstractRNG, k::Kernel, ::Type{T}; kwargs...) where {T}

Run the functions `f`, (for example [`test_interface`](@ref) or
[`test_type_stability`](@ref)) for randomly generated inputs of types `Vector{T}`,
`Vector{Vector{T}}`, `ColVecs{T}`, and `RowVecs{T}`.

For other input types, please provide the data manually.

The keyword arguments are forwarded to the invocations of `f` with the
randomly generated inputs.
"""
function test_with_type end

"""
    example_inputs(rng::AbstractRNG, type)

Return a tuple of 4 inputs of type `type`. See `methods(example_inputs)` for information
around supported types. It is recommended that you utilise `StableRNGs.jl` for `rng` here
to ensure consistency across Julia versions.
"""
function example_inputs(rng::AbstractRNG, ::Type{Vector{Float64}})
    return map(n -> randn(rng, Float64, n), (1, 2, 3, 4))
end

function example_inputs(
    rng::AbstractRNG, ::Type{ColVecs{Float64,Matrix{Float64}}}; dim::Int=2
)
    return map(n -> ColVecs(randn(rng, dim, n)), (1, 2, 3, 4))
end

function example_inputs(
    rng::AbstractRNG, ::Type{RowVecs{Float64,Matrix{Float64}}}; dim::Int=2
)
    return map(n -> RowVecs(randn(rng, n, dim)), (1, 2, 3, 4))
end

function __init__()
    # Better error message if users forget to load Test
    Base.Experimental.register_error_hint(MethodError) do io, exc, _, _
        if (
            exc.f === test_interface ||
            exc.f === test_type_stability ||
            exc.f === test_with_type
        ) && Base.get_extension(KernelFunctions, :KernelFunctionsTestExt) === nothing
            print(io, "\nDid you forget to load Test?")
        end
    end
    return nothing
end

end # module
