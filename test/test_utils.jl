# More test utilities. Can't be included in KernelFunctions because they introduce a number
# of additional deps that we don't want to have in the main package.

# AD utilities

const _TEST_ZYGOTE = VERSION < v"1.12"

const FD_BACKEND = AutoFiniteDifferences(; fdm=FiniteDifferences.central_fdm(5, 1))

const DEFAULT_BACKENDS = if _TEST_ZYGOTE
    [AutoZygote(), AutoForwardDiff(), AutoReverseDiff(), AutoMooncake()]
else
    [AutoForwardDiff(), AutoReverseDiff(), AutoMooncake()]
end

# Helper functions for kernel matrix tests
testfunction(k, A, B, dim) = sum(kernelmatrix(k, A, B; obsdim=dim))
testfunction(k, A, dim) = sum(kernelmatrix(k, A; obsdim=dim))
testdiagfunction(k, A, dim) = sum(kernelmatrix_diag(k, A; obsdim=dim))
testdiagfunction(k, A, B, dim) = sum(kernelmatrix_diag(k, A, B; obsdim=dim))

testfunction(k::MOKernel, A, B) = sum(kernelmatrix(k, A, B))
testfunction(k::MOKernel, A) = sum(kernelmatrix(k, A))
testdiagfunction(k::MOKernel, A) = sum(kernelmatrix_diag(k, A))
testdiagfunction(k::MOKernel, A, B) = sum(kernelmatrix_diag(k, A, B))

# Zygote returns `nothing` instead of zeros for inputs that do not affect the output.
function _isapprox_nothing(a, b; kwargs...)
    a_val = isnothing(a) ? zero.(b) : a
    b_val = isnothing(b) ? zero.(a) : b
    return Base.isapprox(a_val, b_val; kwargs...)
end

"""Gradient `Scenario` of `f` at `x` whose reference result comes from finite differences."""
function gradient_scenario(f, x, contexts::DI.Context...; name=nothing)
    # Mooncake only supports floating-point outputs, but e.g. `ZeroKernel` returns `Bool`s.
    g = float ∘ f
    res1 = DI.gradient(g, FD_BACKEND, x, contexts...)
    return Scenario{:gradient,:out}(g, x, contexts...; res1, name)
end

"""
Test the values and gradients computed by `backends` against the references of `scenarios`.

Almost all of the runtime is compilation, since every scenario is a new function. Hence we
call a single DI operator per scenario, instead of using
`DifferentiationInterfaceTest.test_differentiation`, which compiles and tests many variants
of each operator (with and without preparation, strict and non-strict, ...).
"""
function test_gradients(scenarios; backends=DEFAULT_BACKENDS)
    @testset "AD correctness" begin
        @testset "$backend" for backend in backends
            @testset "$(scen.name)" for scen in scenarios
                y, grad = DI.value_and_gradient(scen.f, backend, scen.x, scen.contexts...)
                @test y ≈ scen.y atol = 1e-8 rtol = 1e-5
                @test _isapprox_nothing(grad, scen.res1; atol=1e-8, rtol=1e-5)
            end
        end
    end
end

"""Test the gradients of the kernel `kernelfunction(args)` w.r.t. its inputs and `args`."""
function test_ADs(kernelfunction, args=nothing; backends=DEFAULT_BACKENDS, dims=[3, 3])
    rng = MersenneTwister(42)
    return test_gradients(_kernel_scenarios(kernelfunction, args, dims, rng); backends)
end

function _kernel_scenarios(kernelfunction, args, dims, rng)
    k = args === nothing ? kernelfunction() : kernelfunction(args)
    scenarios = Scenario[]

    if k isa SimpleKernel
        for d in log.([eps(), rand(rng)])
            push!(scenarios, gradient_scenario(x -> kappa(k, exp(x[1])), [d]; name="kappa"))
        end
    end

    x = rand(rng, dims[1])
    y = rand(rng, dims[1])
    push!(scenarios, gradient_scenario(x -> k(x, y), copy(x); name="k(x, y) w.r.t. x"))
    push!(scenarios, gradient_scenario(y -> k(x, y), copy(y); name="k(x, y) w.r.t. y"))
    if args !== nothing
        push!(
            scenarios,
            gradient_scenario(
                p -> kernelfunction(p)(x, y), copy(args); name="k(x, y) w.r.t. params"
            ),
        )
    end

    A = rand(rng, dims...)
    B = rand(rng, dims...)
    for (fname, testfn) in
        (("kernelmatrix", testfunction), ("kernelmatrix_diag", testdiagfunction)),
        dim in 1:2

        unary = "$fname(k, A; obsdim=$dim)"
        binary = "$fname(k, A, B; obsdim=$dim)"
        push!(scenarios, gradient_scenario(a -> testfn(k, a, dim), copy(A); name=unary))
        push!(
            scenarios,
            gradient_scenario(a -> testfn(k, a, B, dim), copy(A); name="$binary w.r.t. A"),
        )
        push!(
            scenarios,
            gradient_scenario(b -> testfn(k, A, b, dim), copy(B); name="$binary w.r.t. B"),
        )
        if args !== nothing
            push!(
                scenarios,
                gradient_scenario(
                    p -> testfn(kernelfunction(p), A, dim),
                    copy(args);
                    name="$unary w.r.t. params",
                ),
            )
            push!(
                scenarios,
                gradient_scenario(
                    p -> testfn(kernelfunction(p), A, B, dim),
                    copy(args);
                    name="$binary w.r.t. params",
                ),
            )
        end
    end

    return scenarios
end

"""Test the gradients of the multi-output kernel `k` w.r.t. its continuous inputs."""
function test_ADs(k::MOKernel; backends=DEFAULT_BACKENDS, dims=(in=3, out=2, obs=3))
    rng = MersenneTwister(42)
    return test_gradients(_mokernel_scenarios(k, dims, rng); backends)
end

# Pair the columns of `X` with the output indices of the multi-output inputs `inputs`.
_with_outputs(X, inputs) = tuple.(eachcol(X), last.(inputs))

function _mokernel_scenarios(k::MOKernel, dims, rng)
    x = (rand(rng, dims.in), rand(rng, 1:(dims.out)))
    y = (rand(rng, dims.in), rand(rng, 1:(dims.out)))
    scenarios = Scenario[
        gradient_scenario(a -> k((a, x[2]), y), copy(x[1]); name="k(x, y) w.r.t. x"),
        gradient_scenario(b -> k(x, (b, y[2])), copy(y[1]); name="k(x, y) w.r.t. y"),
    ]

    A = [(randn(rng, dims.in), rand(rng, 1:(dims.out))) for _ in 1:(dims.obs)]
    B = [(randn(rng, dims.in), rand(rng, 1:(dims.out))) for _ in 1:(dims.obs)]
    A_mat = reduce(hcat, first.(A))
    B_mat = reduce(hcat, first.(B))
    for (fname, testfn) in
        (("kernelmatrix", testfunction), ("kernelmatrix_diag", testdiagfunction))
        push!(
            scenarios,
            gradient_scenario(
                a -> testfn(k, _with_outputs(a, A)), copy(A_mat); name="$fname(k, A)"
            ),
        )
        push!(
            scenarios,
            gradient_scenario(
                a -> testfn(k, _with_outputs(a, A), B),
                copy(A_mat);
                name="$fname(k, A, B) w.r.t. A",
            ),
        )
        push!(
            scenarios,
            gradient_scenario(
                b -> testfn(k, A, _with_outputs(b, B)),
                copy(B_mat);
                name="$fname(k, A, B) w.r.t. B",
            ),
        )
    end

    return scenarios
end
