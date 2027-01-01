# More test utilities. Can't be included in KernelFunctions because they introduce a number
# of additional deps that we don't want to have in the main package.

# AD utilities

const _TEST_ZYGOTE = VERSION < v"1.12"

const FD_BACKEND = AutoFiniteDifferences(; fdm=FiniteDifferences.central_fdm(5, 1))

const ENZYME_BACKEND = AutoEnzyme(;
    mode=Enzyme.set_runtime_activity(Enzyme.Reverse), function_annotation=Enzyme.Const
)

const DEFAULT_BACKENDS = if _TEST_ZYGOTE
    [AutoZygote(), AutoForwardDiff(), AutoReverseDiff(), AutoMooncake(), ENZYME_BACKEND]
else
    [AutoForwardDiff(), AutoReverseDiff(), AutoMooncake(), ENZYME_BACKEND]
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
    # Enzyme and Mooncake only support floating-point outputs, but kernels such as
    # `ZeroKernel` and `WhiteKernel` return integers or booleans.
    g = float ∘ f
    res1 = DI.gradient(g, FD_BACKEND, x, contexts...)
    return Scenario{:gradient,:out}(g, x, contexts...; res1, name)
end

include("ad_support.jl")

ad_name(k::Kernel) = string(nameof(typeof(k)))
ad_name(k::TransformedKernel) = string(nameof(typeof(k.transform)))

function check_ad_tested(kernel)
    kernel in AD_TESTED || error("please add $kernel to `AD_TESTED` in test/ad_support.jl")
    return nothing
end

function is_known_failure(kernel, backend, scenario)
    return any(KNOWN_AD_FAILURES) do failure
        return failure.kernel == kernel &&
               backend isa failure.backend &&
               (failure.fixed_in_julia === nothing || VERSION < failure.fixed_in_julia) &&
               any(prefix -> startswith(scenario, prefix), failure.scenarios)
    end
end

# Test set that collects the results of all nested test sets without reporting them.
struct CollectingTestSet <: Test.AbstractTestSet
    results::Vector{Test.Result}
end
CollectingTestSet(::AbstractString; kwargs...) = CollectingTestSet(Test.Result[])
function Test.record(ts::CollectingTestSet, result::Test.Result)
    return (push!(ts.results, result); result)
end
function Test.record(ts::CollectingTestSet, child::CollectingTestSet)
    return append!(ts.results, child.results)
end
function Test.finish(ts::CollectingTestSet)
    parent = Test.get_testset()
    parent isa CollectingTestSet && Test.record(parent, ts)
    return ts
end

"""
Test results of comparing the value and gradient of `scenario` with its references.

Almost all of the runtime is compilation, since every scenario is a new function. Hence we
call a single DI operator per scenario, instead of using
`DifferentiationInterfaceTest.test_differentiation`, which compiles and tests many variants
of each operator (with and without preparation, strict and non-strict, ...).
"""
function gradient_results(@nospecialize(backend), @nospecialize(scenario))
    (; f, x, y, res1, contexts) = scenario
    ts = @testset CollectingTestSet "gradient" begin
        value, grad = DI.value_and_gradient(f, backend, x, contexts...)
        @test value ≈ y atol = 1e-8 rtol = 1e-5
        @test _isapprox_nothing(grad, res1; atol=1e-8, rtol=1e-5)
    end
    return ts.results
end

"""
Summary of test results: `:error` if AD failed, `:wrong` if it returned incorrect gradients,
and `:ok` otherwise.
"""
function ad_status(results)
    any(r -> r isa Test.Error, results) && return :error
    any(r -> r isa Test.Fail, results) && return :wrong
    return any(r -> r isa Test.Pass, results) ? :ok : :error
end

"""
Test the gradients computed by `backends` against the references of `scenarios`.

Failures of `kernel` listed in `KNOWN_AD_FAILURES` are marked as broken.
"""
function test_gradients(scenarios, kernel; backends=DEFAULT_BACKENDS)
    @testset "AD correctness" begin
        @testset "$(nameof(typeof(backend)))" for backend in backends
            @testset "$(scenario.name)" for scenario in scenarios
                results = gradient_results(backend, scenario)
                if is_known_failure(kernel, backend, scenario.name)
                    @test_broken ad_status(results) === :ok
                else
                    foreach(r -> Test.record(Test.get_testset(), r), results)
                end
            end
        end
    end
    return nothing
end

"""
Test the gradients of the kernel `kernelfunction(args)` w.r.t. its inputs and `args`.

The inputs are `dims[1]`-dimensional vectors, or real numbers if `scalar_inputs=true`. Set
`coinciding=false` to skip gradients at two equal inputs, for kernels where these depend on
the direction.
"""
function test_ADs(
    kernelfunction,
    args=nothing;
    backends=DEFAULT_BACKENDS,
    dims=[3, 3],
    scalar_inputs=false,
    coinciding=true,
)
    k = args === nothing ? kernelfunction() : kernelfunction(args)
    rng = MersenneTwister(42)
    scenarios = if scalar_inputs
        _scalar_input_scenarios(kernelfunction, args, rng)
    else
        _kernel_scenarios(kernelfunction, args, dims, rng; coinciding)
    end
    check_ad_tested(ad_name(k))
    return test_gradients(scenarios, ad_name(k); backends)
end

function _scalar_input_scenarios(kernelfunction, args, rng)
    k = args === nothing ? kernelfunction() : kernelfunction(args)
    x = rand(rng, 4)
    y = rand(rng, 4)
    scenarios = Scenario[
        gradient_scenario(x -> k(only(x), y[1]), x[1:1]; name="k(x, y) w.r.t. scalar x"),
        gradient_scenario(
            x -> sum(kernelmatrix(k, x)), copy(x); name="kernelmatrix(k, x) w.r.t. scalars"
        ),
        gradient_scenario(
            x -> sum(kernelmatrix(k, x, y)),
            copy(x);
            name="kernelmatrix(k, x, y) w.r.t. scalars x",
        ),
        gradient_scenario(
            x -> sum(kernelmatrix_diag(k, x)),
            copy(x);
            name="kernelmatrix_diag(k, x) w.r.t. scalars",
        ),
        gradient_scenario(
            x -> sum(kernelmatrix_diag(k, x, y)),
            copy(x);
            name="kernelmatrix_diag(k, x, y) w.r.t. scalars x",
        ),
    ]
    if args !== nothing
        push!(
            scenarios,
            gradient_scenario(
                p -> sum(kernelmatrix(kernelfunction(p), x, y)),
                copy(args);
                name="kernelmatrix(k, x, y) of scalars w.r.t. params",
            ),
        )
    end
    return scenarios
end

function _kernel_scenarios(kernelfunction, args, dims, rng; coinciding=true)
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
    if coinciding
        push!(scenarios, gradient_scenario(y -> k(x, y), copy(x); name="k(x, y) at y = x"))
    end

    A = rand(rng, dims...)
    B = rand(rng, dims...)
    if coinciding
        # Without rounding errors, such that the distance is exactly zero
        A_round = round.(8 .* A) ./ 8
        push!(
            scenarios,
            gradient_scenario(
                b -> testfunction(k, A_round, b, 2),
                hcat(A_round[:, 1], B[:, 2:end]);
                name="kernelmatrix(k, A, B; obsdim=2) at B[:, 1] = A[:, 1]",
            ),
        )
    end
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
    check_ad_tested(ad_name(k))
    return test_gradients(
        _mokernel_scenarios(k, dims, MersenneTwister(42)), ad_name(k); backends
    )
end

"""
Test the gradients of the multi-output kernel `k` w.r.t. its continuous inputs, and of
`kernelfunction(args)` w.r.t. `args` and isotopic multi-output inputs.
"""
function test_ADs(
    kernelfunction, k::MOKernel, args; backends=DEFAULT_BACKENDS, dims=(in=3, out=2, obs=3)
)
    test_ADs(k; backends, dims)
    scenarios = _isotopic_scenarios(kernelfunction, args, dims, MersenneTwister(42))
    return test_gradients(scenarios, ad_name(k); backends)
end

function _isotopic_scenarios(kernelfunction, args, dims, rng)
    k = kernelfunction(args)
    A = rand(rng, dims.in, dims.obs)
    B = rand(rng, dims.in, dims.obs)
    scenarios = Scenario[]
    # `inputs` are functions instead of types since `kernelmatrix` with abstractly inferred
    # multi-output inputs can crash Julia 1.13
    for (name, inputs) in (
        "MOInputIsotopicByFeatures" => X -> MOInputIsotopicByFeatures(ColVecs(X), dims.out),
        "MOInputIsotopicByOutputs" => X -> MOInputIsotopicByOutputs(ColVecs(X), dims.out),
    )
        push!(
            scenarios,
            gradient_scenario(
                a -> testfunction(k, inputs(a), inputs(B)),
                copy(A);
                name="kernelmatrix(k, A, B) with $name w.r.t. A",
            ),
            gradient_scenario(
                p -> testfunction(kernelfunction(p), inputs(A), inputs(B)),
                copy(args);
                name="kernelmatrix(k(params), A, B) with $name",
            ),
            gradient_scenario(
                p -> testdiagfunction(kernelfunction(p), inputs(A)),
                copy(args);
                name="kernelmatrix_diag(k(params), A) with $name",
            ),
        )
    end
    return scenarios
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
