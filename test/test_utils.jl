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

# Known AD failures. Every matching scenario is still run, but as `@test_broken`: the tests
# error once it unexpectedly passes, and its entry has to be removed. Entries consist of
#   - kernel: name of the kernel (or of its transform, see `ad_name`)
#   - backend: ADTypes type of the AD backend
#   - scenario: pattern matching the names of the failing scenarios
#   - affected: whether the current Julia version is affected
#   - reason: short explanation
#   - issue: number of the GitHub issue
const KNOWN_AD_FAILURES = [
    (;
        kernel="MaternKernel",
        backend=AutoEnzyme,
        scenario=r"^kernelmatrix\(|^kernelmatrix_diag\(k, A, B",
        affected=true,
        reason="no derivative of `besselk` w.r.t. its order, which is not detected as constant",
        issue=630,
    ),
    (;
        kernel="FBMKernel",
        backend=AutoEnzyme,
        scenario=r"^kernelmatrix_diag\(k, A, B",
        affected=VERSION < v"1.11",
        reason="incorrect gradients on Julia 1.10",
        issue=629,
    ),
    (;
        kernel="RationalKernel",
        backend=AutoEnzyme,
        scenario=r"^kernelmatrix_diag\(k, A, B",
        affected=VERSION < v"1.11",
        reason="incorrect gradients on Julia 1.10",
        issue=629,
    ),
    (;
        kernel="SelectTransform (AxisArray)",
        backend=AutoEnzyme,
        scenario=r"",
        affected=VERSION < v"1.11",
        reason="reductions over `AxisArray`s do not compile on Julia 1.10",
        issue=631,
    ),
    (;
        kernel="SelectTransform (AxisArray)",
        backend=AutoReverseDiff,
        scenario=r"",
        affected=true,
        reason="pullbacks index into plain arrays with `Symbol`s",
        issue=526,
    ),
    (;
        kernel="SelectTransform (AxisArray)",
        backend=AutoZygote,
        scenario=r"",
        affected=true,
        reason="pullbacks index into plain arrays with `Symbol`s",
        issue=526,
    ),
]

ad_name(k::Kernel) = string(nameof(typeof(k)))
ad_name(k::TransformedKernel) = string(nameof(typeof(k.transform)))

"""Entry of `KNOWN_AD_FAILURES` that applies to `scenario`, or `nothing`."""
function known_failure(kernel, backend, scenario)
    i = findfirst(KNOWN_AD_FAILURES) do failure
        return failure.affected &&
               failure.kernel == kernel &&
               backend isa failure.backend &&
               occursin(failure.scenario, scenario)
    end
    return i === nothing ? nothing : KNOWN_AD_FAILURES[i]
end

# Outcomes of all AD tests, from which the documentation page about AD support is generated.
const AD_RESULTS = NamedTuple[]

"""
Write `AD_RESULTS` to a tab-separated file in the directory `AD_RESULTS_DIR`, if this
environment variable is set.
"""
function write_ad_results(group)
    dir = get(ENV, "AD_RESULTS_DIR", "")
    (isempty(dir) || isempty(AD_RESULTS)) && return nothing
    julia = "$(VERSION.major).$(VERSION.minor)"
    open(joinpath(mkpath(dir), "$julia-$(isempty(group) ? "all" : group).tsv"), "w") do io
        println(
            io,
            join(
                ("julia", "kernel", "backend", "scenario", "status", "reason", "issue"),
                '\t',
            ),
        )
        for r in AD_RESULTS
            println(
                io,
                join(
                    (julia, r.kernel, r.backend, r.scenario, r.status, r.reason, r.issue),
                    '\t',
                ),
            )
        end
    end
    return nothing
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

"""Test results of comparing the gradient of `scenario` with its reference."""
function gradient_results(@nospecialize(backend), @nospecialize(scenario))
    # The abstract element types avoid recompiling `test_differentiation` for every scenario.
    backends = AbstractADType[backend]
    scenarios = Scenario[scenario]
    ts = @testset CollectingTestSet "gradient" begin
        test_differentiation(
            backends, scenarios; isapprox=_isapprox_nothing, atol=1e-8, rtol=1e-5
        )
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
                status = ad_status(results)
                failure = known_failure(kernel, backend, scenario.name)
                reason = failure === nothing ? "" : failure.reason
                issue = failure === nothing ? "" : failure.issue
                push!(
                    AD_RESULTS,
                    (;
                        kernel,
                        backend=nameof(typeof(backend)),
                        scenario=scenario.name,
                        status,
                        reason,
                        issue,
                    ),
                )
                if failure !== nothing
                    @test_broken status === :ok
                else
                    foreach(r -> Test.record(Test.get_testset(), r), results)
                end
            end
        end
    end
    return nothing
end

"""Test the gradients of the kernel `kernelfunction(args)` w.r.t. its inputs and `args`."""
function test_ADs(kernelfunction, args=nothing; backends=DEFAULT_BACKENDS, dims=[3, 3])
    k = args === nothing ? kernelfunction() : kernelfunction(args)
    scenarios = _kernel_scenarios(kernelfunction, args, dims, MersenneTwister(42))
    return test_gradients(scenarios, ad_name(k); backends)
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
    return test_gradients(_mokernel_scenarios(k, dims, rng), ad_name(k); backends)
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
