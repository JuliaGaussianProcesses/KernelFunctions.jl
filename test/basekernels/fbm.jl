@testset "FBM" begin
    rng = MersenneTwister(42)
    h = 0.3
    k = FBMKernel(; h=h)
    v1 = rand(rng, 3)
    v2 = rand(rng, 3)
    @test k(v1, v2) ≈
        (
        sqeuclidean(v1, zero(v1))^h + sqeuclidean(v2, zero(v2))^h -
        sqeuclidean(v1 - v2, zero(v1 - v2))^h
    ) / 2 atol = 1e-5
    @test repr(k) == "Fractional Brownian Motion Kernel (h = $(h))"

    test_interface(k; rtol=1e-5)
    @test repr(k) == "Fractional Brownian Motion Kernel (h = $(h))"
    # Not differentiable at coinciding inputs for `h < 0.5`
    test_ADs(h -> FBMKernel(; h=only(h)), [h]; coinciding=false)
    test_ADs(() -> FBMKernel(; h=0.7))
    test_ADs(FBMKernel; scalar_inputs=true)

    @testset "scalar inputs" begin
        x, y = rand(rng, 2)
        @test k(x, y) ≈ k([x], [y])
        @test k(x, x) ≈ abs2(x)^h
    end

    @testset "zero distance" begin
        pow = KernelFunctions._pow_dist
        for h in (0.0, 0.3, 1.0), d in (0.0, nextfloat(0.0), 0.7)
            @test pow(d, h) === d^h
        end
        @test @inferred(pow(0.0f0, 0.3f0)) === 0.0f0

        # No derivative at zero, regardless of the partials' signs and of which arguments
        # are dual numbers.
        dual = ForwardDiff.Dual
        for h in (0.0, 0.3, 1.0), p in (-1.0, 0.0, 1.0)
            for r in
                (pow(dual(0.0, p), h), pow(0.0, dual(h, p)), pow(dual(0.0, p), dual(h, p)))
                @test ForwardDiff.value(r) == 0.0^h
                @test iszero(ForwardDiff.partials(r))
            end
        end

        # Gradient with respect to coinciding inputs: only the `x` norm contributes.
        x = rand(rng, 3)
        expected = h * sum(abs2, x)^(h - 1) * x
        for backend in (AutoForwardDiff(), AutoReverseDiff(), ENZYME_BACKEND)
            @test DI.gradient(z -> k(z, x), backend, x) ≈ expected
        end
    end

    # Tests failing for Zygote@0.6.
    # Related to: https://github.com/FluxML/Zygote.jl/issues/1036
    if _TEST_ZYGOTE
        f(x, y) = x^y
        @test_broken !isinf(
            only(
                DI.gradient(
                    (x, y) -> sum(f.(x, y)),
                    AutoZygote(),
                    zeros(1),
                    DI.Constant(fill(0.9, 1)),
                ),
            ),
        )
    end
end
