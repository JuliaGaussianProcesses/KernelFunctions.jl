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
    test_ADs(FBMKernel; backends=[AutoReverseDiff()])

    # Tests failing for ForwardDiff and Zygote@0.6.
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
