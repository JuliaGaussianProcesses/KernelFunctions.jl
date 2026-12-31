@testset "functors" begin
    # Scalar parameters are stored as scalars and can be mapped over with Functors.
    @testset "$(nameof(typeof(k)))" for (k, params) in (
        (ConstantKernel(; c=0.5), (:c,)),
        (LinearKernel(; c=0.5), (:c,)),
        (PolynomialKernel(; degree=3, c=0.5), (:c,)),
        (FBMKernel(; h=0.5), (:h,)),
        (MaternKernel(; ν=0.5), (:ν,)),
        (GammaExponentialKernel(; γ=0.5), (:γ,)),
        (RationalKernel(; α=0.5), (:α,)),
        (RationalQuadraticKernel(; α=0.5), (:α,)),
        (GammaRationalKernel(; α=0.5, γ=0.5), (:α, :γ)),
        (ScaledKernel(SqExponentialKernel(), 0.5), (:σ²,)),
        (ScaleTransform(0.5), (:s,)),
        (PeriodicTransform(0.5), (:f,)),
    )
        k2 = fmap(x -> x isa Real ? Float32(2 * x) : x, k)
        @test nameof(typeof(k2)) === nameof(typeof(k))
        for p in params
            @test getfield(k, p) === 0.5
            @test getfield(k2, p) === 1.0f0
        end
        k isa PolynomialKernel && @test k2.degree == 3
    end
end
