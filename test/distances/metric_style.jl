@testset "metric_style" begin
    using KernelFunctions: metric_style, PairwiseStyle, ReductionStyle

    @test metric_style(Chebyshev()) === PairwiseStyle()
    @test metric_style(KernelFunctions.Delta()) === ReductionStyle(&)
    sum_metrics = (
        Cityblock(),
        Euclidean(),
        SqEuclidean(),
        KernelFunctions.DotProduct(),
        KernelFunctions.Sinus([0.5, 1.0, 2.0]),
    )
    @test all(d -> metric_style(d) === ReductionStyle(+), sum_metrics)

    # The metrics agree with their description as a reduction
    rng = MersenneTwister(42)
    a, b = rand(rng, 3), rand(rng, 3)
    for d in (sum_metrics[1:4]..., KernelFunctions.Delta()), y in (a, b)
        K = reduce(metric_style(d).op, Distances.eval_op.(Ref(d), a, y))
        @test Distances.eval_end(d, K) ≈ d(a, y)
    end
end
