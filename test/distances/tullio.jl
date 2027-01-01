@testset "tullio" begin
    rng = MersenneTwister(123456)
    metrics = (Euclidean(), SqEuclidean(), KernelFunctions.DotProduct())
    D = 3
    backend = KernelFunctions.TullioBackend()

    @testset "pairwise_backend" begin
        X = rand(rng, D, 2)
        default = KernelFunctions.DistancesBackend()
        for d in metrics
            @test @inferred(KernelFunctions.pairwise_backend(d, X)) === backend
            @test @inferred(KernelFunctions.pairwise_backend(d, X, Float32.(X))) === backend
            # unsupported arrays and types of numbers
            for Y in (X', BigFloat.(X), ForwardDiff.Dual.(X), ReverseDiff.track(X))
                @test @inferred(KernelFunctions.pairwise_backend(d, X, Y)) === default
            end
        end
        @test KernelFunctions.pairwise_backend(Cityblock(), X) === default
        @test KernelFunctions.pairwise_backend(KernelFunctions.Delta(), X) === default
    end

    # The larger size is above the threshold for multi-threading
    @testset "$(nameof(typeof(d))), $T, N = $N" for d in metrics,
        T in (Float32, Float64),
        N in (5, 400)

        X = randn(rng, T, D, N)
        Y = randn(rng, T, D, N + 1)
        # Compare with the evaluation of each pair
        Kxy = [d(x, y) for x in eachcol(X), y in eachcol(Y)]
        Kxx = [d(x, y) for x in eachcol(X), y in eachcol(X)]
        for (x, y) in (
            (ColVecs(X), ColVecs(Y)),
            (RowVecs(permutedims(X)), RowVecs(permutedims(Y))),
            (ColVecs(view(X, :, :)), ColVecs(Y)),
        )
            K = @inferred KernelFunctions.pairwise(d, x, y)
            @test K isa Matrix{T}
            @test K ≈ Kxy
            @test KernelFunctions.pairwise(d, x) ≈ Kxx
            @test KernelFunctions.pairwise!(d, similar(Kxy), x, y) ≈ Kxy
            @test KernelFunctions.pairwise!(d, similar(Kxx), x) ≈ Kxx
        end
        @test KernelFunctions.pairwise(d, X[1, :], Y[1, :]) ≈
            [d(x, y) for x in X[1, :], y in Y[1, :]]
    end

    @testset "$(nameof(typeof(d))): dimensions" for d in metrics
        x = ColVecs(rand(rng, 2, 3))
        y = ColVecs(rand(rng, 3, 3))
        @test_throws DimensionMismatch KernelFunctions.pairwise(d, x, y)
        @test_throws DimensionMismatch KernelFunctions.pairwise!(d, zeros(2, 3), x, x)
    end

    @testset "$(nameof(typeof(d))): rrule" for d in metrics
        X = rand(rng, D, 4)
        Y = rand(rng, D, 5)
        test_rrule(
            KernelFunctions.pairwise_cols, backend ⊢ NoTangent(), d ⊢ NoTangent(), X, Y
        )
    end

    # Above the threshold for multi-threading, since the gradient tests of the kernels are not
    @testset "$(nameof(typeof(d))): large inputs, $(nameof(typeof(b)))" for d in metrics,
        b in (AutoMooncake(), ENZYME_BACKEND)

        X = rand(rng, D, 400)
        _, pullback = ChainRulesCore.rrule(KernelFunctions.pairwise_cols, backend, d, X, X)
        ref = sum(pullback(ones(400, 400))[4:5])
        f(X) = sum(KernelFunctions.pairwise(d, ColVecs(X)))
        @test DI.gradient(f, b, X) ≈ ref
    end

    @testset "no cancellation errors" begin
        x = [1e8 + 1, 1e8 + 2]
        @test KernelFunctions.pairwise(SqEuclidean(), x) == [0 1; 1 0]
    end

    @testset "derivative of Euclidean is zero for equal inputs" begin
        X = rand(rng, D, 4)
        _, pullback = ChainRulesCore.rrule(
            KernelFunctions.pairwise_cols, backend, Euclidean(), X, X
        )
        X̄, Ȳ = pullback(Matrix(1.0I, 4, 4))[4:5]
        @test iszero(X̄)
        @test iszero(Ȳ)
    end
end
