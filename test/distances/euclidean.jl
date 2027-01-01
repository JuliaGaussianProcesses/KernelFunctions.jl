@testset "euclidean" begin
    rng = MersenneTwister(123456)
    X = randn(rng, 3, 4)
    Y = randn(rng, 3, 5)

    @testset "same values as Distances" for d in (Euclidean(), Euclidean(1e-8))
        x, y = ColVecs(X), ColVecs(Y)
        @test KernelFunctions.pairwise(d, x) == pairwise(d, X; dims=2)
        @test KernelFunctions.pairwise(d, x, y) == pairwise(d, X, Y; dims=2)
        @test KernelFunctions.pairwise(d, collect(x), collect(y)) ≈
            pairwise(d, X, Y; dims=2)
        @test KernelFunctions.colwise(d, x, ColVecs(Y[:, 1:4])) == colwise(d, X, Y[:, 1:4])
        @test KernelFunctions._evaluate(d, x[1], y[1]) == d(x[1], y[1])
        @test KernelFunctions._evaluate(d, 1, 3) == 2
    end
    @test @inferred(KernelFunctions._sqrt_sqdist(0)) === 0.0
    @test @inferred(KernelFunctions._sqrt_sqdist(0.0f0)) === 0.0f0

    # https://github.com/JuliaGaussianProcesses/KernelFunctions.jl/issues/571
    # The kernel is maximal if both inputs are equal, hence its gradient is zero
    @testset "coinciding inputs" for backend in (AutoForwardDiff(), AutoReverseDiff()),
        k in
        (MaternKernel(; ν=2.1), Matern52Kernel(), Matern32Kernel() ∘ ScaleTransform(0.5))

        X = round.(8 .* X) ./ 8 # no rounding errors in the distances
        x = X[:, 1]
        @test iszero(DI.gradient(z -> k(z, x), backend, x))

        # Two equal inputs, and equal inputs in both collections
        Z = X[:, [1, 1]]
        @test iszero(DI.gradient(z -> sum(kernelmatrix(k, ColVecs(z))), backend, Z))
        @test iszero(
            DI.gradient(z -> sum(kernelmatrix(k, ColVecs(z), ColVecs(Z))), backend, Z)
        )
        @test iszero(
            DI.gradient(z -> sum(kernelmatrix_diag(k, ColVecs(z), ColVecs(Z))), backend, Z)
        )
    end

    # https://github.com/JuliaGaussianProcesses/KernelFunctions.jl/issues/517
    @testset "second derivatives" begin
        derivative = ForwardDiff.derivative
        mixed(k) = derivative(s -> derivative(t -> k(s, t), 0.0), 0.0)
        ν = 5
        @test mixed(MaternKernel(; ν)) ≈ ν / (ν - 1)

        # Not supported for vectors, but should not be silently incorrect
        mixed_vec(k) = derivative(s -> derivative(t -> k([s], [t]), 0.0), 0.0)
        @test isnan(mixed_vec(MaternKernel(; ν)))
    end
end
