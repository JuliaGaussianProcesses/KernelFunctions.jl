# Kernels on vectors of arbitrary, possibly different lengths
struct VarLengthKernel <: Kernel end
(::VarLengthKernel)(x, y) = sum(exp(-abs2(xi - yi)) for xi in x, yi in y)
KernelFunctions.requires_equal_dims(::VarLengthKernel) = false

struct SumDistance <: Distances.PreMetric end
(::SumDistance)(x, y) = abs2(sum(x) - sum(y))
Distances.result_type(::SumDistance, ::Type, ::Type) = Float64

struct VarLengthSimpleKernel <: SimpleKernel end
KernelFunctions.kappa(::VarLengthSimpleKernel, d::Real) = exp(-d)
KernelFunctions.metric(::VarLengthSimpleKernel) = SumDistance()
KernelFunctions.requires_equal_dims(::VarLengthSimpleKernel) = false

@testset "utils" begin
    using KernelFunctions: vec_of_vecs, ColVecs, RowVecs
    rng, N, D = MersenneTwister(123456), 10, 4
    x = randn(rng, N)
    X = randn(rng, D, N)
    v = randn(rng, D)
    w = randn(rng, N)

    @testset "VecOfVecs" begin
        @test vec_of_vecs(X; obsdim=1) == RowVecs(X)
        @test vec_of_vecs(X; obsdim=2) == ColVecs(X)
        @test_throws ArgumentError vec_of_vecs(X; obsdim=0)
        @test_throws ArgumentError vec_of_vecs(X; obsdim=3)
    end

    # Test Matrix data sets.
    function test_zero(DX::Union{ColVecs,RowVecs})
        zero_DX = zero(DX)
        @test all(iszero, zero_DX)
        @test zero_DX isa typeof(DX)
        @test size(zero_DX.X) == size(DX.X)
    end

    @testset "ColVecs" begin
        DX = ColVecs(X)
        @test DX == DX
        @test size(DX) == (N,)
        @test length(DX) == N
        @test getindex(DX, 5) isa AbstractVector
        @test getindex(DX, 5) == X[:, 5]
        @test getindex(DX, 1:2:6) isa ColVecs
        @test getindex(DX, 1:2:6) == ColVecs(X[:, 1:2:6])
        @test getindex(DX, :) == ColVecs(X)
        @test eachindex(DX) == 1:N
        @test first(DX) == X[:, 1]
        DX[2] = v
        @test DX[2] == v
        @test X[:, 2] == v
        test_zero(DX)

        Y = randn(rng, D, N + 1)
        DY = ColVecs(Y)
        @test KernelFunctions.pairwise(SqEuclidean(), DX) ≈
            pairwise(SqEuclidean(), X; dims=2)
        @test KernelFunctions.pairwise(SqEuclidean(), DX, DY) ≈
            pairwise(SqEuclidean(), X, Y; dims=2)
        @test vcat(DX, DY) isa ColVecs
        @test vcat(DX, DY).X == hcat(X, Y)
        K = zeros(N, N)
        KernelFunctions.pairwise!(SqEuclidean(), K, DX)
        @test K ≈ pairwise(SqEuclidean(), X; dims=2)
        K = zeros(N, N + 1)
        KernelFunctions.pairwise!(SqEuclidean(), K, DX, DY)
        @test K ≈ pairwise(SqEuclidean(), X, Y; dims=2)

        if _TEST_ZYGOTE
            let
                y, (dX,) = DI.value_and_pullback(
                    ColVecs, AutoZygote(), X, ((X=ones(size(X)),),)
                )
                @test y == DX
                @test dX == ones(size(X))

                y, (dDX,) = DI.value_and_pullback(
                    DX -> DX.X, AutoZygote(), DX, (ones(size(X)),)
                )
                @test y == X
                @test dDX.X == ones(size(X))
            end

        else
            @test_broken false  # Zygote not supported on Julia >= 1.12
        end
    end
    @testset "RowVecs" begin
        DX = RowVecs(X)
        @test DX == DX
        @test size(DX) == (D,)
        @test length(DX) == D
        @test getindex(DX, 2) isa AbstractVector
        @test getindex(DX, 2) == X[2, :]
        @test getindex(DX, 1:3) isa RowVecs
        @test getindex(DX, 1:3) == RowVecs(X[1:3, :])
        @test getindex(DX, :) == RowVecs(X)
        @test eachindex(DX) == 1:D
        @test first(DX) == X[1, :]
        DX[2] = w
        @test DX[2] == w
        @test X[2, :] == w
        test_zero(DX)

        Y = randn(rng, D + 1, N)
        DY = RowVecs(Y)
        @test KernelFunctions.pairwise(SqEuclidean(), DX) ≈
            pairwise(SqEuclidean(), X; dims=1)
        @test KernelFunctions.pairwise(SqEuclidean(), DX, DY) ≈
            pairwise(SqEuclidean(), X, Y; dims=1)
        @test vcat(DX, DY) isa RowVecs
        @test vcat(DX, DY).X == vcat(X, Y)
        K = zeros(D, D)
        KernelFunctions.pairwise!(SqEuclidean(), K, DX)
        @test K ≈ pairwise(SqEuclidean(), X; dims=1)
        K = zeros(D, D + 1)
        KernelFunctions.pairwise!(SqEuclidean(), K, DX, DY)
        @test K ≈ pairwise(SqEuclidean(), X, Y; dims=1)

        if _TEST_ZYGOTE
            let
                y, (dX,) = DI.value_and_pullback(
                    RowVecs, AutoZygote(), X, ((X=ones(size(X)),),)
                )
                @test y == DX
                @test dX == ones(size(X))

                y, (dDX,) = DI.value_and_pullback(
                    DX -> DX.X, AutoZygote(), DX, (ones(size(X)),)
                )
                @test y == X
                @test dDX.X == ones(size(X))
            end
        else
            @test_broken false  # Zygote not supported on Julia >= 1.12
        end
    end
    @testset "ColVecs + RowVecs" begin
        x_colvecs = ColVecs(randn(3, 5))
        x_rowvecs = RowVecs(randn(7, 3))

        @test isapprox(
            pairwise(SqEuclidean(), x_colvecs, x_rowvecs),
            pairwise(SqEuclidean(), collect(x_colvecs), collect(x_rowvecs)),
        )
        @test isapprox(
            pairwise(SqEuclidean(), x_rowvecs, x_colvecs),
            pairwise(SqEuclidean(), collect(x_rowvecs), collect(x_colvecs)),
        )
    end
    @testset "input checks" begin
        D = 3
        D⁻ = 2
        N1 = 2
        N2 = 3
        x = [rand(rng, D) for _ in 1:N1]
        x⁻ = [rand(rng, D⁻) for _ in 1:N1]
        y = [rand(rng, D) for _ in 1:N2]
        xx = [rand(rng, D, D) for _ in 1:N1]
        xx⁻ = [rand(rng, D, D⁻) for _ in 1:N1]
        yy = [rand(rng, D, D) for _ in 1:N2]

        @test KernelFunctions.dim("string") == 0
        @test KernelFunctions.dim(["string", "string2"]) == 0
        @test KernelFunctions.dim(rand(rng, 4)) == 1
        @test KernelFunctions.dim(x) == D

        @test_nowarn KernelFunctions.validate_inplace_dims(zeros(N1, N2), x, y)
        @test_throws DimensionMismatch KernelFunctions.validate_inplace_dims(
            zeros(N1, N1), x, y
        )
        @test_throws DimensionMismatch KernelFunctions.validate_inplace_dims(
            zeros(N1, N2), x⁻, y
        )
        @test_nowarn KernelFunctions.validate_inplace_dims(zeros(N1, N1), x)
        @test_nowarn KernelFunctions.validate_inplace_dims(zeros(N1), x)
        @test_throws DimensionMismatch KernelFunctions.validate_inplace_dims(zeros(N2), x)

        @test_nowarn KernelFunctions.validate_inputs(x, y)
        @test_throws DimensionMismatch KernelFunctions.validate_inputs(x⁻, y)

        @test_nowarn KernelFunctions.validate_inputs(xx, yy)
        @test_nowarn KernelFunctions.validate_inputs(xx⁻, yy)

        # The kernel decides whether the dimensions are checked.
        strict = SqExponentialKernel()
        lenient = ConstantKernel()
        @test_throws DimensionMismatch KernelFunctions.validate_inputs(strict, x⁻, y)
        @test KernelFunctions.validate_inputs(lenient, x⁻, y) === nothing
        K = zeros(N1, N2)
        @test_throws DimensionMismatch KernelFunctions.validate_inplace_dims(
            strict, K, x⁻, y
        )
        @test_nowarn KernelFunctions.validate_inplace_dims(lenient, K, x⁻, y)
        # The size of the output is always checked.
        @test_throws DimensionMismatch KernelFunctions.validate_inplace_dims(
            lenient, zeros(N1, N1), x⁻, y
        )
    end

    @testset "requires_equal_dims" begin
        requires_equal_dims = KernelFunctions.requires_equal_dims
        se = SqExponentialKernel()
        varlen = VarLengthKernel()
        varlen_simple = VarLengthSimpleKernel()

        @test requires_equal_dims(se)
        @test requires_equal_dims(NeuralNetworkKernel())
        @test requires_equal_dims(se ⊗ se)
        @test !requires_equal_dims(ZeroKernel())
        @test !requires_equal_dims(ConstantKernel())
        @test !requires_equal_dims(se ∘ ScaleTransform(2.0))
        for (k, expected) in ((se, true), (varlen, false))
            @test requires_equal_dims(2.0 * k) == expected
            @test requires_equal_dims(NormalizedKernel(k)) == expected
            @test requires_equal_dims(k + varlen) == expected
            @test requires_equal_dims(k * varlen) == expected
            @test requires_equal_dims(KernelSum([varlen, k])) == expected
            @test requires_equal_dims(KernelProduct([varlen, k])) == expected
            primitives = KernelFunctions.Primitive(varlen, k)
            nkn = KernelFunctions.NeuralKernelNetwork(primitives, identity)
            @test requires_equal_dims(nkn) == expected
        end

        # Vectors of varying length, both within and between collections (#512).
        # The lengths of the first elements differ for all pairs of collections.
        x0 = [rand(rng, n) for n in (1, 4, 2)]
        x1 = [rand(rng, n) for n in (3, 1, 5)]
        x2 = [rand(rng, n) for n in (2, 2, 6, 1)]
        @testset "$k" for k in (
            varlen,
            varlen_simple,
            ConstantKernel(),
            2.0 * varlen,
            NormalizedKernel(varlen),
            varlen + varlen_simple,
            varlen * varlen_simple,
            varlen + ConstantKernel(; c=0.5),
            varlen ∘ ScaleTransform(0.5),
            # The transformed inputs are of equal dimension.
            se ∘ FunctionTransform(sum),
            varlen + (se ∘ FunctionTransform(sum)),
        )
            test_interface(k, x0, x1, x2)
        end

        # Kernels that need inputs of the same dimension still check them.
        y0 = [rand(rng, 2) for _ in 1:3]
        y2 = [rand(rng, 3) for _ in 1:4]
        @testset "$k" for k in (
            se,
            WienerKernel(),
            NeuralNetworkKernel(),
            2.0 * se,
            se + varlen,
            se * varlen,
            se ∘ ScaleTransform(0.5),
        )
            for (a, b) in
                ((y0, y2), (ColVecs(reduce(hcat, y0)), ColVecs(reduce(hcat, y2))))
                @test_throws DimensionMismatch kernelmatrix(k, a, b)
                @test_throws DimensionMismatch kernelmatrix!(zeros(3, 4), k, a, b)
            end
        end
    end
end
