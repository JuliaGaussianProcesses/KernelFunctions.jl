# Tests that kernel matrices of inputs on the GPU are computed on the GPU, without scalar
# indexing, and agree with the results on the CPU.

const GPU_OPERATIONS = (
    "kernelmatrix(k, x)" => (k, x, y, z) -> kernelmatrix(k, x),
    "kernelmatrix(k, x, y)" => (k, x, y, z) -> kernelmatrix(k, x, y),
    "kernelmatrix!(K, k, x)" =>
        (k, x, y, z) -> kernelmatrix!(_gpu_output(x, length(x), length(x)), k, x),
    "kernelmatrix!(K, k, x, y)" =>
        (k, x, y, z) -> kernelmatrix!(_gpu_output(x, length(x), length(y)), k, x, y),
    "kernelmatrix_diag(k, x)" => (k, x, y, z) -> kernelmatrix_diag(k, x),
    "kernelmatrix_diag(k, x, z)" => (k, x, y, z) -> kernelmatrix_diag(k, x, z),
    "kernelmatrix_diag!(K, k, x)" =>
        (k, x, y, z) -> kernelmatrix_diag!(_gpu_output(x, length(x)), k, x),
    "kernelmatrix_diag!(K, k, x, z)" =>
        (k, x, y, z) -> kernelmatrix_diag!(_gpu_output(x, length(x)), k, x, z),
)

_gpu_output(x, dims...) = fill!(similar(_parent(x), Float32, dims...), NaN32)
_parent(x::AbstractVector{<:Real}) = x
_parent(x::Union{ColVecs,RowVecs}) = x.X
_parent(x::Union{MOInput,KernelFunctions.MOInputIsotopicByFeatures}) = _parent(x.x)

_to_gpu(x::AbstractVector{<:Real}) = CuArray(x)
_to_gpu(x::ColVecs) = ColVecs(CuArray(x.X))
_to_gpu(x::RowVecs) = RowVecs(CuArray(x.X))
function _to_gpu(x::T) where {T<:Union{MOInput,KernelFunctions.MOInputIsotopicByFeatures}}
    return Base.typename(T).wrapper(_to_gpu(x.x), x.out_dim)
end

# Lazy constant arrays can be combined with arrays on the GPU.
_on_gpu(K) = K isa Union{CuArray,KernelFunctions.FillArrays.AbstractFill}

# Known failures
#
# Prefixes of the names of the failing operations. They are still run, but as broken tests:
# the tests error once one of them unexpectedly passes, and its entry has to be updated.
#
# Common reasons:
#   - `kernelmatrix_diag!`, and `kernelmatrix!` of kernels without a specialized method,
#     evaluate the kernel for every pair of observations, which are views of a `CuArray`.
#   - Kernels that store their scalar parameters as `Vector`s can't be passed to the GPU.
#     Fixed by https://github.com/JuliaGaussianProcesses/KernelFunctions.jl/pull/627
const BROKEN_DIAG! = ("kernelmatrix_diag!",)
const BROKEN_INPLACE = ("kernelmatrix!", "kernelmatrix_diag!")
const BROKEN_ALL = ("kernelmatrix",)

"""
Test all operations with `kernel` and the inputs `x`, `y` and `z` moved to the GPU.

`kernel_gpu` is the same kernel with its array parameters, if any, on the GPU. Operations
whose name starts with one of the strings in `broken` are marked as broken.
"""
function test_gpu(kernel, (x, y, z); kernel_gpu=kernel, broken=())
    xs_gpu = map(_to_gpu, (x, y, z))
    @testset "$name" for (name, f) in GPU_OPERATIONS
        expected = f(kernel, x, y, z)
        @test begin
            K = f(kernel_gpu, xs_gpu...)
            _on_gpu(K) && isapprox(Array(K), expected; atol=1.0f-5, rtol=1.0f-4)
        end broken = any(prefix -> startswith(name, prefix), broken)
    end
end

# Custom metric that implements the interface of `Distances.UnionMetrics`
struct HalfCityblock <: Distances.UnionMetric end
(d::HalfCityblock)(a, b) = Distances._evaluate(d, a, b, nothing)
Distances.eval_op(::HalfCityblock, a, b) = abs(a - b)
Distances.eval_end(::HalfCityblock, s) = s / 2

@testset "cuda" begin
    @test CUDA.functional()
    CUDA.allowscalar(false)
    rng = MersenneTwister(123)

    # `x` and `z` have the same length
    reals = Tuple(rand(rng, Float32, n) for n in (5, 4, 5))
    colvecs = Tuple(ColVecs(rand(rng, Float32, 3, n)) for n in (5, 4, 5))
    rowvecs = map(x -> RowVecs(permutedims(x.X)), colvecs)
    inputs = ("Vector" => reals, "ColVecs" => colvecs, "RowVecs" => rowvecs)

    @testset "pairwise and colwise" begin
        w = Float32[0.5, 1, 2]
        metrics = (
            Euclidean(),
            SqEuclidean(),
            SqEuclidean(1e-3),
            Cityblock(),
            Chebyshev(),
            Minkowski(3.0f0),
            TotalVariation(),
            Hamming(),
            Jaccard(),
            BrayCurtis(),
            CosineDist(),
            CorrDist(),
            SpanNormDist(),
            RenyiDivergence(2.0f0),
            ChiSqDist(),
            KLDivergence(),
            GenKLDivergence(),
            JSDivergence(),
            PeriodicEuclidean(w),
            WeightedEuclidean(w),
            WeightedSqEuclidean(w),
            WeightedCityblock(w),
            WeightedMinkowski(w, 3.0f0),
            WeightedHamming(w),
            HalfCityblock(),
            KernelFunctions.DotProduct(),
            KernelFunctions.Delta(),
            KernelFunctions.Sinus(w),
        )
        @testset "$(nameof(typeof(d)))" for d in metrics
            X, Y, Z = map(x -> x.X, colvecs)
            Xgpu, Ygpu, Zgpu = map(CuArray, (X, Y, Z))
            # Dense arrays and wrappers
            for (wrap, wrap_gpu) in (
                (ColVecs, ColVecs),
                (X -> RowVecs(X'), X -> RowVecs(X')),
                (X -> ColVecs(view(X, [1, 3, 2], :)), X -> ColVecs(view(X, [1, 3, 2], :))),
            )
                x, y, z = map(wrap, (X, Y, Z))
                xgpu, ygpu, zgpu = map(wrap_gpu, (Xgpu, Ygpu, Zgpu))
                for (K, expected) in (
                    (KernelFunctions.pairwise(d, xgpu), KernelFunctions.pairwise(d, x)),
                    (
                        KernelFunctions.pairwise(d, xgpu, ygpu),
                        KernelFunctions.pairwise(d, x, y),
                    ),
                    (KernelFunctions.colwise(d, xgpu), KernelFunctions.colwise(d, x)),
                    (
                        KernelFunctions.colwise(d, xgpu, zgpu),
                        KernelFunctions.colwise(d, x, z),
                    ),
                )
                    @test K isa CuArray
                    @test eltype(K) === eltype(expected)
                    @test Array(K) ≈ expected atol = 1.0f-5
                end
            end

            xgpu, ygpu = ColVecs(Xgpu), ColVecs(Ygpu)
            @test_throws DimensionMismatch KernelFunctions.pairwise(
                d, xgpu, ColVecs(Ygpu[1:2, :])
            )
            @test_throws DimensionMismatch KernelFunctions.colwise(d, xgpu, ygpu)
        end

        x = ColVecs(CuArray(first(colvecs).X))

        # Number of parameters and features differ
        for d in (WeightedEuclidean(w[1:2]), KernelFunctions.Sinus(w[1:2]))
            @test_throws DimensionMismatch KernelFunctions.pairwise(d, x)
        end

        # Parameters on the GPU
        @test KernelFunctions.pairwise(WeightedEuclidean(CuArray(w)), x) ==
            KernelFunctions.pairwise(WeightedEuclidean(w), x)

        # Metric for Boolean features
        b = rand(rng, Bool, 3, 5)
        K = KernelFunctions.pairwise(RogersTanimoto(), ColVecs(CuArray(b)))
        @test K isa CuArray
        @test Array(K) ≈ KernelFunctions.pairwise(RogersTanimoto(), ColVecs(b)) nans = true

        # Unsupported metrics
        for d in (BhattacharyyaDist(), MeanAbsDeviation())
            @test_throws ArgumentError KernelFunctions.pairwise(d, x)
            @test_throws ArgumentError KernelFunctions.colwise(d, x, x)
        end
    end

    # `reals` and `vecs` are the known failures for `Vector` and `ColVecs`/`RowVecs` inputs
    @testset "$(nameof(typeof(t.kernel))) ($i)" for (i, t) in enumerate((
        # Base kernels
        (kernel=ZeroKernel(), reals=(), vecs=()),
        (kernel=ConstantKernel(; c=2.0f0), reals=(), vecs=()),
        (kernel=WhiteKernel(), reals=(), vecs=BROKEN_DIAG!),
        (kernel=CosineKernel(), reals=(), vecs=BROKEN_DIAG!),
        (kernel=SqExponentialKernel(), reals=(), vecs=BROKEN_DIAG!),
        (kernel=SqExponentialKernel(; metric=Cityblock()), reals=(), vecs=BROKEN_DIAG!),
        (kernel=ExponentialKernel(), reals=(), vecs=BROKEN_DIAG!),
        (kernel=ExponentiatedKernel(), reals=(), vecs=BROKEN_DIAG!),
        (kernel=Matern32Kernel(), reals=(), vecs=BROKEN_DIAG!),
        (kernel=Matern52Kernel(), reals=(), vecs=BROKEN_DIAG!),
        (kernel=Matern72Kernel(), reals=(), vecs=BROKEN_DIAG!),
        (kernel=PiecewisePolynomialKernel(; degree=0, dim=3), reals=(), vecs=BROKEN_DIAG!),
        (kernel=PiecewisePolynomialKernel(; degree=1, dim=3), reals=(), vecs=BROKEN_DIAG!),
        (kernel=PiecewisePolynomialKernel(; degree=2, dim=3), reals=(), vecs=BROKEN_DIAG!),
        (kernel=PiecewisePolynomialKernel(; degree=3, dim=3), reals=(), vecs=BROKEN_DIAG!),
        (kernel=NeuralNetworkKernel(), reals=(), vecs=BROKEN_INPLACE),
        (kernel=gaborkernel(), reals=(), vecs=BROKEN_INPLACE),
        # Parameters are stored as `Vector`s
        (kernel=LinearKernel(; c=1.0f0), reals=BROKEN_INPLACE, vecs=BROKEN_INPLACE),
        (
            kernel=PolynomialKernel(; degree=2, c=1.0f0),
            reals=BROKEN_INPLACE,
            vecs=BROKEN_INPLACE,
        ),
        (kernel=RationalKernel(; α=2.0f0), reals=BROKEN_INPLACE, vecs=BROKEN_INPLACE),
        (
            kernel=RationalQuadraticKernel(; α=2.0f0),
            reals=BROKEN_INPLACE,
            vecs=BROKEN_INPLACE,
        ),
        (
            kernel=RationalQuadraticKernel(; α=2.0f0, metric=Cityblock()),
            reals=BROKEN_INPLACE,
            vecs=BROKEN_INPLACE,
        ),
        (
            kernel=GammaRationalKernel(; α=2.0f0, γ=1.5f0),
            reals=BROKEN_INPLACE,
            vecs=BROKEN_INPLACE,
        ),
        (kernel=GammaExponentialKernel(; γ=1.5f0), reals=BROKEN_ALL, vecs=BROKEN_ALL),
        # Additionally, `besselk` is not available on the GPU
        (kernel=MaternKernel(; ν=1.3f0), reals=BROKEN_ALL, vecs=BROKEN_ALL),
        (kernel=FBMKernel(; h=0.3f0), reals=BROKEN_INPLACE, vecs=BROKEN_INPLACE),
        # Only defined for pairs of observations
        (kernel=WienerKernel(; i=0), reals=(), vecs=BROKEN_ALL),
        (kernel=WienerKernel(; i=1), reals=(), vecs=BROKEN_ALL),
        (kernel=WienerKernel(; i=2), reals=(), vecs=BROKEN_ALL),
        (kernel=WienerKernel(; i=3), reals=(), vecs=BROKEN_ALL),
        (
            kernel=GibbsKernel(; lengthscale=x -> exp(-sum(x))),
            reals=BROKEN_ALL,
            vecs=BROKEN_ALL,
        ),
        # Composite kernels
        (kernel=SqExponentialKernel() + Matern32Kernel(), reals=(), vecs=BROKEN_INPLACE),
        (kernel=SqExponentialKernel() * Matern32Kernel(), reals=(), vecs=BROKEN_INPLACE),
        (kernel=2.0f0 * SqExponentialKernel(), reals=BROKEN_INPLACE, vecs=BROKEN_INPLACE),
        (
            kernel=NormalizedKernel(ExponentiatedKernel()),
            # `first(x)` is a scalar operation if `x` is a vector of reals
            reals=("kernelmatrix_diag(k, x)", "kernelmatrix_diag!(K, k, x)"),
            vecs=("kernelmatrix_diag!(K, k, x, z)",),
        ),
        # Transforms
        (kernel=SqExponentialKernel() ∘ ScaleTransform(2.0f0), reals=(), vecs=BROKEN_DIAG!),
        (
            kernel=SqExponentialKernel() ∘ FunctionTransform(x -> sin.(x)),
            reals=(),
            vecs=BROKEN_DIAG!,
        ),
        (
            kernel=SqExponentialKernel() ∘
                   (ScaleTransform(2.0f0) ∘ FunctionTransform(x -> sin.(x))),
            reals=(),
            vecs=BROKEN_DIAG!,
        ),
    ))
        @testset "$name" for (name, x) in inputs
            test_gpu(t.kernel, x; broken=name == "Vector" ? t.reals : t.vecs)
        end
    end

    vec_inputs = ("ColVecs" => colvecs, "RowVecs" => rowvecs)

    @testset "PeriodicKernel" begin
        # The parameter `r` is a `Vector`
        test_gpu(PeriodicKernel(; r=Float32[0.5]), reals; broken=BROKEN_ALL)
        @testset "$name" for (name, x) in vec_inputs
            test_gpu(PeriodicKernel(; r=Float32[0.5, 1, 2]), x; broken=BROKEN_ALL)
        end
    end

    @testset "KernelTensorProduct" begin
        k = SqExponentialKernel() ⊗ Matern32Kernel() ⊗ CosineKernel()
        @testset "$name" for (name, x) in vec_inputs
            # `TensorCore.hadamard!` uses scalar indexing
            test_gpu(k, x; broken=BROKEN_INPLACE)
        end
    end

    @testset "NeuralKernelNetwork" begin
        primitives = KernelFunctions.Primitive(SqExponentialKernel(), Matern32Kernel())
        W = rand(rng, Float32, 1, 2)
        nkn(W) =
            KernelFunctions.NeuralKernelNetwork(primitives, KernelFunctions.LinearLayer(W))
        @testset "$name" for (name, x) in inputs
            test_gpu(nkn(W), x; kernel_gpu=nkn(CuArray(W)))
        end
    end

    @testset "spectral mixture kernel" begin
        αs = Float32[1, 2]
        γs, ωs = rand(rng, Float32, 3, 2), rand(rng, Float32, 3, 2)
        k = spectral_mixture_kernel(αs, γs, ωs)
        kernel_gpu = spectral_mixture_kernel(αs, CuArray(γs), CuArray(ωs))
        @testset "$name" for (name, x) in vec_inputs
            # The product of the adjoint of a vector and a matrix is not a dense matrix
            broken = name == "ColVecs" ? BROKEN_ALL : BROKEN_INPLACE
            test_gpu(k, x; kernel_gpu, broken)
        end
    end

    @testset "transforms with array parameters" begin
        se = SqExponentialKernel()
        v = Float32[0.5, 1, 2]
        A = rand(rng, Float32, 2, 3)
        a = rand(rng, Float32, 2, 1)

        @testset "$name" for (name, x) in vec_inputs
            @testset "ARDTransform" begin
                kernel_gpu = se ∘ ARDTransform(CuArray(v))
                test_gpu(se ∘ ARDTransform(v), x; kernel_gpu, broken=BROKEN_DIAG!)
                kernel_gpu = with_lengthscale(se, CuArray(v))
                test_gpu(with_lengthscale(se, v), x; kernel_gpu, broken=BROKEN_DIAG!)
            end
            @testset "LinearTransform" begin
                kernel_gpu = se ∘ LinearTransform(CuArray(A))
                test_gpu(se ∘ LinearTransform(A), x; kernel_gpu, broken=BROKEN_DIAG!)
            end
            @testset "SelectTransform" begin
                test_gpu(se ∘ SelectTransform([1, 3]), x; broken=BROKEN_DIAG!)
                test_gpu(se ∘ SelectTransform(1:2), x; broken=BROKEN_DIAG!)
                test_gpu(se ∘ SelectTransform(2), x)
            end
        end
        @testset "Vector" begin
            @testset "ARDTransform" begin
                kernel_gpu = se ∘ ARDTransform(CuArray(v[1:1]))
                test_gpu(se ∘ ARDTransform(v[1:1]), reals; kernel_gpu)
                @test_throws DimensionMismatch kernelmatrix(
                    se ∘ ARDTransform(CuArray(v)), CuArray(first(reals))
                )
            end
            @testset "LinearTransform" begin
                # Collects the inputs on the CPU
                kernel_gpu = se ∘ LinearTransform(CuArray(a))
                test_gpu(se ∘ LinearTransform(a), reals; kernel_gpu, broken=BROKEN_ALL)
            end
            @testset "PeriodicTransform" begin
                test_gpu(se ∘ PeriodicTransform(0.5f0), reals; broken=BROKEN_DIAG!)
            end
        end
    end

    @testset "multi-output kernels" begin
        se = SqExponentialKernel()
        kernels = [se, Matern32Kernel()]
        W = rand(rng, Float32, 2, 2)
        B = Float32[1 0.5; 0.5 1]
        @testset "$(nameof(MOI))" for MOI in
                                      (MOInput, KernelFunctions.MOInputIsotopicByFeatures)
            x = map(x -> MOI(x, 2), colvecs)
            # Except for `kernelmatrix` of `IndependentMOKernel`, the kernels are evaluated
            # for every pair of observations or use scalar indexing of their parameters.
            @testset "IndependentMOKernel" begin
                test_gpu(IndependentMOKernel(se), x; broken=("kernelmatrix_diag",))
            end
            @testset "IntrinsicCoregionMOKernel" begin
                test_gpu(IntrinsicCoregionMOKernel(se, B), x; broken=BROKEN_ALL)
            end
            @testset "LatentFactorMOKernel" begin
                slfm(A) = LatentFactorMOKernel(kernels, IndependentMOKernel(se), A)
                test_gpu(slfm(W), x; kernel_gpu=slfm(CuArray(W)), broken=BROKEN_ALL)
            end
            @testset "LinearMixingModelKernel" begin
                lmm(H) = LinearMixingModelKernel(kernels, H)
                test_gpu(lmm(W), x; kernel_gpu=lmm(CuArray(W)), broken=BROKEN_ALL)
            end
        end
        # The constructor computes the eigenvalues of `B` with LAPACK
        @test_broken IntrinsicCoregionMOKernel(se, CuArray(B)) isa MOKernel
    end
end
