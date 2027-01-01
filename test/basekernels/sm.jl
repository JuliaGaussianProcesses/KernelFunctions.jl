@testset "sm" begin
    D_in = 5
    v1 = rand(D_in)
    v2 = rand(D_in)

    αs₁ = rand(3)
    αs₂ = rand(D_in, 3)
    γs = rand(D_in, 3)
    ωs = rand(D_in, 3)

    k1 = spectral_mixture_kernel(αs₁, γs, ωs)
    k2 = spectral_mixture_product_kernel(αs₂, γs, ωs)

    t = v1 - v2

    @test k1(v1, v2) ≈ sum(αs₁ .* exp.(-(t' * γs)' .^ 2 ./ 2) .* cospi.((t' * ωs)')) atol =
        1e-5

    @test isapprox(
        k2(v1, v2),
        prod([
            sum(
                αs₂[i, :]' .* exp.(-(γs[i, :]' * t[i]) .^ 2 ./ 2) .*
                cospi.(ωs[i, :]' * t[i]),
            ) for i in 1:length(t)
        ],);
        atol=1e-5,
    )

    @test_throws DimensionMismatch spectral_mixture_kernel(rand(5), rand(4, 3), rand(4, 3))
    @test_throws DimensionMismatch spectral_mixture_kernel(rand(3), rand(4, 3), rand(5, 3))
    @test_throws DimensionMismatch spectral_mixture_product_kernel(
        rand(5, 3), rand(4, 3), rand(5, 3)
    )

    # Standardised tests. Choose input dims carefully.
    @testset "ColVecs" begin
        x0 = ColVecs(randn(D_in, 3))
        x1 = ColVecs(randn(D_in, 3))
        x2 = ColVecs(randn(D_in, 2))
        TestUtils.test_interface(k1, x0, x1, x2)
        TestUtils.test_interface(k2, x0, x1, x2)
    end
    @testset "RowVecs" begin
        x0 = RowVecs(randn(3, D_in))
        x1 = RowVecs(randn(3, D_in))
        x2 = RowVecs(randn(2, D_in))
        TestUtils.test_interface(k1, x0, x1, x2)
        TestUtils.test_interface(k2, x0, x1, x2)
    end

    @testset "Type stability given static arrays" begin
        αs = @SVector rand(3)
        γs = @SMatrix rand(D_in, 3)
        ωs = @SMatrix rand(D_in, 3)
        @inferred spectral_mixture_kernel(αs, γs, ωs)
    end

    @testset "AD" begin
        αs, γs, ωs = αs₂[1:3, 1:2], γs[1:3, 1:2], ωs[1:3, 1:2]
        test_ADs(vcat(log.(αs[1, :]), vec(γs), vec(ωs))) do x
            return spectral_mixture_kernel(
                exp.(x[1:2]), reshape(x[3:8], 3, 2), reshape(x[9:14], 3, 2)
            )
        end

        # Only few tests, since compilation takes long and the components are tested above
        X = rand(3, 2)
        product_kernel(x) = spectral_mixture_product_kernel(
            exp.(reshape(x[1:6], 3, 2)), reshape(x[7:12], 3, 2), reshape(x[13:18], 3, 2)
        )
        params = vcat(log.(vec(αs)), vec(γs), vec(ωs))
        k = product_kernel(params)
        scenarios = [
            gradient_scenario(
                x -> testfunction(k, x, 2), X; name="kernelmatrix(k, X; obsdim=2)"
            ),
            gradient_scenario(
                p -> testfunction(product_kernel(p), X, 2),
                params;
                name="kernelmatrix(k, X; obsdim=2) w.r.t. params",
            ),
        ]
        test_gradients(scenarios, "KernelTensorProduct")
    end
end
