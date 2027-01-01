@testset "gibbskernel" begin
    x = randn()
    y = randn()

    # this is the gibbs lengthscale function.
    ell(x) = exp(sum(sin, x))
    # create a gibbs kernel with our specific lengthscale function
    k_gibbs = GibbsKernel(ell)

    @test k_gibbs(x, y) ≈
        sqrt((2 * ell(x) * ell(y)) / (ell(x)^2 + ell(y)^2)) *
          exp(-(x - y)^2 / (ell(x)^2 + ell(y)^2))

    # the exponent of the prefactor is half the input dimension
    x = randn(2)
    y = randn(2)
    @test k_gibbs(x, y) ≈
        (2 * ell(x) * ell(y)) / (ell(x)^2 + ell(y)^2) *
          exp(-sum(abs2, x - y) / (ell(x)^2 + ell(y)^2))
    X = [[i, j] for i in -2.0:2.0 for j in -2.0:2.0]
    @test eigmin(Symmetric(kernelmatrix(k_gibbs, X))) > 0

    test_ADs(p -> GibbsKernel(x -> exp(only(p) * sum(sin, x))), [0.5])
end
