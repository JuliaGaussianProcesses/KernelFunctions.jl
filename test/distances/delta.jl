@testset "delta" begin
    A = rand(10, 5)
    B = rand(20, 5)
    d = KernelFunctions.Delta()
    @test pairwise(d, A; dims=1) == Matrix(I, size(A, 1), size(A, 1))
    @test pairwise(d, A, B; dims=1) == zeros(size(A, 1), size(B, 1))
    @test d(1, 2) == 0
    @test d(1, 1) == 1
    @test_throws DimensionMismatch d(rand(3), rand(4))

    # Evaluation as a reduction, as on the GPU
    for (a, b) in (([1, 2], [1, 2]), ([1, 2], [1, 3]), ([1, 2], [3, 2]))
        init = Distances.eval_start(d, a, b)
        op = (s, t) -> Distances.eval_reduce(d, s, t)
        @test reduce(op, Distances.eval_op.(Ref(d), a, b); init) === d(a, b)
    end
end
