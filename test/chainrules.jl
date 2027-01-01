@testset "Chain Rules" begin
    rng = MersenneTwister(123456)
    x = rand(rng, 5)
    y = rand(rng, 5)
    r = rand(rng, 5)

    if _TEST_ZYGOTE
        dists = (
            Euclidean(),
            SqEuclidean(),
            KernelFunctions.DotProduct(),
            KernelFunctions.Delta(),
            KernelFunctions.Sinus(r),
        )
        scenarios = Scenario[]
        for d in dists
            name = string(nameof(typeof(d)))
            push!(scenarios, gradient_scenario(d, x, DI.Constant(y); name="$name w.r.t. x"))
            push!(
                scenarios,
                gradient_scenario(
                    (y, x) -> d(x, y), y, DI.Constant(x); name="$name w.r.t. y"
                ),
            )
        end
        test_gradients(scenarios, "Distances"; backends=[AutoZygote()])
    else
        @test_broken false  # Zygote not supported on Julia >= 1.12
    end
    @testset "rrules for $V" for (V, dims) in ((ColVecs, 2), (RowVecs, 1))
        X = rand(rng, 2, 3)
        Ȳ = rand(rng, 2, 3)
        _, pullback = ChainRulesCore.rrule(V, X)

        @test pullback(Tangent{V}(; X=Ȳ)) == (NoTangent(), Ȳ)
        @test pullback(ZeroTangent()) == (NoTangent(), ZeroTangent())

        # Cotangents of the individual vectors
        ȳ = Any[collect(c) for c in eachslice(Ȳ; dims)]
        @test pullback(ȳ) == (NoTangent(), Ȳ)
        @test pullback(@thunk(ȳ)) == (NoTangent(), Ȳ)
        ȳ[1] = ZeroTangent()
        selectdim(Ȳ, dims, 1) .= 0
        @test pullback(ȳ) == (NoTangent(), Ȳ)
    end
    @testset "rrules for Sinus(r=$r)" for r in (rand(3),)
        dist = KernelFunctions.Sinus(r)
        @testset "$type" for type in (Vector, SVector{3})
            test_rrule(dist, type(rand(3)), type(rand(3)))
        end
        @testset "$type1, $type2" for type1 in (Matrix, SMatrix{3,2}),
            type2 in (Matrix, SMatrix{3,4})

            test_rrule(Distances.pairwise, dist, type1(rand(3, 2)); fkwargs=(dims=2,))
            test_rrule(
                Distances.pairwise,
                dist,
                type1(rand(3, 2)),
                type2(rand(3, 4));
                fkwargs=(dims=2,),
            )
            test_rrule(Distances.colwise, dist, type1(rand(3, 2)), type1(rand(3, 2)))
        end
    end
end
