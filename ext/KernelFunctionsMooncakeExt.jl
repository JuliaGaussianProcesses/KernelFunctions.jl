module KernelFunctionsMooncakeExt

using KernelFunctions: KernelFunctions, DistancesBackend
using KernelFunctions.Distances: PreMetric
using Mooncake: Mooncake

# Mooncake can't differentiate the tasks that Tullio spawns for large inputs
Mooncake.@mooncake_overlay function KernelFunctions.pairwise_backend(
    ::PreMetric, ::AbstractMatrix, ::AbstractMatrix...
)
    return DistancesBackend()
end

end
