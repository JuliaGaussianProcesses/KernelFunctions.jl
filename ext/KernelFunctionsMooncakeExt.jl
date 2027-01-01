module KernelFunctionsMooncakeExt

using KernelFunctions: KernelFunctions
using Mooncake: Mooncake

# Mooncake can't differentiate the tasks that Tullio spawns for large inputs. Without Tullio,
# metrics are evaluated with Distances.jl.
Mooncake.@mooncake_overlay KernelFunctions.tullio_enabled() = false

end
