module KernelFunctionsForwardDiffExt

using ForwardDiff: Dual, value
using KernelFunctions: KernelFunctions

# `iszero(::Dual)` is false if the partials are non-zero, which they are if ReverseDiff or
# Zygote broadcast a function with dual numbers. Nested dual numbers are excluded on purpose:
# ignoring their partials would silently yield incorrect second derivatives instead of `NaN`.
KernelFunctions._is_primal_zero(d::Dual{<:Any,<:AbstractFloat}) = iszero(value(d))

KernelFunctions._primal(d::Dual) = KernelFunctions._primal(value(d))

end
