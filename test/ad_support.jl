# Tested AD support. Also shown in the documentation, see docs/ad_support.jl.

# Names (see `ad_name`) of all kernels and transforms whose gradients are tested with
# `test_ADs`, which errors if a kernel is missing here.
const AD_TESTED = [
    "ARDTransform",
    "ChainTransform",
    "ConstantKernel",
    "CosineKernel",
    "ExponentialKernel",
    "ExponentiatedKernel",
    "FBMKernel",
    "FunctionTransform",
    "GammaExponentialKernel",
    "GammaRationalKernel",
    "GibbsKernel",
    "IdentityTransform",
    "IndependentMOKernel",
    "IntrinsicCoregionMOKernel",
    "KernelProduct",
    "KernelSum",
    "KernelTensorProduct",
    "LatentFactorMOKernel",
    "LinearKernel",
    "LinearMixingModelKernel",
    "LinearTransform",
    "Matern32Kernel",
    "Matern52Kernel",
    "Matern72Kernel",
    "MaternKernel",
    "NeuralKernelNetwork",
    "NeuralNetworkKernel",
    "NormalizedKernel",
    "PeriodicKernel",
    "PeriodicTransform",
    "PiecewisePolynomialKernel",
    "PolynomialKernel",
    "RationalKernel",
    "RationalQuadraticKernel",
    "ScaleTransform",
    "ScaledKernel",
    "SelectTransform",
    "SqExponentialKernel",
    "WhiteKernel",
    "WienerKernel",
    "ZeroKernel",
]

# Known AD failures.
#
# Every matching scenario is still run, but as `@test_broken`: the tests error once it
# unexpectedly passes, and its entry has to be removed. Entries consist of
#   - kernel: name of the kernel (or of its transform, see `ad_name`)
#   - backend: ADTypes type of the AD backend
#   - scenarios: prefixes of the names of the failing scenarios
#   - fixed_in_julia: first Julia version that is not affected, or `nothing`
#   - reason: short explanation
#   - issue: number of the GitHub issue
const KNOWN_AD_FAILURES = [
    (;
        kernel="FBMKernel",
        backend=AutoEnzyme,
        scenarios=["kernelmatrix_diag(k, A, B"],
        fixed_in_julia=v"1.11",
        reason="**incorrect gradients** without an error",
        issue=629,
    ),
    (;
        kernel="IntrinsicCoregionMOKernel",
        backend=AutoEnzyme,
        scenarios=["kernelmatrix(k(params)", "kernelmatrix_diag(k(params)"],
        fixed_in_julia=nothing,
        reason="no derivative of `eigmin`, which is used to check `B`",
        issue=116,
    ),
    (;
        kernel="IntrinsicCoregionMOKernel",
        backend=AutoMooncake,
        scenarios=["kernelmatrix(k(params)", "kernelmatrix_diag(k(params)"],
        fixed_in_julia=nothing,
        reason="no derivative of `eigmin`, which is used to check `B`",
        issue=116,
    ),
    (;
        kernel="RationalQuadraticKernel",
        backend=AutoEnzyme,
        scenarios=["kernelmatrix_diag(k, A, B"],
        fixed_in_julia=v"1.11",
        reason="**incorrect gradients** without an error",
        issue=629,
    ),
    (;
        kernel="SelectTransform (AxisArray)",
        backend=AutoEnzyme,
        scenarios=["kernelmatrix(k, A"],
        fixed_in_julia=v"1.11",
        reason="reductions over `AxisArray`s do not compile",
        issue=631,
    ),
    (;
        kernel="SelectTransform (AxisArray)",
        backend=AutoReverseDiff,
        scenarios=["kernelmatrix(k, A"],
        fixed_in_julia=nothing,
        reason="pullbacks index into plain arrays with `Symbol`s",
        issue=526,
    ),
    (;
        kernel="SelectTransform (AxisArray)",
        backend=AutoZygote,
        scenarios=["kernelmatrix(k, A"],
        fixed_in_julia=nothing,
        reason="pullbacks index into plain arrays with `Symbol`s",
        issue=526,
    ),
]
