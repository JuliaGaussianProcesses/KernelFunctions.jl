# Known AD failures. Also shown in the documentation, see docs/ad_support.jl.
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
        kernel="MaternKernel",
        backend=AutoEnzyme,
        scenarios=["kernelmatrix(k, A", "kernelmatrix_diag(k, A, B"],
        fixed_in_julia=nothing,
        reason="no derivative of `besselk` w.r.t. its order, which is not detected as constant",
        issue=630,
    ),
    (;
        kernel="FBMKernel",
        backend=AutoEnzyme,
        scenarios=["kernelmatrix_diag(k, A, B"],
        fixed_in_julia=v"1.11",
        reason="**incorrect gradients** without an error",
        issue=629,
    ),
    (;
        kernel="RationalKernel",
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
