# Generates the page about AD support from the list of known failures used by the tests.

using ADTypes: AutoEnzyme, AutoReverseDiff, AutoZygote

include(joinpath(@__DIR__, "..", "test", "known_ad_failures.jl"))

function ad_support_page(failures)
    io = IOBuffer()
    print(
        io,
        """
        # Automatic differentiation support

        For most kernels, the tests compare gradients of kernel evaluations and kernel matrices
        with finite differences. They are run with Enzyme (reverse mode), ForwardDiff, Mooncake,
        ReverseDiff and, on Julia versions before 1.12, Zygote.

        The table below lists all known failures in these tests. It is generated from the list
        used by the tests, which fail if a failure is missing or no longer occurs.

        | Kernel or transform | Backend | Julia | Affected | Problem | Issue |
        |:---|:---|:---|:---|:---|:---|
        """,
    )
    url = "https://github.com/JuliaGaussianProcesses/KernelFunctions.jl/issues"
    for f in sort(failures; by=f -> (f.kernel, string(nameof(f.backend))))
        backend = replace(string(nameof(f.backend)), r"^Auto" => "")
        julia = if f.fixed_in_julia === nothing
            "all"
        else
            "< $(f.fixed_in_julia.major).$(f.fixed_in_julia.minor)"
        end
        # The scenarios are prefixes of calls
        calls = join(("`$s, …)`" for s in f.scenarios), ", ")
        println(
            io,
            "| `$(f.kernel)` | $backend | $julia | $calls | $(f.reason) | [#$(f.issue)]($url/$(f.issue)) |",
        )
    end
    return String(take!(io))
end

write(joinpath(@__DIR__, "src", "ad_support.md"), ad_support_page(KNOWN_AD_FAILURES))
