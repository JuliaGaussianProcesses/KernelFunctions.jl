# Generates the page about AD support from the lists used by the tests.

using ADTypes: AutoEnzyme, AutoForwardDiff, AutoMooncake, AutoReverseDiff, AutoZygote
using InteractiveUtils: subtypes
using KernelFunctions: KernelFunctions, Kernel, Transform

include(joinpath(@__DIR__, "..", "test", "ad_support.jl"))

const AD_BACKENDS = [AutoEnzyme, AutoForwardDiff, AutoMooncake, AutoReverseDiff, AutoZygote]

backend_title(backend) = replace(string(nameof(backend)), r"^Auto" => "")

function issue_link(issue)
    return "[#$issue](https://github.com/JuliaGaussianProcesses/KernelFunctions.jl/issues/$issue)"
end

function julia_versions(failure)
    v = failure.fixed_in_julia
    return v === nothing ? "all" : "< $(v.major).$(v.minor)"
end

"""Names of all concrete subtypes of `T` defined in KernelFunctions."""
function concrete_names(T)
    isabstracttype(T) &&
        return sort!(mapreduce(concrete_names, vcat, subtypes(T); init=String[]))
    return parentmodule(T) === KernelFunctions ? [string(nameof(T))] : String[]
end

# Link to the docstring of a kernel or transform, whose name may be followed by a remark in
# parentheses. The docstring has to be included in the documentation.
function name_link(name)
    type, remark... = split(name, ' '; limit=2)
    return join(["[`$type`](@ref KernelFunctions.$type)"; remark], " ")
end

function support_cell(name, backend)
    name in AD_TESTED || return "–"
    failures = filter(f -> f.kernel == name && f.backend === backend, KNOWN_AD_FAILURES)
    isempty(failures) && return "✅"
    return "⚠️ " * join((issue_link(f.issue) for f in failures), ", ")
end

function print_support_table(io, title, names)
    println(io, "| $title | ", join(map(backend_title, AD_BACKENDS), " | "), " |")
    println(io, "|:---", "|:---:"^length(AD_BACKENDS), "|")
    for name in names
        cells = [support_cell(name, backend) for backend in AD_BACKENDS]
        println(io, "| $(name_link(name)) | ", join(cells, " | "), " |")
    end
    return println(io)
end

function print_failures_table(io)
    println(io, "| Kernel or transform | Backend | Julia | Affected | Problem | Issue |")
    println(io, "|:---|:---|:---|:---|:---|:---|")
    for f in sort(KNOWN_AD_FAILURES; by=f -> (f.kernel, backend_title(f.backend)))
        # The scenarios are prefixes of calls
        calls = join(("`$s, …)`" for s in f.scenarios), ", ")
        cells = (
            name_link(f.kernel),
            backend_title(f.backend),
            julia_versions(f),
            calls,
            f.reason,
            issue_link(f.issue),
        )
        println(io, "| ", join(cells, " | "), " |")
    end
    return nothing
end

open(joinpath(@__DIR__, "src", "ad_support.md"), "w") do io
    println(
        io,
        """
        # Automatic differentiation support

        The tests compare gradients of kernel evaluations and kernel matrices with finite
        differences. This page is generated from the lists of tested kernels and known failures
        that are used by the tests. Enzyme is tested in reverse mode, and Zygote only on Julia
        versions before 1.12.

        ✅ tests pass, ⚠️ some tests fail, see [Known failures](@ref), – not tested

        ## Kernels
        """,
    )
    # `TransformedKernel`s are covered by the table of transforms
    kernels = filter(!=("TransformedKernel"), concrete_names(Kernel))
    print_support_table(io, "Kernel", kernels)
    println(io, "## Transforms\n")
    print_support_table(io, "Transform", concrete_names(Transform))
    println(io, "## Known failures\n")
    return print_failures_table(io)
end
