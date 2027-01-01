# Generates the page about AD support from the results recorded by the test suite, see
# `write_ad_results` in test/test_utils.jl.

const AD_ISSUES_URL = "https://github.com/JuliaGaussianProcesses/KernelFunctions.jl/issues"

const AD_SUPPORT_INTRO = """
# Automatic differentiation support

This page is generated from the results of the test suite. For every kernel, gradients of
kernel evaluations and kernel matrices with respect to the inputs and, for some kernels, the
hyperparameters are compared with finite differences. Kernels that are not listed are not
tested with AD.
"""

function read_ad_results(dir)
    rows = NamedTuple[]
    isdir(dir) || return rows
    for (root, _, files) in walkdir(dir), file in filter(endswith(".tsv"), files)
        for line in Iterators.drop(eachline(joinpath(root, file)), 1)
            julia, kernel, backend, scenario, status, reason, issue = split(line, '\t')
            push!(rows, (; julia, kernel, backend, scenario, status, reason, issue))
        end
    end
    return unique(rows)
end

function _ad_cell(rows)
    isempty(rows) && return "–"
    failures = filter(r -> r.status != "ok", rows)
    isempty(failures) && return "✅"
    symbol = length(failures) == length(rows) ? "❌" : "⚠️"
    versions = sort(unique(r.julia for r in rows); by=VersionNumber)
    failing = filter(v -> any(r -> r.julia == v, failures), versions)
    return failing == versions ? symbol : "$symbol (Julia $(join(failing, ", ")))"
end

function ad_support_page(rows)
    io = IOBuffer()
    println(io, AD_SUPPORT_INTRO)
    if isempty(rows)
        println(
            io, "!!! note\n    No test results were available when this page was built."
        )
        return String(take!(io))
    end

    versions = sort(unique(r.julia for r in rows); by=VersionNumber)
    backends = sort(unique(r.backend for r in rows))
    println(io, "Tested Julia versions: ", join(versions, ", "), ".\n")
    for backend in backends
        tested = filter(v -> any(r -> r.backend == backend && r.julia == v, rows), versions)
        tested == versions ||
            println(io, "$backend is only tested on Julia $(join(tested, ", ")).\n")
    end
    println(io, "✅ all tests pass, ⚠️ some tests fail, ❌ all tests fail, – not tested\n")

    println(io, "| Kernel or transform | ", join(backends, " | "), " |")
    println(io, "|:---", "|:---:"^length(backends), "|")
    for kernel in sort(unique(r.kernel for r in rows))
        cells = map(backends) do backend
            return _ad_cell(filter(r -> r.kernel == kernel && r.backend == backend, rows))
        end
        println(io, "| `", kernel, "` | ", join(cells, " | "), " |")
    end

    failures = filter(r -> r.status != "ok", rows)
    isempty(failures) && return String(take!(io))
    println(io, "\n## Current failures\n")
    println(
        io,
        "| Kernel or transform | Backend | Julia | Problem | Failing tests | Reason | Issue |",
    )
    println(io, "|:---|:---|:---|:---|:---|:---|:---|")
    key(r) = (r.kernel, r.backend, r.status, r.reason, r.issue)
    for k in sort(unique(map(key, failures)))
        group = filter(r -> key(r) == k, failures)
        julia = join(sort(unique(r.julia for r in group); by=VersionNumber), ", ")
        scenarios = join(("`$s`" for s in sort(unique(r.scenario for r in group))), ", ")
        kernel, backend, status, reason, issue = k
        problem = status == "wrong" ? "**incorrect gradient**" : "error"
        reason = isempty(reason) ? "unknown" : reason
        link = isempty(issue) ? "–" : "[#$issue]($AD_ISSUES_URL/$issue)"
        println(
            io,
            "| `$kernel` | $backend | $julia | $problem | $scenarios | $reason | $link |",
        )
    end
    return String(take!(io))
end

function generate_ad_support(; results=joinpath(@__DIR__, "ad_results"))
    page = ad_support_page(read_ad_results(results))
    return write(joinpath(@__DIR__, "src", "ad_support.md"), page)
end
