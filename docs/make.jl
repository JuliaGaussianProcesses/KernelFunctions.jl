### Process examples
using Pkg
Pkg.add(Pkg.PackageSpec(; url="https://github.com/JuliaGaussianProcesses/JuliaGPsDocs.jl")) # While the package is unregistered, it's a workaround

using JuliaGPsDocs

using KernelFunctions
using PDMats, Kronecker  # we have to load all optional packages to generate the full API documentation

JuliaGPsDocs.generate_examples(KernelFunctions)

### Generate the page about AD support
include("ad_support.jl")

### Build documentation
using Documenter

const KroneckerExt = Base.get_extension(KernelFunctions, :KernelFunctionsKroneckerExt)
const PDMatsExt = Base.get_extension(KernelFunctions, :KernelFunctionsPDMatsExt)

# Doctest setup
# The package extensions are separate modules and hence need their own setup
for mod in (KernelFunctions, KroneckerExt, PDMatsExt)
    DocMeta.setdocmeta!(
        mod,
        :DocTestSetup,
        quote
            using KernelFunctions
        end;  # we have to load all packages used (implicitly) within jldoctest blocks in the API docstrings
        recursive=true,
    )
end

makedocs(;
    sitename="KernelFunctions.jl",
    format=Documenter.HTML(; size_threshold=10^6, size_threshold_warn=10^6),
    modules=[KernelFunctions, KroneckerExt, PDMatsExt],
    pages=[
        "Home" => "index.md",
        "userguide.md",
        "kernels.md",
        "transform.md",
        "metrics.md",
        "create_kernel.md",
        "Automatic differentiation" => "ad_support.md",
        "API" => "api.md",
        "Design" => "design.md",
        "Examples" => JuliaGPsDocs.find_generated_examples(KernelFunctions),
    ],
    checkdocs=:exports,
    doctestfilters=JuliaGPsDocs.DOCTEST_FILTERS,
)

deploydocs(; repo="github.com/JuliaGaussianProcesses/KernelFunctions.jl.git", push_preview=true)

# Remove JuliaGPsDocs (when running locally, we don't want to accidentally commit it)
Pkg.rm("JuliaGPsDocs")
