using Documenter
using DocumenterVitepress
using LingXiaoBase

DocMeta.setdocmeta!(
    LingXiaoBase,
    :DocTestSetup,
    :(using LingXiaoBase, StaticArrays, Unitful);
    recursive = true,
)

makedocs(;
    modules = [LingXiaoBase, LingXiaoBase.Bit],
    authors = "Hongyang Zhou <hyzhou@umich.edu> and contributors",
    repo = Remotes.GitHub("LingXiaoPlasma", "LingXiaoBase.jl"),
    sitename = "LingXiaoBase.jl",
    format = DocumenterVitepress.MarkdownVitepress(;
        repo = "github.com/LingXiaoPlasma/LingXiaoBase.jl",
        devbranch = "main",
        devurl = "dev",
        build_vitepress = get(ENV, "BUILD_VITEPRESS", "true") == "true",
    ),
    pages = [
        "Home" => "index.md",
        "Manual" => [
            "Getting Started" => "getting_started.md",
            "Interfaces, Bitmasks & Geometry" => "interfaces_geometry.md",
            "Units, Execution & Parallelism" => "units_execution.md",
            "GLL Basis & Benchmarks" => "basis_benchmarks.md",
            "Optional Extensions" => "extensions.md",
        ],
        "API Reference" => "api.md",
    ],
    checkdocs = :exports,
    warnonly = false,
)

DocumenterVitepress.deploydocs(;
    repo = "github.com/LingXiaoPlasma/LingXiaoBase.jl",
    target = joinpath(@__DIR__, "build"),
    branch = "gh-pages",
    devbranch = "main",
    push_preview = true,
)
