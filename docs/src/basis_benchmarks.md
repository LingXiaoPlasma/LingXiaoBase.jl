# GLL Basis & Benchmarks

## Nodal GLL Spectral-Element Basis & 2:1 AMR Mortars

The suite's high-order discontinuous Galerkin solvers (`LingXiaoBoltz.jl`, `LingXiaoBoltzX.jl`, and `LingXiaoHermite.jl`) all use nodal Gauss-Lobatto-Legendre (GLL) tensor-product elements. Placing quadrature nodes at element endpoints gives a diagonal (lumped) mass matrix, eliminates separate volume-to-face interpolation, and lets 2D/3D operators apply 1D matrices along each axis. Sharing cached `isbits` basis and mortar structs in `LingXiaoBase` avoids duplicating polynomial setup across solvers and lets operators pass directly into CPU and GPU kernels with zero heap allocations.

Use [`GLLBasis`](@ref) inside element-local volume/surface kernels (strong and weak derivatives, quadrature, and modal filtering), and use [`GLLMortar`](@ref) whenever an AMR solver (`LingXiaoBoltzX.jl`, `LingXiaoHermite.jl`) exchanges traces and fluxes across 2:1 coarse–fine level interfaces:

- [`GLLBasis`](@ref) (`GLLBasis4` alias for `P = 4`) stores reference nodes `ξ`, quadrature weights `w`, inverse weights `w_inv`, strong differentiation `D`, weak differentiation `D_weak`, antiderivative `M_int`, and highest-degree mode `modal_hi`.
- [`gll_basis`](@ref), [`gll_basis4`](@ref), [`gll_basis_nodes`](@ref), [`gll_basis_degree`](@ref), and [`gll_nodes_weights`](@ref) construct or look up cached `isbits` bases (`P ∈ 1:8` in `Float64` and `Float32` return cached singletons with `0 B` heap allocations).
- [`GLLMortar`](@ref) / [`gll_mortar`](@ref) provide 2:1 AMR Lagrange prolongation (`P_left`, `P_right`) and conservative $L^2$ restriction (`R_left`, `R_right`) matrices satisfying $R_{\text{left}} P_{\text{left}} + R_{\text{right}} P_{\text{right}} = I$.
- Tensor-product helpers [`node_index_1d`](@ref), [`node_index_2d`](@ref), [`node_index_3d`](@ref), [`cell_node_coord`](@ref), and [`spatial_node_weights`](@ref) support 1D/2D/3D nodal indexing and quadrature.

```jldoctest gll_basis_demo
julia> using LingXiaoBase, LinearAlgebra

julia> b = gll_basis(Val(4), Float64);

julia> sum(b.w) ≈ 2.0
true

julia> m = gll_mortar(b);

julia> isapprox(m.R_left * m.P_left + m.R_right * m.P_right, I; atol = 1e-13)
true

julia> sum(spatial_node_weights(b, Val(2); normalize = true)) ≈ 1.0
true
```

## PDE Model Tiers & Cross-Model Benchmarks

Validating fluid, hybrid-kinetic, full-kinetic, and coupled solvers against one another—from Ideal MHD up to Vlasov–Maxwell—requires exact agreement on initial conditions, unit scalings, physical model assumptions, and output formats. Putting these definitions in `LingXiaoBase` prevents each solver or benchmark script from drifting into subtly different problem setups.

Use each component as follows:

- **Model Tiers** ([`AbstractModelTier`](@ref), [`ModelCapabilities`](@ref), [`model_capabilities`](@ref), [`tier_from_symbol`](@ref), [`tier_symbol`](@ref)): Declare what physics a solver models (`IdealMHDTier`, `HallMHDTier`, `AnisoMHDTier`, `MultiFluid5MTier`, `MultiFluid6MTier`, `MultiFluid10MTier`, `HybridKineticTier`, `FullKineticTier`, `CoupledTier`) so benchmark harnesses know which physical invariants and wave branches apply.
- **Benchmark Specs** ([`AbstractBenchmarkSpec`](@ref), [`benchmark_spec`](@ref), [`spec_to_dict`](@ref), [`spec_from_dict`](@ref)): Standard descriptors ([`CircularAlfvenSpec`](@ref), [`WhistlerWaveSpec`](@ref), [`IawLandauSpec`](@ref), [`PcaiSpec`](@ref), [`BrioWuShockSpec`](@ref), [`GemReconnectionSpec`](@ref), [`ScaledMagnetosphere2DSpec`](@ref), [`OrszagTang2DSpec`](@ref), [`LandauDamping1DSpec`](@ref), [`TwoStream1DSpec`](@ref), [`LunarWake2DSpec`](@ref)) with `:smoke` profiles for fast CI regression checks and `:physics` profiles for full validation.
- **Deterministic Scale & IC Helpers** ([`solver_scales`](@ref), [`thermal_speed_code`](@ref), [`shielded_line_dipole_delta_B`](@ref), [`magnetosphere_sw_taper`](@ref), [`harris_sheet_equilibrium`](@ref), [`orszag_tang_ic`](@ref), [`lunar_wake_ic`](@ref)): Convert canonical benchmark parameters into each solver's native code units and generate identical initial fields.
- **Disk I/O** ([`BenchmarkResult`](@ref), [`write_benchmark_result`](@ref), [`read_benchmark_result`](@ref), [`import_legacy_magnetosphere_snapshot`](@ref)): Write and reload solver-agnostic coordinates, fields, and scalar metrics for cross-model comparison.

```jldoctest benchmark_demo
julia> using LingXiaoBase

julia> spec = benchmark_spec(:orszag_tang_2d; profile = :smoke);

julia> (spec_case_id(spec), spec.profile)
(:orszag_tang_2d, :smoke)

julia> caps = model_capabilities(HallMHDTier());

julia> (caps.has_hall, caps.has_ion_kinetics)
(true, false)

julia> res = BenchmarkResult(;
           case_id = :orszag_tang_2d,
           profile = :smoke,
           solver = "DemoSolver",
           model = "HallMHD",
           tier = :HallMHDTier,
           coords = Dict("x" => [0.0, 1.0]),
           fields = Dict{String, Array{Float64}}("rho" => [1.0, 1.0]),
           metrics = Dict("energy" => 0.5),
       );

julia> mktempdir() do dir
           write_benchmark_result(dir, res)
           loaded = read_benchmark_result(dir)
           (loaded.case_id, loaded.tier, loaded.metrics["energy"])
       end
(:orszag_tang_2d, :HallMHDTier, 0.5)
```
