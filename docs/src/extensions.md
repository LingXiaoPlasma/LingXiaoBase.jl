# Optional Extensions

`LingXiaoBase.jl` places heavy parallel, GPU, AMR, and unit libraries in `[weakdeps]` so core precompilation stays fast and dependency-light. Package extensions in `ext/` activate automatically when the corresponding trigger package is loaded.

| Extension | Trigger Package | Capabilities Provided |
|---|---|---|
| `LingXiaoBaseAMReXExt` | `AMReX` | `AbstractAMReXGrid` method forwarding, [`cell_volume`](@ref), [`inv_cell_volume`](@ref), [`total_spatial_cells`](@ref), [`register_refine_shape!`](@ref), [`update_cell_status!`](@ref), [`update_node_status!`](@ref), [`mark_refined_cells!`](@ref), [`mark_region_bits!`](@ref), [`sync_region_bits!`](@ref), [`amrex_mf_descriptor`](@ref), [`with_amrex_stream`](@ref), CPU [`parallel_for_cells!`](@ref) |
| `LingXiaoBaseAMReXKAExt` | `AMReX`, `KernelAbstractions`, `Adapt` | GPU [`parallel_for_cells!`](@ref) |
| `LingXiaoBaseCUDAExt` | `CUDA` | [`cuda_backend`](@ref), [`bind_local_gpu!`](@ref), CUDA [`device_workspace`](@ref), page-locked [`pinned_buffer`](@ref), asynchronous [`stage_to_host!`](@ref) / [`sync_backend`](@ref), [`device_kind`](@ref) |
| `LingXiaoBaseKAExt` | `KernelAbstractions` | Backend-generic [`device_workspace`](@ref), [`allocate_backend`](@ref), [`sync_backend`](@ref), [`device_kind`](@ref) |
| `LingXiaoBaseMPIExt` | `MPI` | `MPI.Comm` methods for [`local_comm_rank`](@ref), [`local_comm_size`](@ref), [`comm_split`](@ref), [`mpi_has_cuda`](@ref), [`global_reduce`](@ref), [`global_reduce!`](@ref), [`mpi_waitall!`](@ref), [`mpi_p2p_exchange!`](@ref) |
| `LingXiaoBaseUnitfulExt` | `Unitful` | `Unitful.Quantity` support in [`to_code`](@ref), [`to_physical`](@ref), [`MhdUnits`](@ref), [`PlanetaryMhdUnits`](@ref), [`PhysicalUnits`](@ref), and [`PlanetaryUnits`](@ref) |

## `AMReX` Extension (`LingXiaoBaseAMReXExt`)

Use when working with block-structured AMR solvers (`LingXiaoFluid.jl`, `LingXiaoPIC.jl`, `LingXiaoBoltzX.jl`, `LingXiaoHermite.jl`, `LingXiaoCoupling.jl`). Pure-Julia fixed-grid solvers (`LingXiaoLBM.jl`, `LingXiaoBoltz.jl`) do not need `AMReX`. Loading `AMReX` enables cell/node `Bit` mask management and geometry/allocation forwarding for any `AbstractAMReXGrid` subtype:

```julia
using AMReX
using LingXiaoBase

# Inside an initialized AMReX session with an AbstractAMReXGrid `g`:
v = cell_volume(g, 0)
mark_region_bits!(cell_status, geom, (SphereShape(1.0),); buffer_width = 0.25)
sync_region_bits!(dst_status, src_status, geom)
```

## `CUDA` & `KernelAbstractions` Extensions

Use when running solvers on GPUs; CPU-only simulations and unit tests work with no GPU dependency because workspace helpers default to host `Array`s. Loading `KernelAbstractions` or `CUDA` extends workspace allocation and host staging without changing solver call sites:

```julia
using CUDA
using LingXiaoBase

dev_id = bind_local_gpu!()
be = cuda_backend()
ws = device_workspace(be, Float32, 64, 64)
host_buf = pinned_buffer(be, Float32, 64, 64)
stage_to_host!(host_buf, ws)
```

## `MPI` Extension (`LingXiaoBaseMPIExt`)

Use for multi-rank cluster or multi-GPU runs; single-rank runs (`comm = nothing`) and in-process multi-rank unit tests (`SimulatedMPIComm`) do not require `MPI.jl`. Loading `MPI` enables real `MPI.Comm` collectives and GPU-aware point-to-point exchanges using the same API as `SimulatedMPIComm`:

```julia
using MPI
using LingXiaoBase

MPI.Init()
comm = MPI.COMM_WORLD
sum_val = global_reduce(1.0, +, comm)
```

## `Unitful` Extension (`LingXiaoBaseUnitfulExt`)

Use when constructing unit containers or converting values with explicit physical units (for example `1.0u"nT"` or `6371.0u"km"`); bare-scalar conversions using SI floats do not require `Unitful`. Loading `Unitful` enables dimensional `Unitful.Quantity` construction and round-trip conversions:

```jldoctest unitful_ext
julia> using LingXiaoBase, Unitful

julia> pic = PlanetaryUnits(6371.0u"km"; c = 1.0e4u"km/s");

julia> x_code = to_code(pic, :length, 12742.0u"km")
2.0

julia> to_physical(pic, :length, x_code, u"km")
12742.0 km
```
