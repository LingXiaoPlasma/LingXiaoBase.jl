# Units, Execution & Parallelism

## Plasma Unit Normalization Systems

`LingXiaoBase` provides unified plasma unit and normalization containers built on exact CODATA 2018 scalar constants:

| Type | Normalization Convention |
|---|---|
| [`NormalizedUnits`](@ref) | Dimensionless code units (identity conversion for bare scalars) |
| [`HybridUnits`](@ref) | Alfvénic / ion-inertial (`v_A = 1`, `Omega_ci = 1`, `d_i = 1`) |
| [`HermiteUnits`](@ref) | Koshkarov electron-inertial (`d_e = 1`, `omega_pe = 1`, `c = 1`, `m_e = 1`) |
| [`MhdUnits`](@ref) / [`PlanetaryMhdUnits`](@ref) | Magnetohydrodynamic scaling from `(L0, rho0, U0)` |
| [`PhysicalUnits`](@ref) (`PICUnits`, `PlanetaryUnits`) | FLEKS normalized CGS-Gaussian (`c = 1`, proton `q/m = 1`; requires `Unitful` inputs) |

All unit systems share [`unit_scale`](@ref), [`convert_units`](@ref), [`to_code`](@ref), [`to_physical`](@ref), and [`code_speed_of_light`](@ref) over the canonical quantity symbols in [`QUANTITY_KINDS`](@ref):

```jldoctest units_convert
julia> using LingXiaoBase

julia> mhd = PlanetaryMhdUnits(; R_planet = 6.371e6, n_ref = 5.0e6, U_ref = 4.0e5);

julia> hyb = HybridUnits(; B0 = mhd.B0, n0 = mhd.n0);

julia> convert_units(1.0, mhd, hyb, :velocity) ≈ 1.0
true

julia> to_code(hyb, :velocity, 8.0e5) ≈ 2.0
true

julia> to_physical(hyb, :velocity, 2.0) ≈ 8.0e5
true
```

When `Unitful` is loaded, `LingXiaoBaseUnitfulExt` enables `Unitful.Quantity` inputs to [`to_code`](@ref), [`MhdUnits`](@ref), and [`PhysicalUnits`](@ref), and returns `Unitful.Quantity` values from [`to_physical`](@ref).

[`IonSpecies`](@ref) provides minimal shared species metadata (`name`, `mass`, `charge`, `density_fraction`).

## CPU Execution, Timing & Backend Staging

`LingXiaoBase` exports lightweight performance primitives that preserve zero heap allocations on CPU hot loops:

- [`@optional_timeit`](@ref): Profiles a block into a `TimerOutput` when non-`nothing`, or compiles away with zero overhead when `nothing`.
- [`@_cpu_batch`](@ref): Runs a host loop via `Polyester.@batch`, guarding against nested deadlocks with `_IN_CPU_BATCH` and falling back cleanly when single-threaded or nested.
- [`@_fast_bcast!`](@ref): Zero-allocation threaded broadcast on host strided arrays (`FastBroadcast.@..`), falling back to `@.` on GPU or non-strided arrays.
- [`@_fma`](@ref): Rewrites `a * b + c` to hardware `Base.fma` for IEEE floats (`Base.muladd` otherwise).
- [`_host_array`](@ref): Returns host `Array`s without copying or materializes device arrays to the host.

Backend workspace helpers ([`device_workspace`](@ref), [`allocate_backend`](@ref), [`pinned_buffer`](@ref), [`stage_to_host!`](@ref), [`sync_array_stream!`](@ref), [`sync_backend`](@ref), [`device_kind`](@ref), [`cuda_backend`](@ref), [`bind_local_gpu!`](@ref)) default cleanly to host `Array`s on `nothing` and are extended by `LingXiaoBaseKAExt` and `LingXiaoBaseCUDAExt`.

```jldoctest exec_macros
julia> using LingXiaoBase

julia> dst = zeros(4); a = Float64[1, 2, 3, 4]; b = Float64[0.5, 0.5, 0.5, 0.5];

julia> @_fast_bcast!(dst, dst .= a .+ 2.0 .* b);

julia> dst
4-element Vector{Float64}:
 2.0
 3.0
 4.0
 5.0

julia> @_fma 2.0 * 3.0 + 1.0
7.0
```

## Generic MPI & `SimulatedMPIComm`

Solver code written against [`comm_rank`](@ref), [`comm_size`](@ref), [`local_comm_rank`](@ref), [`local_comm_size`](@ref), [`comm_split`](@ref), [`mpi_has_cuda`](@ref), [`mpi_barrier`](@ref), [`global_reduce`](@ref), [`global_reduce!`](@ref), [`mpi_p2p_exchange!`](@ref), [`mpi_waitall!`](@ref), and [`compute_process_dims`](@ref) runs identically in three modes:

1. **Serial (`comm = nothing`)**: Zero-overhead local fallbacks (`rank = 0`, `size = 1`).
2. **In-process multi-rank tests (`SimulatedMPIComm`)**: [`make_simulated_comms`](@ref) and [`run_simulated_ranks`](@ref) execute multiple ranks concurrently over [`SimulatedCluster`](@ref) channels inside `Pkg.test()` without `mpiexec`.
3. **Production MPI (`MPI.Comm`)**: Enabled automatically when `using MPI` loads `LingXiaoBaseMPIExt`.

```jldoctest sim_mpi
julia> using LingXiaoBase

julia> compute_process_dims(6, 2, (64, 64))
(3, 2)

julia> comms = make_simulated_comms(4);

julia> totals = run_simulated_ranks(comms) do comm
           global_reduce(comm_rank(comm) + 1, +, comm)
       end
4-element Vector{Int64}:
 10
 10
 10
 10
```
