# Units, Execution & Parallelism

## Plasma Unit Normalization Systems

Plasma models span vastly different characteristic scales: MHD evolves on macroscopic planetary or Alfvén scales, hybrid-Vlasov resolves ion skin depths ($d_i$), and full-kinetic Vlasov–Maxwell or PIC resolves electron skin depths ($d_e$) and light waves ($c$). Solving every equation in raw SI units would be poorly conditioned; solving everything in one fixed normalization would force either fluid or kinetic solvers to carry extreme constants.

`LingXiaoBase` therefore provides unified plasma unit and normalization containers built on exact CODATA 2018 scalar constants:

| Type | Normalization Convention | Typical Solvers / Use Case |
|---|---|---|
| [`NormalizedUnits`](@ref) | Dimensionless code units (identity conversion for bare scalars) | Unit tests and scale-free idealized problems |
| [`HybridUnits`](@ref) | Alfvénic / ion-inertial (`v_A = 1`, `Omega_ci = 1`, `d_i = 1`) | Ion-scale hybrid-kinetic / Hall solvers (`LingXiaoBoltz.jl`, `LingXiaoBoltzX.jl`) |
| [`HermiteUnits`](@ref) | Electron-inertial (`d_e = 1`, `omega_pe = 1`, `c = 1`, `m_e = 1`) | Electron-scale full-kinetic Vlasov–Maxwell (`LingXiaoHermite.jl`) |
| [`MhdUnits`](@ref) / [`PlanetaryMhdUnits`](@ref) | Magnetohydrodynamic scaling from `(L0, rho0, U0)` | Macroscopic fluid and planetary MHD (`LingXiaoFluid.jl`, `LingXiaoLBM.jl`) |
| [`PhysicalUnits`](@ref) (`PICUnits`, `PlanetaryUnits`) | FLEKS normalized CGS-Gaussian (`c = 1`, proton `q/m = 1`; built from `Unitful` inputs or an `MhdUnits`) | CGS-Gaussian PIC runs (`LingXiaoPIC.jl`) |

Use [`to_code`](@ref) and [`to_physical`](@ref) at simulation boundaries (converting physical initial conditions or observational diagnostics to and from solver units), and use [`convert_units`](@ref) when coupling solvers with different native normalizations in `LingXiaoCoupling.jl` or comparing models in `LingXiaoBenchmarks.jl`. All unit systems share [`unit_scale`](@ref), [`convert_units`](@ref), [`to_code`](@ref), [`to_physical`](@ref), and [`code_speed_of_light`](@ref) over the canonical quantity symbols in [`QUANTITY_KINDS`](@ref):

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

Time-stepping loops in plasma solvers run millions of tight cell and velocity-node updates where heap allocations or nested-thread deadlocks quickly dominate runtime. `LingXiaoBase` centralizes tested, zero-allocation wrappers so solvers avoid duplicating threading guards and backend-specific staging logic:

- [`@optional_timeit`](@ref): Use around solver phases so profiling records into a `TimerOutput` when enabled and compiles away with zero overhead when `timer = nothing`.
- [`@_cpu_batch`](@ref): Use instead of `Threads.@threads` on tight host loops (LBM collision/streaming, DG fluxes, Hermite updates); it uses `Polyester.@batch`, guards against nested deadlocks with `_IN_CPU_BATCH`, and falls back cleanly when single-threaded or nested.
- [`@_fast_bcast!`](@ref): Use for zero-allocation multi-threaded host array updates (`FastBroadcast.@..`) that automatically fall back to `@.` on GPU or non-strided arrays.
- [`@_fma`](@ref): Use in inner stencil and flux arithmetic to emit hardware `Base.fma` for IEEE floats (`Base.muladd` otherwise).
- [`_host_array`](@ref): Returns host `Array`s without copying or materializes device arrays to the host for CPU-only diagnostics.

Use the backend workspace helpers ([`device_workspace`](@ref), [`allocate_backend`](@ref), [`pinned_buffer`](@ref), [`stage_to_host!`](@ref), [`sync_array_stream!`](@ref), [`sync_backend`](@ref), [`device_kind`](@ref), [`cuda_backend`](@ref), [`bind_local_gpu!`](@ref)) whenever a solver allocates scratch buffers or transfers GPU data to host memory (for disk I/O, spectral diagnostics, or non-GPU-aware MPI). They default to plain host `Array`s when the backend is `nothing` and are extended by `LingXiaoBaseKAExt` and `LingXiaoBaseCUDAExt`, keeping solver code free of `CUDA`-specific branches.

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

Distributed halo exchanges and global conservation reductions are error-prone to test if they only run under `mpiexec`, yet production runs require real `MPI.Comm` collectives and GPU-aware transfers. By writing distributed solver code against [`comm_rank`](@ref), [`comm_size`](@ref), [`local_comm_rank`](@ref), [`local_comm_size`](@ref), [`comm_split`](@ref), [`mpi_has_cuda`](@ref), [`mpi_barrier`](@ref), [`global_reduce`](@ref), [`global_reduce!`](@ref), [`mpi_p2p_exchange!`](@ref), [`mpi_waitall!`](@ref), and [`compute_process_dims`](@ref), the same code executes in three modes:

1. **Serial (`comm = nothing`)**: Use for single-process runs and quick local debugging with zero MPI overhead (`rank = 0`, `size = 1`).
2. **In-process multi-rank tests (`SimulatedMPIComm`)**: Use [`make_simulated_comms`](@ref) and [`run_simulated_ranks`](@ref) inside `Pkg.test()` to catch halo, reduction, and rank-mismatch bugs deterministically without launching `mpiexec`.
3. **Production MPI (`MPI.Comm`)**: Automatically active when `using MPI` loads `LingXiaoBaseMPIExt` for cluster and multi-GPU runs.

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
