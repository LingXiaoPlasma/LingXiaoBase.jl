# Getting Started

## Purpose & Architecture

`LingXiaoBase.jl` provides the shared, solver-independent foundation for the **LingXiaoPlasma** suite (fluid/MHD, Lattice Boltzmann, Vlasov-DG, Hermite-DG, PIC, I/O, and coupled multi-physics drivers). By keeping all solver implementations out of its dependencies, `LingXiaoBase.jl` gives downstream packages a stable contract for:

- **Solver lifecycle and traits**: Re-exported `CommonSolve` verbs (`init`, `solve`, `solve!`, `step!`), abstract simulation/problem/grid/coupling supertypes, `TimerOutputs` integration, and callback hooks.
- **Canonical state masks**: Shared `Bit` positions (`Int32`) and bitflags (`UInt32`) so AMReX, DG, and lattice solvers agree on boundary, owner, refined, body, and active-kinetic cells.
- **Geometry & units**: Allocation-free `isbits` signed-distance shapes, BVH-accelerated triangle meshes, and consistent plasma unit normalizations (`MhdUnits`, `HybridUnits`, `HermiteUnits`, `PhysicalUnits`, `NormalizedUnits`).
- **Execution, GPU, and MPI**: Thread-safe host macros (`@_cpu_batch`, `@_fast_bcast!`, `@_fma`, `@optional_timeit`), backend buffer staging, generic MPI primitives, and an in-process `SimulatedMPIComm` harness for multi-rank testing.
- **Spectral-element & benchmark infrastructure**: Cached nodal GLL basis/mortar operators (`GLLBasis`, `GLLMortar`), PDE model tiers, canonical benchmark specifications, and `BenchmarkResult` disk I/O.

Optional heavy frameworks (`AMReX`, `CUDA`, `KernelAbstractions`, `MPI`, `Unitful`) are declared under `[weakdeps]` and activate automatically via Julia package extensions in `ext/`.

### When to Use Each Component

| Component | Why solvers need it | Primary users |
|---|---|---|
| Simulation & solver interfaces | Provides one lifecycle (`init`, `step!`, `solve!`) and shared accessors across incompatible solver state layouts | All solvers, `LingXiaoCoupling.jl`, `LingXiaoIO.jl`, `LingXiaoBenchmarks.jl` |
| `Bit` status masks | Packs overlapping cell/node roles (owned, refined, solid, boundary, kinetic-active) into single-instruction checks | `LingXiaoFluid.jl`, `LingXiaoPIC.jl`, `LingXiaoBoltzX.jl`, `LingXiaoHermite.jl`, `LingXiaoLBM.jl`, `LingXiaoBoltz.jl`, `LingXiaoCoupling.jl` |
| Signed-distance geometry | Represents embedded obstacles, AMR refinement zones, and kinetic active regions without mesh-format lock-in | `LingXiaoFluid.jl`, `LingXiaoLBM.jl`, `LingXiaoBoltz.jl`, `LingXiaoPIC.jl`, `LingXiaoCoupling.jl` |
| Plasma unit systems | Keeps each solver well-conditioned at its native scales while allowing exact physical I/O and cross-solver conversion | All solvers, `LingXiaoCoupling.jl`, `LingXiaoBenchmarks.jl` |
| Execution & backend staging | Provides zero-allocation CPU threading/FMA macros and uniform GPU workspace staging without backend branching | `LingXiaoLBM.jl`, `LingXiaoBoltz.jl`, `LingXiaoBoltzX.jl`, `LingXiaoHermite.jl`, `LingXiaoPIC.jl` |
| Generic MPI & `SimulatedMPIComm` | Lets solvers write halo exchanges and reductions once and test multi-rank logic without `mpiexec` | `LingXiaoLBM.jl`, `LingXiaoBoltz.jl`, `LingXiaoBoltzX.jl`, `LingXiaoHermite.jl`, `LingXiaoFluid.jl`, `LingXiaoPIC.jl` |
| GLL basis & 2:1 mortars | Shares zero-allocation spectral-element operators and conservative AMR face prolongation/restriction across DG solvers | `LingXiaoBoltz.jl`, `LingXiaoBoltzX.jl`, `LingXiaoHermite.jl` |
| Model tiers & benchmarks | Ensures cross-model comparisons use identical initial conditions, scale mappings, and on-disk result schemas | `LingXiaoBenchmarks.jl`, all solvers |

## Installation

`LingXiaoBase.jl` requires Julia `1.13` or newer:

```julia
using Pkg
Pkg.add("LingXiaoBase")
```

For local development inside the `LingXiaoPlasma` workspace:

```julia
using Pkg
Pkg.develop(path = "/path/to/LingXiaoBase.jl")
```

## Quick Start

### 1. Implementing a Solver on `LingXiaoBase`

Downstream packages subtype `AbstractPlasmaProblem`, `AbstractPlasmaGrid{ND}`, `AbstractPlasmaSimulation`, and `AbstractTimedObject`, and extend `CommonSolve` verbs:

```jldoctest getting_started_solver
julia> using LingXiaoBase, TimerOutputs

julia> struct ToyProblem <: AbstractPlasmaProblem
           nx::Int
           dt::Float64
       end

julia> struct ToyGrid{ND} <: AbstractPlasmaGrid{ND}
           n::Int
       end

julia> mutable struct ToySimulation{G <: AbstractPlasmaGrid, U <: AbstractPlasmaUnits} <: AbstractPlasmaSimulation
           step::Int
           time::Float64
           dt::Float64
           grid::G
           units::U
           timer::TimerOutput
       end

julia> function LingXiaoBase.init(prob::ToyProblem)
           return ToySimulation(0, 0.0, prob.dt, ToyGrid{1}(prob.nx), NormalizedUnits(), TimerOutput())
       end

julia> function LingXiaoBase.step!(sim::ToySimulation)
           @optional_timeit timer(sim) "advance" begin
               sim.step += 1
               sim.time += sim.dt
           end
           return sim
       end

julia> sim = init(ToyProblem(32, 0.25));

julia> step!(sim);

julia> (simulation_step(sim), simulation_time(sim), ndim_spatial(grid(sim)))
(1, 0.25, 1)
```

### 2. Geometry SDFs, Plasma Units & `Bit` Status Masks

```jldoctest getting_started_geom_units_bit
julia> using LingXiaoBase

julia> outer = BoxShape((-2.0, -2.0, -2.0), (2.0, 2.0, 2.0));

julia> inner = SphereShape((0.0, 0.0, 0.0), 1.0);

julia> cavity = DifferenceShape(outer, inner);

julia> (contains_point(cavity, 1.5, 0.0, 0.0), contains_point(cavity, 0.0, 0.0, 0.0))
(true, false)

julia> mhd = PlanetaryMhdUnits(; R_planet = 6.371e6, n_ref = 5.0e6, U_ref = 4.0e5);

julia> hyb = HybridUnits(; B0 = 2 * mhd.B0, n0 = mhd.n0);

julia> convert_units(1.0, mhd, hyb, :velocity) ≈ 0.5
true

julia> status = Bit.set_owner(Bit.set_pic_active(Int32(0)));

julia> (Bit.is_true_leaf(status), Bit.is_pic_active(status))
(true, true)
```

### 3. Nodal GLL Basis & In-Process Multi-Rank Testing

```jldoctest getting_started_gll_mpi
julia> using LingXiaoBase

julia> basis = gll_basis(Val(4), Float64);

julia> mortar = gll_mortar(basis);

julia> weights_2d = spatial_node_weights(basis, Val(2); normalize = true);

julia> sum(weights_2d) ≈ 1.0
true

julia> comms = make_simulated_comms(4);

julia> rank_sums = run_simulated_ranks(comms) do comm
           global_reduce(comm_rank(comm) + 1, +, comm)
       end
4-element Vector{Int64}:
 10
 10
 10
 10
```

## Testing

Run the full unit, `Aqua.jl` hygiene, zero-allocation, and extension test suite:

```bash
julia --project=LingXiaoBase.jl -e 'using Pkg; Pkg.test()'
```

To run the multi-rank `MPI` extension test (requires `MPI.jl` and `mpiexec`):

```bash
mpiexec -n 2 julia --project=LingXiaoBase.jl LingXiaoBase.jl/test/test_mpi.jl
```

## Performance Invariants

Hot-path components in `LingXiaoBase.jl` are tested to preserve:

- **`isbits` value types**: Analytical `AbstractGeoShape` primitives, `GLLBasis`, and `GLLMortar` avoid heap indirections and pass cleanly into GPU and CPU kernels.
- **`0 B` heap allocations and `@inferred` stability**: `Bit` predicates, `signed_distance` / `shape_query`, unit conversions (`to_code`, `to_physical`, `convert_units`), `@_fast_bcast!`, `@_cpu_batch`, and cached `gll_basis(Val(P), FT)` lookups allocate zero bytes on the heap for both `Float64` and `Float32`.
