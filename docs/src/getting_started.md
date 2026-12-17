# Getting Started

## Purpose & Architecture

`LingXiaoBase.jl` provides the shared, solver-independent foundation for the **LingXiaoPlasma** suite (fluid/MHD, Lattice Boltzmann, Vlasov-DG, Hermite-DG, PIC, I/O, and coupled multi-physics drivers). By keeping all solver implementations out of its dependencies, `LingXiaoBase.jl` gives downstream packages a stable contract for:

- **Solver lifecycle and traits**: Re-exported `CommonSolve` verbs (`init`, `solve`, `solve!`, `step!`), abstract simulation/problem/grid/coupling supertypes, `TimerOutputs` integration, and callback hooks.
- **Canonical state masks**: Shared `Bit` positions (`Int32`) and bitflags (`UInt32`) so AMReX, DG, and lattice solvers agree on boundary, owner, refined, body, and active-kinetic cells.
- **Geometry & units**: Allocation-free `isbits` signed-distance shapes, BVH-accelerated triangle meshes, and consistent plasma unit normalizations (`MhdUnits`, `HybridUnits`, `HermiteUnits`, `PhysicalUnits`, `NormalizedUnits`).
- **Execution, GPU, and MPI**: Thread-safe host macros (`@_cpu_batch`, `@_fast_bcast!`, `@_fma`, `@optional_timeit`), backend buffer staging, generic MPI primitives, and an in-process `SimulatedMPIComm` harness for multi-rank testing.
- **Spectral-element & benchmark infrastructure**: Cached nodal GLL basis/mortar operators (`GLLBasis`, `GLLMortar`), PDE model tiers, canonical benchmark specifications, and `BenchmarkResult` disk I/O.

Optional heavy frameworks (`AMReX`, `CUDA`, `KernelAbstractions`, `MPI`, `Unitful`) are declared under `[weakdeps]` and activate automatically via Julia package extensions in `ext/`.

## Installation

`LingXiaoBase.jl` requires Julia `1.11` or newer:

```julia
using Pkg
Pkg.add("LingXiaoBase")
```

For local development inside the `LingXiaoPlasma` workspace:

```julia
using Pkg
Pkg.develop(path = "/path/to/LingXiaoBase.jl")
```

## Implementing a Solver on `LingXiaoBase`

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

## Performance Invariants

Hot-path components in `LingXiaoBase.jl` are tested to preserve:

- **`isbits` value types**: Analytical `AbstractGeoShape` primitives, `GLLBasis`, and `GLLMortar` avoid heap indirections and pass cleanly into GPU and CPU kernels.
- **`0 B` heap allocations and `@inferred` stability**: `Bit` predicates, `signed_distance` / `shape_query`, unit conversions (`to_code`, `to_physical`, `convert_units`), `@_fast_bcast!`, `@_cpu_batch`, and cached `gll_basis(Val(P), FT)` lookups allocate zero bytes on the heap for both `Float64` and `Float32`.
