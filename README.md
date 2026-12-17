# LingXiaoBase.jl

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://lingxiaoplasma.github.io/LingXiaoBase.jl/stable)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://lingxiaoplasma.github.io/LingXiaoBase.jl/dev)
[![CI](https://github.com/LingXiaoPlasma/LingXiaoBase.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/LingXiaoPlasma/LingXiaoBase.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Aqua QA](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Zero-solver foundation package and common execution, geometry, unit-normalization, MPI, GPU-staging, and GLL spectral-element substrate for the **LingXiaoPlasma** simulation suite.

## Purpose & Scope

`LingXiaoBase.jl` provides the shared interfaces and low-level primitives consumed by every solver, I/O, and coupling package in the `LingXiaoPlasma` ecosystem (`LingXiaoFluid.jl`, `LingXiaoLBM.jl`, `LingXiaoBoltz.jl`, `LingXiaoBoltzX.jl`, `LingXiaoHermite.jl`, `LingXiaoPIC.jl`, `LingXiaoIO.jl`, and `LingXiaoCoupling.jl`) without pulling any PDE solver into its dependencies:

- **Simulation & Solver Contracts**: Re-exported `CommonSolve` lifecycle verbs (`init`, `solve`, `solve!`, `step!`), abstract simulation/problem/grid/coupling supertypes, `TimerOutputs` mixins, and callback hooks.
- **Canonical `Bit` Status Masks**: Shared `Int32` AMReX cell/node bit positions and `UInt32` lattice/DG boundary flags so coupled solvers agree on refined, owner, body, and kinetic-active regions.
- **Pure-Julia Geometry & Magnetic Fields**: Allocation-free `isbits` analytical signed-distance shapes, CSG combinators, BVH-accelerated `TriangleMeshShape` (`.obj`/`.stl`), mutable `DynamicRegionShape`, and re-exported `MagnetostaticsCore` field models.
- **Plasma Unit Systems**: Consistent normalization and cross-solver unit conversion across `NormalizedUnits`, `HybridUnits`, `HermiteUnits`, `MhdUnits` / `PlanetaryMhdUnits`, and `PhysicalUnits` / `PICUnits` / `PlanetaryUnits`.
- **Execution, Backend Staging & MPI**: Zero-allocation CPU threading/broadcast/FMA macros (`@_cpu_batch`, `@_fast_bcast!`, `@_fma`, `@optional_timeit`), backend workspace staging, generic MPI collectives, and the deterministic `SimulatedMPIComm` harness for multi-rank unit tests without `mpiexec`.
- **Nodal GLL Basis & Cross-Model Benchmarks**: Cached `isbits` Gauss-Lobatto-Legendre operators (`GLLBasis`, `GLLMortar`), PDE model tiers, canonical benchmark specifications, and `BenchmarkResult` disk I/O.

### Optional Package Extensions

Heavy parallel, GPU, AMR, and dimensional-unit libraries live in `[weakdeps]` and activate automatically when loaded:

| Extension | Trigger Package | Capabilities Enabled |
|---|---|---|
| `LingXiaoBaseAMReXExt` | `AMReX` | `AbstractAMReXGrid` forwarding, cell/node `Bit` mask updates, refinement region tagging |
| `LingXiaoBaseCUDAExt` | `CUDA` | `cuda_backend`, `bind_local_gpu!`, `CuArray` workspaces, page-locked host staging |
| `LingXiaoBaseKAExt` | `KernelAbstractions` | Backend-generic `device_workspace`, `allocate_backend`, and `sync_backend` |
| `LingXiaoBaseMPIExt` | `MPI` | `MPI.Comm` collectives, node-local ranks, `comm_split`, GPU-aware point-to-point exchange |
| `LingXiaoBaseUnitfulExt` | `Unitful` | `Unitful.Quantity` support in `to_code`, `to_physical`, `MhdUnits`, and `PhysicalUnits` |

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

## Quick Start

### 1. Implementing a Solver on `LingXiaoBase`

```julia
using LingXiaoBase, TimerOutputs

struct DemoProblem <: AbstractPlasmaProblem
    dt::Float64
end

struct DemoGrid{ND} <: AbstractPlasmaGrid{ND}
    nx::Int
end

mutable struct DemoSim{G <: AbstractPlasmaGrid, U <: AbstractPlasmaUnits} <: AbstractPlasmaSimulation
    step::Int
    time::Float64
    dt::Float64
    grid::G
    units::U
    timer::TimerOutput
end

LingXiaoBase.init(prob::DemoProblem) =
    DemoSim(0, 0.0, prob.dt, DemoGrid{1}(64), NormalizedUnits(), TimerOutput())

function LingXiaoBase.step!(sim::DemoSim)
    @optional_timeit timer(sim) "step" begin
        sim.step += 1
        sim.time += sim.dt
    end
    return sim
end

sim = init(DemoProblem(0.1))
step!(sim)
println("step = ", simulation_step(sim), ", t = ", simulation_time(sim))
```

### 2. Geometry SDFs, Plasma Units & `Bit` Status Masks

```julia
using LingXiaoBase

# Constructive solid geometry with zero-allocation SDF shapes
outer = BoxShape((-2.0, -2.0, -2.0), (2.0, 2.0, 2.0))
inner = SphereShape((0.0, 0.0, 0.0), 1.0)
cavity = DifferenceShape(outer, inner)
@assert contains_point(cavity, 1.5, 0.0, 0.0)
@assert !contains_point(cavity, 0.0, 0.0, 0.0)

# Convert between planetary MHD and hybrid-kinetic unit systems
mhd = PlanetaryMhdUnits(; R_planet = 6.371e6, n_ref = 5.0e6, U_ref = 4.0e5)
hyb = HybridUnits(; B0 = 2 * mhd.B0, n0 = mhd.n0)
v_hyb = convert_units(1.0, mhd, hyb, :velocity)

# Manipulate canonical cell/node status bits
status = Bit.set_owner(Bit.set_pic_active(Int32(0)))
@assert Bit.is_true_leaf(status) && Bit.is_pic_active(status)
```

### 3. Nodal GLL Basis & In-Process Multi-Rank Testing

```julia
using LingXiaoBase

# Cached isbits nodal GLL basis and 2:1 AMR mortar operators
basis = gll_basis(Val(4), Float64)
mortar = gll_mortar(basis)
weights_2d = spatial_node_weights(basis, Val(2); normalize = true)

# Run deterministic multi-rank MPI code inside a single Julia process
comms = make_simulated_comms(4)
rank_sums = run_simulated_ranks(comms) do comm
    global_reduce(comm_rank(comm) + 1, +, comm)
end
```

## Documentation

Full guides, extension details, and the auto-generated API reference are available in the [documentation](https://lingxiaoplasma.github.io/LingXiaoBase.jl/dev).

## Testing

Run the full unit, `Aqua.jl` hygiene, zero-allocation, and extension test suite:

```bash
julia --project=LingXiaoBase.jl -e 'using Pkg; Pkg.test()'
```

To run the multi-rank `MPI` extension test (requires `MPI.jl` and `mpiexec`):

```bash
mpiexec -n 2 julia --project=LingXiaoBase.jl LingXiaoBase.jl/test/test_mpi.jl
```

## License

`LingXiaoBase.jl` is licensed under the [MIT License](LICENSE).
