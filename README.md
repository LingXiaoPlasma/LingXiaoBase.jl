<img align="right" src="docs/src/assets/logo.svg" alt="LingXiaoPlasma logo" width="110">

# LingXiaoBase.jl

[![Stable](https://img.shields.io/badge/docs-stable-blue.svg)](https://lingxiaoplasma.github.io/LingXiaoBase.jl/stable)
[![Dev](https://img.shields.io/badge/docs-dev-blue.svg)](https://lingxiaoplasma.github.io/LingXiaoBase.jl/dev)
[![CI](https://github.com/LingXiaoPlasma/LingXiaoBase.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/LingXiaoPlasma/LingXiaoBase.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/LingXiaoPlasma/LingXiaoBase.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/LingXiaoPlasma/LingXiaoBase.jl)
[![Aqua QA](https://raw.githubusercontent.com/JuliaTesting/Aqua.jl/master/badge.svg)](https://github.com/JuliaTesting/Aqua.jl)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

Solver-independent foundation package for the **LingXiaoPlasma** (**灵鸮 / 凌霄**, *Língxiāo*) simulation suite.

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
| `LingXiaoBaseAMReXExt` | `AMReX` | `AbstractAMReXGrid` forwarding, cell/node `Bit` mask updates, refinement region tagging, cached `MultiFab` descriptors, CPU `parallel_for_cells!` |
| `LingXiaoBaseAMReXKAExt` | `AMReX`, `KernelAbstractions`, `Adapt` | GPU `parallel_for_cells!` |
| `LingXiaoBaseCUDAExt` | `CUDA` | `cuda_backend`, `bind_local_gpu!`, `CuArray` workspaces, page-locked host staging |
| `LingXiaoBaseKAExt` | `KernelAbstractions` | Backend-generic `device_workspace`, `allocate_backend`, and `sync_backend` |
| `LingXiaoBaseMPIExt` | `MPI` | `MPI.Comm` collectives, node-local ranks, `comm_split`, GPU-aware point-to-point exchange |
| `LingXiaoBaseUnitfulExt` | `Unitful` | `Unitful.Quantity` support in `to_code`, `to_physical`, `MhdUnits`, and `PhysicalUnits` |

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

## Documentation

Quick-start examples, guides, testing instructions, extension details, and the API reference are available in the [documentation](https://lingxiaoplasma.github.io/LingXiaoBase.jl/dev).

## License

`LingXiaoBase.jl` is licensed under the [MIT License](LICENSE).
