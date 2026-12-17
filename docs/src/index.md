```@raw html
---
layout: home

hero:
  name: "LingXiaoBase.jl"
  text: "Zero-Solver Plasma Foundation"
  tagline: "Shared abstract simulation interfaces, Bit status masks, signed-distance geometry, unit normalization, CPU/GPU/MPI primitives, nodal GLL basis operators, and cross-model benchmarks for the LingXiaoPlasma suite."
  actions:
    - theme: brand
      text: Getting Started
      link: /getting_started
    - theme: alt
      text: Interfaces & Geometry
      link: /interfaces_geometry
    - theme: alt
      text: Units & Execution
      link: /units_execution
    - theme: alt
      text: API Reference
      link: /api

features:
  - title: Zero-Solver Abstract Substrate
    details: Shared CommonSolve verbs, abstract simulation/grid/coupling supertypes, TimerOutputs mixins, and callback lifecycle hooks with no solver dependencies.
  - title: Geometry, Units & Bitmasks
    details: Zero-allocation isbits signed-distance shapes (with BVH-accelerated TriangleMeshShape), canonical Int32/UInt32 Bit status masks, and unified plasma unit normalization.
  - title: Execution, GPU & MPI Primitives
    details: Allocation-free CPU threading/FMA macros, backend workspace staging, generic MPI collectives, and an in-process SimulatedMPIComm cluster for unit tests.
  - title: Nodal GLL Basis & Benchmarks
    details: Cached isbits Gauss-Lobatto-Legendre operators and 2:1 AMR mortars alongside canonical cross-model benchmark specifications and result I/O.
---
```

# Overview

**LingXiaoBase.jl** is the zero-solver foundation package for the **LingXiaoPlasma** simulation suite. It defines the common abstract type hierarchy, `CommonSolve` verbs, status bitmasks, pure-Julia signed-distance geometry, plasma unit normalization systems, execution/threading macros, backend staging, generic MPI helpers, nodal GLL spectral-element basis operators, and cross-model benchmark specifications shared across fluid, kinetic, LBM, I/O, and coupled solvers.

Heavy parallel and unit frameworks (`AMReX`, `CUDA`, `KernelAbstractions`, `MPI`, and `Unitful`) live in `[weakdeps]` and load automatically via package extensions only when imported.

## Quick Example

```jldoctest index_quick
julia> using LingXiaoBase, StaticArrays

julia> planet = SphereShape((0.0, 0.0, 0.0), 1.0);

julia> tail_box = BoxShape((0.0, -2.0, -2.0), (5.0, 2.0, 2.0));

julia> region = DifferenceShape(tail_box, planet);

julia> signed_distance(region, 2.0, 0.0, 0.0)
-1.0

julia> mhd = PlanetaryMhdUnits(; R_planet = 6.371e6, n_ref = 5.0e6, U_ref = 4.0e5);

julia> hyb = HybridUnits(; B0 = 2 * mhd.B0, n0 = mhd.n0);

julia> round(convert_units(1.0, mhd, hyb, :velocity); digits = 3)
0.5
```
