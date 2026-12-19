```@raw html
---
layout: home

hero:
  name: "LingXiaoBase.jl"
  text: "Plasma Simulation Foundation"
  tagline: "Shared interfaces and core primitives for the LingXiaoPlasma suite, with no solver dependencies."
  image:
    src: /logo.svg
    alt: LingXiaoPlasma logo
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
  - title: Simulation Interfaces
    details: CommonSolve lifecycle verbs, abstract simulation, grid, and coupling supertypes, TimerOutputs mixins, and callback hooks.
  - title: Geometry, Units & Bitmasks
    details: Allocation-free signed-distance shapes (including BVH-accelerated triangle meshes), canonical Bit status masks, and plasma unit conversions.
  - title: Execution, GPU & MPI
    details: Threading and FMA macros, backend workspace staging, generic MPI collectives, and an in-process SimulatedMPIComm harness for testing.
  - title: GLL Basis & Benchmarks
    details: Cached Gauss-Lobatto-Legendre operators and 2:1 AMR mortars, plus canonical cross-model benchmark specs and result I/O.
---
```

# Overview

**LingXiaoBase.jl** is the solver-independent base package of the **LingXiaoPlasma** (**灵鸮 / 凌霄**, *Língxiāo*) suite. Fluid, kinetic, Lattice Boltzmann, I/O, and multi-solver coupling packages build on its common abstractions and utilities without depending on any concrete PDE solver.

Heavy parallel, GPU, AMR, and dimensional-unit frameworks (`AMReX`, `CUDA`, `KernelAbstractions`, `MPI`, and `Unitful`) live in `[weakdeps]` and load automatically through package extensions only when imported.

## Quick Example

```jldoctest index_quick
julia> using LingXiaoBase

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
