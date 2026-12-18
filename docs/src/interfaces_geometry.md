# Interfaces, Bitmasks & Geometry

## Abstract Simulation Hierarchy

Solvers across `LingXiaoPlasma` store their state in incompatible layouts—AMReX `MultiFab`s, Lattice Boltzmann population arrays, PIC particle containers, and DG or Hermite modal arrays. Shared drivers (`LingXiaoCoupling.jl`, `LingXiaoBenchmarks.jl`) and I/O (`LingXiaoIO.jl`) need to advance, inspect, time, and checkpoint any solver without importing its concrete types. Subtyping `LingXiaoBase`'s abstract hierarchy and implementing `CommonSolve` verbs gives every package a uniform contract:

- **Every new solver**: subtype [`AbstractPlasmaProblem`](@ref), [`AbstractPlasmaGrid`](@ref), and [`AbstractPlasmaSimulation`](@ref), and implement `init` / `step!` / `solve!`.
- **AMReX-backed AMR solvers**: subtype [`AbstractAMReXGrid`](@ref) so `LingXiaoBaseAMReXExt` forwards cell counts, volumes, and `Bit` mask updates automatically.
- **Multi-solver drivers**: subtype [`AbstractCoupledSimulation`](@ref) (`LingXiaoCoupling.jl`) to coordinate paired fluid and kinetic simulations.
- **Auxiliary traits and hooks**: use [`AbstractPlasmaUnits`](@ref), [`AbstractPlasmaSpecies`](@ref), [`AbstractObstacle`](@ref), [`AbstractGeoShape`](@ref), [`AbstractCallback`](@ref) (for diagnostics and plot/checkpoint output), and [`AbstractTimedObject`](@ref) (for `TimerOutputs` profiling).

Default field accessors (`simulation_time`, `simulation_step`, `grid`, `units`, `timer`, `amr_core`, `ndim_spatial`) work out of the box when structs use standard field names (`time`, `step`, `grid`, `units`, `timer`, `amr`), and can be specialized otherwise.

For `AbstractTimedObject` and `AbstractPlasmaSimulation`, [`reset_timer!`](@ref) and [`print_timer`](@ref) forward directly to `timer(obj)`:

```jldoctest timer_mixin
julia> using LingXiaoBase, TimerOutputs

julia> struct TimedKernel <: AbstractTimedObject
           timer::TimerOutput
       end

julia> tk = TimedKernel(TimerOutput());

julia> @optional_timeit timer(tk) "kernel" 1 + 1
2

julia> reset_timer!(tk)
```

## Canonical `Bit` Status Masks

Cells and nodes on AMR and immersed-boundary grids carry overlapping roles at the same time—for example, a cell may be owned by the current rank, covered by a finer AMR level, inside a solid obstacle, or part of an active kinetic sub-domain. Packing these flags into single integer words enables branch-free, zero-allocation checks in hot loops and guarantees that coupled solvers agree on which cells are active.

The [`Bit`](@ref) submodule defines two interoperable bit layouts over bit indices `0..9` and `16..17`. Choose the layout that matches your grid representation:

1. **`Int32` AMReX status words**: Used by AMReX-backed AMR solvers and MHD–kinetic coupling (`LingXiaoFluid.jl`, `LingXiaoPIC.jl`, `LingXiaoBoltzX.jl`, `LingXiaoHermite.jl`, `LingXiaoCoupling.jl`), where `AMReX` `iMultiFab`s store signed 32-bit integers. Bit positions (`iLevBny_`, `iDomainBny_`, `iLevEdge_`, `iDomainEdge_`, `iNew_`, `iOwner_`, `iRefined_`, `iRefinedNeighbour_`, `iBody_`, `iBodyInterior_`, `iPicActive_` / `iKineticActive_`, `iPicBuffer_` / `iKineticBuffer_`) and inline predicates (`Bit.is_leaf`, `Bit.is_true_leaf`, `Bit.is_owner`, `Bit.is_body`, `Bit.is_pic_active`, ...) select valid leaf cells (`is_true_leaf`) and track where kinetic solvers and coupling buffers are active.
2. **`UInt32` lattice/DG bitmasks**: Used by structured lattice and pure-Julia DG solvers (`LingXiaoLBM.jl`, `LingXiaoBoltz.jl`) to classify per-cell boundary types directly in a `UInt32` mask array. Mask constants (`NONE`, `SOLID`, `BOUNDARY`, `GHOST`, `REFINED`, `INFLOW`, `OUTFLOW`, `ABSORBING`, `REFLECTING`, `CONDUCTING`, `SYMMETRY`, `GAS_SOURCE`, `VACUUM`) pair with `Bit.has_bit`, `Bit.set_bit`, `Bit.clear_bit`, and predicates (`Bit.is_solid`, `Bit.is_fluid`, `Bit.is_leaf`, `Bit.is_true_leaf`).

```jldoctest bit_masks
julia> using LingXiaoBase

julia> s = Int32(0);

julia> s = Bit.set_owner(Bit.set_pic_active(s));

julia> (Bit.is_owner(s), Bit.is_leaf(s), Bit.is_true_leaf(s), Bit.is_pic_active(s))
(true, true, true, true)

julia> s_body = Bit.set_body(s);

julia> (Bit.is_leaf(s_body), Bit.is_true_leaf(s_body))
(true, false)

julia> m = Bit.set_bit(Bit.BOUNDARY, Bit.REFLECTING);

julia> (Bit.is_boundary(m), Bit.is_fluid(m), Bit.has_bit(m, Bit.REFLECTING))
(true, true, true)
```

## Signed-Distance Geometry (`AbstractGeoShape`)

Solvers query geometry in three distinct workflows, all built on the same signed-distance (`AbstractGeoShape`) trait interface so setups carry cleanly across fluid, LBM, and kinetic models:

1. **Embedded obstacles**: Planets, moons, asteroids, and solid walls in immersed-boundary, cut-cell, and Bouzidi bounce-back boundary conditions (`LingXiaoFluid.jl`, `LingXiaoLBM.jl`, `LingXiaoBoltz.jl`), which need fast inside/outside tests (`contains_point`), wall distances (`signed_distance`), and outward surface normals (`shape_query`).
2. **AMR refinement regions**: Static or evolving regions tagged via `register_refine_shape!` to concentrate AMR resolution around shocks, reconnection layers, or obstacles.
3. **Coupled kinetic active regions**: Sub-domains inside a global MHD simulation where PIC or Vlasov solvers run (`mark_region_bits!`, `in_expanded_buffer`).

Choose the shape representation to match your geometry:

- **Analytical primitives and CSG combinators**: Best for static idealized bodies and control volumes where `isbits` zero-allocation evaluation matters.
- **[`DynamicRegionShape`](@ref)**: Use when an active kinetic or AMR refinement region moves or changes box decomposition mid-run (`set_boxes!`).
- **[`TriangleMeshShape`](@ref)**: Use for non-analytic `.obj`/`.stl` surface meshes (such as irregular asteroids or spacecraft) and 2D / Fake-2D cross-section slices.

Every concrete shape implements the pure-Julia SDF trait interface:

- [`signed_distance`](@ref): signed distance (`<= 0` inside or on the boundary, `> 0` outside), with optional `ndim::Integer` for 1D/2D projections.
- [`contains_point`](@ref): fast inside/on-boundary predicate.
- [`surface_normal`](@ref): outward unit surface normal.
- [`shape_query`](@ref): combined [`ShapeQuery`](@ref) returning `(signed_dist, normal, closest)`.
- [`bounding_box`](@ref), [`bounding_radius`](@ref), and [`in_expanded_buffer`](@ref).

### Analytical Primitives & CSG Combinators

Available primitives: [`BoxShape`](@ref), [`SphereShape`](@ref), [`CylinderShape`](@ref), [`EllipsoidShape`](@ref), [`ShellShape`](@ref), [`ParaboloidShape`](@ref), [`CustomSDFShape`](@ref), and mutable [`DynamicRegionShape`](@ref) (updated via [`set_boxes!`](@ref)).

Primitives compose with constructive solid geometry (CSG): [`UnionShape`](@ref), [`IntersectionShape`](@ref), [`DifferenceShape`](@ref), and [`ComplementShape`](@ref).

```jldoctest geometry_csg
julia> using LingXiaoBase

julia> outer = SphereShape((0.0, 0.0, 0.0), 2.0);

julia> core = SphereShape((0.0, 0.0, 0.0), 1.0);

julia> shell = DifferenceShape(outer, core);

julia> (contains_point(shell, 1.5, 0.0, 0.0), contains_point(shell, 0.5, 0.0, 0.0))
(true, false)

julia> q = shape_query(outer, 3.0, 0.0, 0.0);

julia> (q.signed_dist, Tuple(q.normal), Tuple(q.closest))
(1.0, (1.0, 0.0, 0.0), (2.0, 0.0, 0.0))
```

### Triangulated Surface Meshes (`TriangleMeshShape`)

[`TriangleMeshShape`](@ref) and [`load_triangle_mesh`](@ref) load closed Wavefront `.obj` or ASCII/binary `.stl` surfaces, build a flat-array AABB bounding-volume hierarchy (`BVH`) with angle-weighted pseudonormals for exact 3D signed distance, and precompute exact 2D cross-section slices (`z_slice`) for 2D / Fake-2D simulations.
