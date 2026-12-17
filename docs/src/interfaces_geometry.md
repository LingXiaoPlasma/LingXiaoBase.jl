# Interfaces, Bitmasks & Geometry

## Abstract Simulation Hierarchy

`LingXiaoBase` defines the abstract supertypes and accessors shared across all `LingXiaoPlasma` packages:

- Problems and drivers: [`AbstractPlasmaProblem`](@ref), [`AbstractPlasmaSimulation`](@ref), [`AbstractCoupledSimulation`](@ref)
- Grids: [`AbstractPlasmaGrid`](@ref), [`AbstractAMReXGrid`](@ref)
- Units, species, obstacles, geometry, callbacks, and profiling: [`AbstractPlasmaUnits`](@ref), [`AbstractPlasmaSpecies`](@ref), [`AbstractObstacle`](@ref), [`AbstractGeoShape`](@ref), [`AbstractCallback`](@ref), [`AbstractTimedObject`](@ref)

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

The [`Bit`](@ref) submodule defines two interoperable bit layouts over bit indices `0..9` and `16..17`:

1. **`Int32` AMReX status words**: Bit positions (`iLevBny_`, `iDomainBny_`, `iLevEdge_`, `iDomainEdge_`, `iNew_`, `iOwner_`, `iRefined_`, `iRefinedNeighbour_`, `iBody_`, `iBodyInterior_`, `iPicActive_` / `iKineticActive_`, `iPicBuffer_` / `iKineticBuffer_`) with inline predicates (`Bit.is_leaf`, `Bit.is_true_leaf`, `Bit.is_owner`, `Bit.is_body`, `Bit.is_pic_active`, ...) and mutators (`Bit.set_body`, `Bit.set_owner`, `Bit.remove_pic_active`, ...).
2. **`UInt32` lattice/DG bitmasks**: Mask constants (`NONE`, `SOLID`, `BOUNDARY`, `GHOST`, `REFINED`, `INFLOW`, `OUTFLOW`, `ABSORBING`, `REFLECTING`, `CONDUCTING`, `SYMMETRY`, `GAS_SOURCE`, `VACUUM`) with `Bit.has_bit`, `Bit.set_bit`, `Bit.clear_bit`, and predicates (`Bit.is_solid`, `Bit.is_fluid`, `Bit.is_leaf`, `Bit.is_true_leaf`).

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
