"""
    AbstractPlasmaProblem

Abstract supertype for plasma simulation problem specifications passed to `init` or `solve`.
"""
abstract type AbstractPlasmaProblem end

"""
    AbstractPlasmaSimulation

Abstract supertype for all plasma solver simulation drivers (`Simulation`, `FluidSolver`,
`HybridSimulation`, `ImplicitPICSimulation`, `ExplicitPICSimulation`, etc.).
"""
abstract type AbstractPlasmaSimulation end

"""
    AbstractPlasmaGrid{ND}

Abstract supertype for `ND`-dimensional spatial or phase-space grids.
"""
abstract type AbstractPlasmaGrid{ND} end

"""
    AbstractAMReXGrid{ND} <: AbstractPlasmaGrid{ND}

Abstract supertype for `ND`-dimensional (`ND ∈ {1, 2, 3}`) spatial grid wrappers backed by
`AMReX.JlAmrCoreAllocated`. Concrete subtypes must expose an `amr::AMReX.JlAmrCoreAllocated`
field (or specialize [`amr_core`](@ref)). Method forwarding and bitmask helpers are loaded
automatically by `LingXiaoBaseAMReXExt` whenever `AMReX` is loaded.
"""
abstract type AbstractAMReXGrid{ND} <: AbstractPlasmaGrid{ND} end

"""
    amr_core(g::AbstractAMReXGrid)

Return the underlying `AMReX.JlAmrCoreAllocated` hierarchy wrapped by `g`.
"""
@inline amr_core(g::AbstractAMReXGrid) = g.amr

"""
    ndim_spatial(g::AbstractPlasmaGrid{ND}) -> Int

Return the active spatial dimensionality `ND` of `g`.
"""
@inline ndim_spatial(::AbstractPlasmaGrid{ND}) where {ND} = ND

"""
    is_fake_1d(g::AbstractAMReXGrid) -> Bool

Return `true` when `g` represents a 1D problem inside 3D-compiled AMReX.
"""
@inline is_fake_1d(::AbstractAMReXGrid{ND}) where {ND} = (ND == 1)

"""
    is_fake_2d(g::AbstractAMReXGrid) -> Bool

Return `true` when `g` represents a 1D or 2D problem inside 3D-compiled AMReX.
"""
@inline is_fake_2d(::AbstractAMReXGrid{ND}) where {ND} = (ND <= 2)

"""
    register_refine_shape!(amr, shape::AbstractGeoShape; lev::Integer = 0)

Register an explicit static refinement bounding box on `amr` enclosing `shape` via
`AMReX.add_tag_box!` (implemented in `LingXiaoBaseAMReXExt`).
"""
function register_refine_shape! end

"""
    cell_volume(g::AbstractAMReXGrid, lev::Integer = 0) -> Float64

Return the active cell volume (`dx`, `dx * dy`, or `dx * dy * dz`) at AMR level `lev`.
"""
function cell_volume end

"""
    inv_cell_volume(g::AbstractAMReXGrid, lev::Integer = 0) -> Float64

Return the reciprocal active cell volume `1 / cell_volume(g, lev)`.
"""
function inv_cell_volume end

"""
    total_spatial_cells(g::AbstractAMReXGrid, lev::Integer = 0) -> Int

Return the global number of valid domain cells on AMR level `lev`.
"""
function total_spatial_cells end

"""
    update_cell_status!(...)

Populate cell-centered `Bit` status bitmasks (`iLevBny_`, `iOwner_`, `iDomainBny_`, etc.).
"""
function update_cell_status! end

"""
    update_node_status!(...)

Populate node-centered `Bit` status bitmasks including unique MPI nodal ownership (`Bit.is_owner`).
"""
function update_node_status! end

"""
    mark_refined_cells!(...)

Set `Bit.iRefined_` (and optionally `Bit.iRefinedNeighbour_`) on coarse cells covered by finer boxes.
"""
function mark_refined_cells! end

"""
    rebuild_status_masks!(g)

Allocate and populate cell/node status bitmasks across all active AMR levels of `g`.
"""
function rebuild_status_masks! end

"""
    AbstractPlasmaUnits

Abstract supertype for unit conversion and plasma normalization systems.
"""
abstract type AbstractPlasmaUnits end

"""
    AbstractPlasmaSpecies

Abstract supertype for ion, electron, or neutral particle/fluid species descriptors.
"""
abstract type AbstractPlasmaSpecies end

"""
    AbstractObstacle

Abstract supertype for immersed obstacles and planetary bodies carrying boundary conditions.
"""
abstract type AbstractObstacle end

"""
    AbstractGeoShape

Abstract supertype for pure `isbits` or functional 3D signed-distance shapes.
"""
abstract type AbstractGeoShape end

"""
    AbstractCallback

Abstract supertype for diagnostic, visualization, and checkpoint callbacks invoked during stepping.
"""
abstract type AbstractCallback end

"""
    AbstractCoupledSimulation <: AbstractPlasmaSimulation

Abstract supertype for multi-solver coupled plasma simulations coordinating a primary
(e.g. fluid/MHD) and secondary (e.g. kinetic/PIC/Vlasov) solver on a shared grid hierarchy.
"""
abstract type AbstractCoupledSimulation <: AbstractPlasmaSimulation end

"""
    primary_solver(sim::AbstractCoupledSimulation)

Return the primary (background/fluid) sub-solver of `sim`.
"""
function primary_solver end

"""
    secondary_solver(sim::AbstractCoupledSimulation)

Return the secondary (embedded/kinetic) sub-solver of `sim`.
"""
function secondary_solver end

"""
    mark_region_bits!(cs, geom, shapes; buffer_width=0.0, ndim=3, active_bit=Bit.iPicActive_, buffer_bit=Bit.iPicBuffer_)
    mark_region_bits!(cell_status, grid, shapes; buffer_width=0.0, ndim=..., active_bit=Bit.iPicActive_, buffer_bit=Bit.iPicBuffer_)

Mark active (`active_bit`) and optional expanded-buffer (`buffer_bit`) flags on cell-status
bitmask arrays for one or more `AbstractGeoShape` regions.
"""
function mark_region_bits! end

"""
    sync_region_bits!(dst, src, geom; mask=(Int32(1) << Bit.iPicActive_) | (Int32(1) << Bit.iPicBuffer_))
    sync_region_bits!(dst_levels, src_levels, grid; mask=...)

Copy the bitmask slice `mask` from `src` into `dst` (preserving all other bits in `dst`)
and synchronize ghost cells.
"""
function sync_region_bits! end

"""
    couple!(sim::AbstractCoupledSimulation, direction::Symbol = :both; kwargs...)

Synchronize coupled state fields or moments between sub-solvers of `sim`.
"""
function couple! end

"""
    regrid_coupled!(sim::AbstractCoupledSimulation, time::Real = simulation_time(sim))

Regrid a shared AMR hierarchy consistently across all sub-solvers of `sim`.
"""
function regrid_coupled! end

"""
    reallocate_fields!(sim)

Reallocate a solver's grid-dependent field arrays or `MultiFab`s after an external or
shared AMR regrid of its underlying grid.
"""
function reallocate_fields! end

"""
    mark_pic_region!(target, args...; kwargs...)

Mark active and buffer cells for an embedded kinetic/PIC coupling region.
Extended by `LingXiaoFluid` and `LingXiaoCoupling`.
"""
function mark_pic_region! end

"""
    extract_pic_coupling_state!(args...; kwargs...)

Extract fluid magnetic field and bulk moments for coupling into a kinetic/PIC solver.
Extended by `LingXiaoFluid` and `LingXiaoCoupling`.
"""
function extract_pic_coupling_state! end

"""
    inject_pic_feedback!(args...; kwargs...)

Inject kinetic/PIC magnetic field and fluid moment feedback into active fluid cells.
Extended by `LingXiaoFluid` and `LingXiaoCoupling`.
"""
function inject_pic_feedback! end

"""
    AbstractTimedObject

Mixin supertype for solver objects carrying a `TimerOutput` field named `timer`.
"""
abstract type AbstractTimedObject end

"""
    simulation_time(sim::AbstractPlasmaSimulation) -> Real

Return the current physical or normalized simulation time of `sim`.
"""
@inline simulation_time(sim::AbstractPlasmaSimulation) = sim.time

"""
    simulation_step(sim::AbstractPlasmaSimulation) -> Integer

Return the current integer time-step counter of `sim`.
"""
@inline simulation_step(sim::AbstractPlasmaSimulation) = sim.step

"""
    grid(sim::AbstractPlasmaSimulation)

Return the underlying spatial or AMR grid object of `sim`.
"""
@inline grid(sim::AbstractPlasmaSimulation) = sim.grid
@inline grid(sim::AbstractCoupledSimulation) = grid(primary_solver(sim))

"""
    units(sim::AbstractPlasmaSimulation)

Return the unit/normalization system associated with `sim`.
"""
@inline units(sim::AbstractPlasmaSimulation) = sim.units
@inline units(sim::AbstractCoupledSimulation) = units(primary_solver(sim))

"""
    timer(obj::AbstractTimedObject) -> TimerOutput
    timer(sim::AbstractCoupledSimulation) -> TimerOutput

Return the `TimerOutput` profiler attached to `obj` or `sim`.
"""
@inline timer(obj::AbstractTimedObject)::TimerOutput = obj.timer
@inline timer(sim::AbstractPlasmaSimulation)::TimerOutput = sim.timer
@inline timer(sim::AbstractCoupledSimulation)::TimerOutput = sim.timer

const _TimedSimOrObj = Union{AbstractTimedObject, AbstractPlasmaSimulation, AbstractCoupledSimulation}

"""
    reset_timer!(obj)

Reset all accumulated timings on `obj`'s `TimerOutput`.
"""
function TimerOutputs.reset_timer!(obj::_TimedSimOrObj)
    TimerOutputs.reset_timer!(timer(obj))
    return nothing
end

"""
    print_timer([io::IO = stdout], obj; allocations::Bool = true, sortby::Symbol = :time)

Print the hierarchical `TimerOutputs` table for `obj`.
"""
function TimerOutputs.print_timer(
        io::IO, obj::_TimedSimOrObj;
        allocations::Bool = true, sortby::Symbol = :time
    )
    TimerOutputs.print_timer(io, timer(obj); allocations = allocations, sortby = sortby)
    println(io)
    return nothing
end

TimerOutputs.print_timer(obj::_TimedSimOrObj; kwargs...) = TimerOutputs.print_timer(stdout, obj; kwargs...)
