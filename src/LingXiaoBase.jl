"""
    LingXiaoBase

Solver-independent foundation package for the LingXiaoPlasma simulation suite. Defines
shared abstract types, `CommonSolve` verbs, `TimerOutputs` helpers, status bitmasks
(`Bit`), signed-distance geometry shapes, plasma unit normalization systems, callback
interfaces, execution/threading/FMA macros (`@optional_timeit`, `@_cpu_batch`,
`@_fast_bcast!`, `@_fma`), backend staging hooks (`LingXiaoBaseKAExt`,
`LingXiaoBaseCUDAExt`), generic MPI / `SimulatedMPIComm` primitives
(`LingXiaoBaseMPIExt`), and pure-Julia nodal GLL spectral-element basis operators
(`GLLBasis`, `GLLMortar`).
"""
module LingXiaoBase

using CommonSolve: CommonSolve, init, solve, solve!, step!
using FastBroadcast: FastBroadcast
using LinearAlgebra: dot, norm
using MagnetostaticsCore: MagnetostaticsCore, AbstractMagneticField, CompositeField,
    CurrentLoopAnalytic, Dipole, NullField, ScaledField, SphericalHarmonicField,
    SphericalHarmonicWorkspace, TransformedField, UniformField, evaluate!
using MuladdMacro: MuladdMacro
using Polyester: Polyester
using PrecompileTools: @compile_workload, @setup_workload
using StaticArrays: MMatrix, MVector, SMatrix, SVector, StaticArray, StaticVector
using TOML: TOML
using TimerOutputs: TimerOutputs, TimerOutput, @timeit, print_timer, reset_timer!

include("interfaces.jl")
include("bitflags.jl")
include("geometry.jl")
include("triangle_mesh.jl")
include("units.jl")
include("callbacks.jl")
include("execution.jl")
include("backends.jl")
include("amrex_helpers.jl")
include("distributed.jl")
include("basis.jl")
include("benchmarks.jl")
include("benchmark_io.jl")

export init, solve, solve!, step!
export AbstractPlasmaProblem, AbstractPlasmaSimulation, AbstractCoupledSimulation,
    AbstractPlasmaGrid, AbstractAMReXGrid
export primary_solver, secondary_solver, couple!, regrid_coupled!, reallocate_fields!
export mark_pic_region!, extract_pic_coupling_state!, inject_pic_feedback!
export amr_core, ndim_spatial, is_fake_1d, is_fake_2d, register_refine_shape!
export cell_volume, inv_cell_volume, total_spatial_cells
export update_cell_status!, update_node_status!, mark_refined_cells!, rebuild_status_masks!,
    mark_region_bits!, sync_region_bits!
export AbstractPlasmaUnits, AbstractUnitSystem, AbstractPlasmaSpecies, AbstractObstacle, AbstractGeoShape
export AbstractCallback, AbstractTimedObject
export simulation_time, simulation_step, grid, units
export timer, reset_timer!, print_timer
export Bit
export signed_distance, contains_point, surface_normal, bounding_box, in_expanded_buffer, geo_shape
export ShapeQuery, shape_query, bounding_radius, TriangleMeshShape, load_triangle_mesh
export BoxShape, SphereShape, CylinderShape, EllipsoidShape, ShellShape
export ParaboloidShape, CustomSDFShape, UnionShape, IntersectionShape, DifferenceShape, ComplementShape
export AbstractRegionDetector, DynamicRegionShape, set_boxes!
export NormalizedUnits, HermiteUnits, HybridUnits, MhdUnits, PlanetaryMhdUnits
export PhysicalUnits, PICUnits, PlanetaryUnits
export QUANTITY_KINDS, unit_scale, convert_units, IonSpecies, to_code, to_physical, code_speed_of_light, si2no_factors
export AbstractMagneticField, NullField, UniformField, Dipole,
    SphericalHarmonicField, SphericalHarmonicWorkspace, CurrentLoopAnalytic,
    CompositeField, ScaledField, TransformedField, evaluate!
export to_normalized_velocity, to_si_velocity, to_normalized_length, to_si_length
export to_normalized_time, to_si_time, to_normalized_B, to_si_B
export to_normalized_E, to_si_E, to_normalized_density, to_si_density
export initialize_callback!, finalize_callback!
export @optional_timeit, @_cpu_batch, @_fast_bcast!, @_fma, _host_array, _IN_CPU_BATCH
export device_workspace, allocate_backend, pinned_buffer, stage_to_host!,
    sync_array_stream!, sync_backend, device_kind, cuda_backend, bind_local_gpu!
export amrex_mf_descriptor, amrex_mf_descriptor_and_dims, clear_amrex_descriptor_cache!,
    with_amrex_stream, parallel_for_cells!
export compute_process_dims, comm_rank, comm_size, local_comm_rank, local_comm_size,
    comm_split, mpi_has_cuda, mpi_barrier,
    global_reduce, global_reduce!, mpi_p2p_exchange!, mpi_waitall!,
    SimulatedCluster, SimulatedMPIComm, SimulatedMPIRequest,
    make_simulated_comms, run_simulated_ranks
export GLLBasis, GLLBasis4, GLLMortar
export gll_basis, gll_basis4, gll_basis_nodes, gll_basis_degree, gll_mortar, gll_nodes_weights
export node_index_1d, node_index_2d, node_index_3d, cell_node_coord, spatial_node_weights
export AbstractModelTier, IdealMHDTier, HallMHDTier, AnisoMHDTier,
    MultiFluid5MTier, MultiFluid6MTier, MultiFluid10MTier,
    HybridKineticTier, FullKineticTier, CoupledTier
export ModelCapabilities, model_capabilities, tier_from_symbol, tier_symbol
export AbstractBenchmarkSpec, CircularAlfvenSpec, WhistlerWaveSpec, IawLandauSpec,
    PcaiSpec, BrioWuShockSpec, GemReconnectionSpec, ForceFreeReconnectionSpec,
    ScaledMagnetosphere2DSpec, OrszagTang2DSpec, LandauDamping1DSpec,
    TwoStream1DSpec, LunarWake2DSpec
export spec_case_id, benchmark_spec, spec_to_dict, spec_from_dict
export solver_scales, thermal_speed_code
export shielded_line_dipole_delta_B, magnetosphere_sw_taper, harris_sheet_equilibrium,
    force_free_equilibrium, orszag_tang_ic, lunar_wake_ic
export BenchmarkResult, write_benchmark_result, read_benchmark_result, import_legacy_magnetosphere_snapshot

@setup_workload begin
    @compile_workload begin
        s = Bit.set_owner(Int32(0))
        s = Bit.set_body(s)
        s = Bit.set_pic_active(s)
        _ = Bit.is_leaf(s)
        _ = Bit.is_true_leaf(s)
        _ = Bit.is_pic_active(s)
        _ = Bit.has_bit(Bit.SOLID | Bit.BOUNDARY, Bit.BOUNDARY)
        _ = Bit.clear_bit(Bit.SOLID | Bit.BOUNDARY, Bit.SOLID)
        to = TimerOutput()
        reset_timer!(to)
        for sh in (
                BoxShape((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0)),
                SphereShape((0.0, 0.0, 0.0), 1.0),
                ShellShape((0.0, 0.0, 0.0), 0.5, 1.0),
                CylinderShape(1.0, 1.0),
                EllipsoidShape(1.0, 0.8, 0.9),
            )
            _ = signed_distance(sh, 1.5, 0.2, -0.3)
            _ = contains_point(sh, 0.1, 0.1, 0.1)
            _ = contains_point(sh, 0.1, 0.1, 0.1, 2)
            _ = surface_normal(sh, 1.5, 0.2, -0.3)
            _ = bounding_box(sh)
            _ = bounding_radius(sh)
            _ = shape_query(sh, 1.5, 0.2, -0.3)
            _ = in_expanded_buffer(sh, 1.1, 0.2, 0.0, 0.25, 2)
        end
        nu = NormalizedUnits()
        _ = to_code(nu, :length, 1.0)
        hu = HybridUnits()
        _ = to_code(hu, 1.0, :length)
        hmu = HermiteUnits()
        _ = to_code(hmu, 1.0, :length)
        mu = MhdUnits()
        _ = to_code(mu, 1.0, :length)
        _ = device_kind(nothing)
        _ = compute_process_dims(4, 2)
        buf = zeros(Float64, 8)
        @_cpu_batch for i in 1:8
            buf[i] = Float64(i)
        end
        for P in (1, 2, 3, 4, 5)
            b = gll_basis(Val(P), Float64)
            _ = gll_mortar(Val(P), Float64)
            _ = spatial_node_weights(b, Val(1))
            _ = spatial_node_weights(b, Val(2))
            _ = spatial_node_weights(b, Val(3))
        end
        b4 = gll_basis4(Float64)
        _ = gll_basis_degree(3, Float64)
        _ = gll_mortar(b4)
        _ = node_index_1d(1)
        _ = node_index_2d(2, 3, 4)
        _ = node_index_3d(2, 3, 4, 4)
        _ = cell_node_coord(0.0, 0.5, b4.ξ[1])
    end
end

end # module LingXiaoBase
