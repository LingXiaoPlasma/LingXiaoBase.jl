using Test
using AMReX: AMReX
using Aqua
using KernelAbstractions: KernelAbstractions, CPU
using LinearAlgebra: I, diagm, norm
using LingXiaoBase
using StaticArrays
using TimerOutputs
using Unitful

function _inner_cpu_batch_helper!(out, i)
    @_cpu_batch for j in 1:1
        out[i] = Float64(i * j)
    end
    return nothing
end

function _fast_bcast_alloc_test!(dst, a, b)
    @_fast_bcast!(dst, dst .= a .+ 2.0 .* b)
    return @allocated begin
        @_fast_bcast!(dst, dst .= a .+ 2.0 .* b)
    end
end

# Weighted sum of all inputs into the first array, for any number of MultiFabs
@inline function _cells_test_op(i, j, k, out, rest_and_params...)
    ins, a = Base.front(rest_and_params), last(rest_and_params)
    vals = map(arr -> @inbounds(arr[i, j, k, 1]), ins)
    @inbounds out[i, j, k, 1] = +(a * (i + 100 * j + 10_000 * k), vals...)
    return nothing
end
function _alloc_parallel_for_cells(on, mfs, params, ng)
    parallel_for_cells!(_cells_test_op, on, mfs, params; nghost = ng)
    return @allocated parallel_for_cells!(_cells_test_op, on, mfs, params; nghost = ng)
end

_const_to_code_len(u, x) = to_code(u, :length, x)
_const_to_code_temp(u, x) = to_code(u, :temperature, x)
_const_to_code_val_len(u, x) = to_code(u, x, :length)
_const_to_phys_len(u, x) = to_physical(u, :length, x)
_const_to_phys_len_u(u, x) = to_physical(u, :length, x, u"km")
_cpd_2d(nr, gN) = compute_process_dims(nr, 2, gN)
_cpd_3d(nr, gN) = compute_process_dims(nr, 3, gN)

_alloc_gll_basis(::Val{P}, ::Type{FT}) where {P, FT} = (gll_basis(Val(P), FT); @allocated gll_basis(Val(P), FT))
_alloc_gll_mortar(::Val{P}, ::Type{FT}) where {P, FT} = (gll_mortar(Val(P), FT); @allocated gll_mortar(Val(P), FT))
_alloc_gll_nw(::Val{P}, ::Type{FT}) where {P, FT} = (gll_nodes_weights(Val(P), FT); @allocated gll_nodes_weights(Val(P), FT))
_alloc_spatial_w(b, ::Val{ND}, norm::Bool) where {ND} = (spatial_node_weights(b, Val(ND); normalize = norm); @allocated spatial_node_weights(b, Val(ND); normalize = norm))
_const_gll_int(::Type{FT}) where {FT} = gll_basis(4, FT)
_const_gll_deg(::Type{FT}) where {FT} = gll_basis_degree(3, FT)
_const_gll_nod(::Type{FT}) where {FT} = gll_basis_nodes(4, FT)
_const_mortar_int(::Type{FT}) where {FT} = gll_mortar(4, FT)

struct _MockDeviceDenseVector{T} <: DenseVector{T}
    host_data::Vector{T}
end
Base.size(v::_MockDeviceDenseVector) = size(v.host_data)
Base.IndexStyle(::Type{<:_MockDeviceDenseVector}) = IndexLinear()
Base.getindex(v::_MockDeviceDenseVector, i::Int) = error("scalar getindex called on _MockDeviceDenseVector")
Base.setindex!(v::_MockDeviceDenseVector, x, i::Int) = error("scalar setindex! called on _MockDeviceDenseVector")
Base.pointer(::_MockDeviceDenseVector) = error("host pointer() called on non-host DenseArray!")
Base.unsafe_convert(::Type{Ptr{T}}, ::_MockDeviceDenseVector{T}) where {T} =
    error("host unsafe_convert(Ptr) called on non-host DenseArray!")
Base.copyto!(dst::Vector{T}, src::_MockDeviceDenseVector{T}) where {T} = (copyto!(dst, src.host_data); dst)
Base.copyto!(dst::_MockDeviceDenseVector{T}, src::Vector{T}) where {T} = (copyto!(dst.host_data, src); dst)
Base.copyto!(dst::Vector{T}, doffs::Integer, src::_MockDeviceDenseVector{T}, soffs::Integer, n::Integer) where {T} =
    (copyto!(dst, doffs, src.host_data, soffs, n); dst)
Base.copyto!(dst::_MockDeviceDenseVector{T}, doffs::Integer, src::Vector{T}, soffs::Integer, n::Integer) where {T} =
    (copyto!(dst.host_data, doffs, src, soffs, n); dst)
Base.copyto!(dst::_MockDeviceDenseVector{T}, doffs::Integer, src::_MockDeviceDenseVector{T}, soffs::Integer, n::Integer) where {T} =
    (copyto!(dst.host_data, doffs, src.host_data, soffs, n); dst)
KernelAbstractions.get_backend(::_MockDeviceDenseVector) = CPU()

@testset "LingXiaoBase.jl" begin
    @testset "Code Quality & Hygiene (Aqua.jl)" begin
        Aqua.test_all(
            LingXiaoBase;
            ambiguities = true,
            piracies = true,
            stale_deps = true,
            deps_compat = (check_extras = false,),
        )
    end

    @testset "CommonSolve verbs & abstract hierarchy" begin
        struct DummyProb <: AbstractPlasmaProblem end
        struct DummyUnit <: AbstractPlasmaUnits end
        mutable struct DummyGrid <: AbstractPlasmaGrid{2} end
        mutable struct DummySim <: AbstractPlasmaSimulation
            time::Float64
            step::Int
            grid::DummyGrid
            units::DummyUnit
        end

        sim = DummySim(1.25, 4, DummyGrid(), DummyUnit())
        @test ndim_spatial(DummyGrid()) == 2
        @test simulation_time(sim) == 1.25
        @test simulation_step(sim) == 4
        @test grid(sim) === sim.grid
        @test units(sim) === sim.units

        for f in (init, solve, solve!, step!)
            @test f isa Function
        end
    end

    @testset "AbstractTimedObject" begin
        struct TimedBox <: AbstractTimedObject
            timer::TimerOutput
        end
        tb = TimedBox(TimerOutput())
        @test timer(tb) === tb.timer
        TimerOutputs.@timeit timer(tb) "work" begin
            sum(1:10)
        end
        io = IOBuffer()
        print_timer(io, tb)
        @test occursin("work", String(take!(io)))
        reset_timer!(tb)
    end

    @testset "Bit status masks (Int32 & UInt32)" begin
        s = Int32(0)
        s = Bit.set_owner(s)
        @test Bit.is_owner(s)
        @test Bit.is_leaf(s)
        s = Bit.set_kinetic_active(s)
        @test Bit.is_kinetic_active(s) && Bit.is_pic_active(s)
        s = Bit.set_kinetic_buffer(s)
        @test Bit.is_kinetic_buffer(s) && Bit.is_pic_buffer(s)
        s = Bit.remove_kinetic_active(Bit.remove_kinetic_buffer(s))
        @test !Bit.is_kinetic_active(s) && !Bit.is_kinetic_buffer(s)
        @test Bit.is_true_leaf(s)
        s = Bit.set_body(s)
        @test Bit.is_leaf(s)
        @test !Bit.is_true_leaf(s)
        s = Bit.set_refined(s)
        @test !Bit.is_leaf(s)
        s = Bit.set_pic_active(s)
        @test Bit.is_pic_active(s)
        s = Bit.remove_pic_active(s)
        @test !Bit.is_pic_active(s)

        m = Bit.NONE
        m = Bit.set_bit(m, Bit.GAS_SOURCE)
        @test Bit.is_gas_source(m)
        @test Bit.is_fluid(m)
        @test Bit.is_true_leaf(m)
        m = Bit.set_bit(m, Bit.GHOST)
        @test Bit.is_leaf(m)
        @test !Bit.is_true_leaf(m)
        m = Bit.set_bit(m, Bit.SOLID)
        @test Bit.is_solid(m)
        @test !Bit.is_fluid(m)
        m = Bit.clear_bit(m, Bit.SOLID)
        @test Bit.is_fluid(m)

        # Generic Signed (Int64) & Unsigned (UInt64) bit operations
        s64 = Int64(0)
        s64 = Bit.set_owner(s64)
        @test s64 isa Int64
        @test Bit.is_owner(s64)
        @test Bit.is_leaf(s64)
        @test Bit.is_true_leaf(s64)
        s64 = Bit.set_body(s64)
        @test Bit.is_leaf(s64) && !Bit.is_true_leaf(s64)
        s64 = Bit.set_refined(s64)
        @test !Bit.is_leaf(s64)

        m64 = UInt64(0)
        m64 = Bit.set_bit(m64, Bit.SOLID)
        @test m64 isa UInt64
        @test Bit.is_solid(m64) && !Bit.is_fluid(m64)
        @test Bit.is_true_leaf(m64)
        m64 = Bit.set_bit(m64, Bit.REFINED)
        @test !Bit.is_leaf(m64) && !Bit.is_true_leaf(m64)
    end

    @testset "AbstractGeoShape & Concrete SDF Shapes" begin
        struct UnitSphere <: AbstractGeoShape end
        LingXiaoBase.signed_distance(::UnitSphere, x, y, z) = hypot(x, y, z) - 1.0
        sh = UnitSphere()
        @test signed_distance(sh, 0.0, 0.0, 0.0) ≈ -1.0
        @test contains_point(sh, SVector(0.5, 0.0, 0.0))
        @test !contains_point(sh, 2.0, 0.0, 0.0)
        n = surface_normal(sh, 1.0, 0.0, 0.0)
        @test n ≈ SVector(1.0, 0.0, 0.0) atol = 1.0e-5

        box = BoxShape((-1.0, -2.0, -3.0), (1.0, 2.0, 3.0))
        @test box.lo == (-1.0, -2.0, -3.0)
        @test box.hi == (1.0, 2.0, 3.0)
        @test signed_distance(box, 0.0, 0.0, 0.0) ≈ -1.0
        @test signed_distance(box, 2.0, 0.0, 0.0) ≈ 1.0
        @test contains_point(box, 0.5, 1.5, 10.0, 2)
        @test !contains_point(box, 0.5, 1.5, 10.0, 3)

        sph = SphereShape(1.5)
        @test signed_distance(sph, 2.5, 0.0, 0.0) ≈ 1.0
        @test contains_point(sph, 1.0, 0.0, 10.0, 2)

        shell = ShellShape(0.5, 1.5)
        @test signed_distance(shell, 1.0, 0.0, 0.0) ≈ -0.5
        @test !contains_point(shell, 0.2, 0.0, 0.0, 3)
        @test contains_point(shell, 1.0, 0.0, 0.0, 3)

        cyl = CylinderShape(1.0, 2.0)
        @test signed_distance(cyl, 0.0, 0.0, 0.0) ≈ -1.0
        @test signed_distance(cyl, 0.0, 0.0, 3.0) ≈ 1.0

        ell = EllipsoidShape(2.0, 1.0, 1.0)
        @test signed_distance(ell, 0.0, 0.0, 0.0) ≈ -1.0
        @test !contains_point(ell, 2.5, 0.0, 0.0)

        par = ParaboloidShape(SVector(1.0, 0.0, 0.0), 0.5)
        @test signed_distance(par, 0.0, 0.0, 0.0) ≈ -1.0
        @test signed_distance(par, 2.0, 0.0, 0.0) ≈ 1.0
        @test bounding_box(par) === nothing

        par_cap = ParaboloidShape((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 1.0, 1.0, 4.0)
        @test_throws ArgumentError ParaboloidShape((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 1.0, 0.0, 4.0)
        @test_throws ArgumentError ParaboloidShape((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 1.0, 2.0, 4.0)
        @test contains_point(par_cap, 2.0, 0.5, 0.0, 3)
        @test !contains_point(par_cap, -0.5, 0.0, 0.0, 3)
        @test !contains_point(par_cap, 4.5, 0.0, 0.0, 3)
        bb_par = bounding_box(par_cap)
        @test bb_par !== nothing
        @test bb_par[1][1] ≈ 0.0 && bb_par[2][1] ≈ 4.0
        @test bb_par[1][2] ≈ -2.0 && bb_par[2][2] ≈ 2.0

        cyl_inf = CylinderShape((0.0, 0.0, 0.0), 1.0; axis = :y)
        @test contains_point(cyl_inf, 0.5, 100.0, 0.0)
        @test !contains_point(cyl_inf, 1.5, 0.0, 0.0)
        @test bounding_box(cyl_inf) === nothing
        @test surface_normal(cyl_inf, 2.0, 5.0, 0.0) ≈ SVector(1.0, 0.0, 0.0)

        # Rotated cylinder bounding box & analytical normals
        cyl_rot = CylinderShape(SVector(1.0, -1.0, 0.5), 1.0, 2.0; axis = SVector(1.0, 1.0, 0.0))
        bb_rot = bounding_box(cyl_rot)
        @test bb_rot !== nothing
        @test bb_rot[1] ≈ SVector(1.0 - 3 / sqrt(2), -1.0 - 3 / sqrt(2), -0.5)
        @test bb_rot[2] ≈ SVector(1.0 + 3 / sqrt(2), -1.0 + 3 / sqrt(2), 1.5)

        u = UnionShape(SphereShape((-1.0, 0.0, 0.0), 0.5), SphereShape((1.0, 0.0, 0.0), 0.5))
        @test contains_point(u, -1.0, 0.0, 0.0)
        @test contains_point(u, 1.0, 0.0, 0.0)
        @test !contains_point(u, 0.0, 0.0, 0.0)
        @test contains_point(u, -1.0, 0.0, 10.0, 2)
        @test bounding_box(u) == (SVector(-1.5, -0.5, -0.5), SVector(1.5, 0.5, 0.5))

        inter = IntersectionShape(BoxShape((-1.0, -1.0, -1.0), (1.0, 1.0, 1.0)), SphereShape(1.2))
        @test contains_point(inter, 0.5, 0.5, 0.5, 3)
        @test !contains_point(inter, 0.9, 0.9, 0.9, 3)
        @test bounding_box(inter) == (SVector(-1.0, -1.0, -1.0), SVector(1.0, 1.0, 1.0))

        diff_sh = DifferenceShape(SphereShape(1.5), SphereShape(0.5))
        @test !contains_point(diff_sh, 0.0, 0.0, 0.0)
        @test contains_point(diff_sh, 1.0, 0.0, 0.0)
        @test surface_normal(diff_sh, 0.3, 0.0, 0.0) ≈ SVector(-1.0, 0.0, 0.0)
        @test bounding_box(diff_sh) == (SVector(-1.5, -1.5, -1.5), SVector(1.5, 1.5, 1.5))

        comp = ComplementShape(SphereShape(1.0))
        @test signed_distance(comp, 0.0, 0.0, 0.0) ≈ 1.0
        @test surface_normal(comp, 2.0, 0.0, 0.0) ≈ SVector(-1.0, 0.0, 0.0)
        @test bounding_box(comp) === nothing

        cs = CustomSDFShape((x, y, z) -> x - 0.5)
        @test contains_point(cs, 0.0, 0.0, 0.0)
        @test contains_point(cs, 0.0, 0.0, 10.0, 2)
        @test in_expanded_buffer(box, 1.2, 0.0, 10.0, 0.3, 2)
        @test !in_expanded_buffer(box, 1.4, 0.0, 0.0, 0.3, 3)
        @test in_expanded_buffer(sph, 1.7, 0.0, 10.0, 0.3, 2)
        @test in_expanded_buffer(cyl, 1.2, 0.0, 0.0, 0.3, 3)

        # Verify analytical normals match high-precision central FD across Float64 and Float32
        fd_normal(sh, x, y, z; h = 1.0e-6) = begin
            gx = (signed_distance(sh, x + h, y, z) - signed_distance(sh, x - h, y, z)) / (2h)
            gy = (signed_distance(sh, x, y + h, z) - signed_distance(sh, x, y - h, z)) / (2h)
            gz = (signed_distance(sh, x, y, z + h) - signed_distance(sh, x, y, z - h)) / (2h)
            v = SVector(gx, gy, gz)
            v / hypot(v[1], v[2], v[3])
        end
        for (sh, pt) in (
                (box, (1.5, 2.5, 0.5)),
                (box, (0.2, 1.8, 0.1)),
                (sph, (1.2, -0.7, 0.4)),
                (shell, (0.6, 0.1, 0.0)),
                (shell, (1.8, -0.4, 0.3)),
                (cyl, (1.4, 0.3, 2.5)),
                (cyl, (0.3, 0.2, 2.5)),
                (cyl_rot, (2.2, 0.3, 0.9)),
                (par, (1.5, 0.8, -0.4)),
                (par_cap, (4.3, 0.4, -0.3)),
                (u, (-1.6, 0.2, 0.1)),
            )
            @test surface_normal(sh, pt...) ≈ fd_normal(sh, pt...) atol = 1.0e-7
        end
        # Ellipsoid normal is perpendicular to the level set F(x)=const
        ell_n = surface_normal(ell, 2.0, 0.5, -0.3)
        @test hypot(ell_n[1], ell_n[2], ell_n[3]) ≈ 1.0
        ell_g = SVector(2.0 / 4.0, 0.5, -0.3)
        @test ell_n ≈ ell_g / hypot(ell_g[1], ell_g[2], ell_g[3])
        @test surface_normal(ell, 0.0, 0.0, 0.0) == SVector(1.0, 0.0, 0.0)

        # Float32 precision-aware checks across all constructors & heterogeneous tuples
        sph32 = SphereShape(1.5f0)
        sph32_c = SphereShape((0.0f0, 0.0f0, 0.0f0), 1.5f0)
        sph32_sv = SphereShape(SVector(0.0f0, 0.0f0, 0.0f0), 1.5f0)
        box32 = BoxShape(0.0f0, 0.0f0, 0.0f0, 1.0f0, 2.0f0, 3.0f0)
        box32_lh = BoxShape((-1.0f0, -2.0f0, -3.0f0), (1.0f0, 2.0f0, 3.0f0))
        box_het = BoxShape((-1, -2.0f0, -3), (1.0f0, 2, 3))
        cyl32 = CylinderShape(1.0f0)
        cyl32_fin = CylinderShape((0.0f0, 0.0f0, 0.0f0), 1.0f0, 2.0f0)
        cyl32_inf = CylinderShape((0.0f0, 0.0f0, 0.0f0), 1.0f0)
        shell32 = ShellShape(0.5f0, 1.5f0)
        shell32_t = ShellShape((0.0f0, 0.0f0, 0.0f0), 0.5f0, 1.5f0)
        shell32_sv = ShellShape(SVector(0.0f0, 0.0f0, 0.0f0), 0.5f0, 1.5f0)
        ell32 = EllipsoidShape(2.0f0, 1.0f0, 1.0f0)
        par32 = ParaboloidShape((0.0f0, 0.0f0, 0.0f0), (1.0f0, 0.0f0, 0.0f0), 1.0f0, 1.0f0, 4.0f0)
        @test sph32 isa SphereShape{Float32} && sph32_c isa SphereShape{Float32} && sph32_sv isa SphereShape{Float32}
        @test box32 isa BoxShape{Float32} && box32_lh isa BoxShape{Float32} && box_het isa BoxShape{Float32}
        @test cyl32 isa CylinderShape{Float32} && cyl32_fin isa CylinderShape{Float32} && cyl32_inf isa CylinderShape{Float32}
        @test shell32 isa ShellShape{Float32} && shell32_t isa ShellShape{Float32} && shell32_sv isa ShellShape{Float32}
        @test ell32 isa EllipsoidShape{Float32} && par32 isa ParaboloidShape{Float32}
        @test surface_normal(sph32, 2.0f0, 0.0f0, 0.0f0) === SVector{3, Float32}(1.0f0, 0.0f0, 0.0f0)
        @test surface_normal(box32, 2.0f0, 0.5f0, 0.0f0) === SVector{3, Float32}(1.0f0, 0.0f0, 0.0f0)
        @test eltype(surface_normal(ell32, 2.0f0, 0.5f0, 0.0f0)) === Float32
        @test contains_point(sph32, (0.5f0, 0.0f0, 0.0f0))
        @test @inferred(signed_distance(box32, (0.0f0, 0.0f0, 0.0f0))) isa Float32

        # Zero allocations for all isbits operations (including 4-arg contains_point & UnionShape in_expanded_buffer)
        for sh in (box, sph, shell, cyl, ell, par_cap, u, inter, diff_sh)
            @test (@allocated signed_distance(sh, 1.5, 0.2, -0.3)) == 0
            @test (@allocated contains_point(sh, 0.5, 0.2, 0.0)) == 0
            @test (@allocated contains_point(sh, 0.5, 0.2, 0.0, 2)) == 0
            @test (@allocated surface_normal(sh, 1.5, 0.2, -0.3)) == 0
            @test (@allocated bounding_box(sh)) == 0
            @test (@allocated in_expanded_buffer(sh, 1.1, 0.2, 0.0, 0.25, 2)) == 0
        end
        @test in_expanded_buffer(u, -1.6, 0.0, 0.0, 0.25)
        @test (@allocated in_expanded_buffer(u, -1.6, 0.0, 0.0, 0.25)) == 0
        @test @inferred((s -> s.lo)(box)) == (-1.0, -2.0, -3.0)

        @testset "shape_query & bounding_radius" begin
            # SphereShape
            qs = shape_query(sph, 2.5, 0.0, 0.0, 3)
            @test qs.signed_dist ≈ 1.0
            @test qs.normal ≈ SVector(1.0, 0.0, 0.0)
            @test qs.closest ≈ SVector(1.5, 0.0, 0.0)
            @test bounding_radius(sph) ≈ 1.5

            # BoxShape (outside, inside, corner)
            qb_in = shape_query(box, 0.7, 0.1, 0.2, 3)
            @test qb_in.signed_dist ≈ -0.3
            @test qb_in.normal ≈ SVector(1.0, 0.0, 0.0)
            @test qb_in.closest ≈ SVector(1.0, 0.1, 0.2)
            qb_out = shape_query(box, 2.0, 3.0, 0.0, 3)
            @test qb_out.signed_dist ≈ hypot(1.0, 1.0)
            @test qb_out.closest ≈ SVector(1.0, 2.0, 0.0)
            @test qb_out.normal ≈ SVector(1.0, 1.0, 0.0) / sqrt(2.0)

            # EllipsoidShape exact Newton-bisection closest point
            ell_t = EllipsoidShape(2.0, 1.0, 0.5)
            for pt in (
                    (2.5, 0.4, 0.2),
                    (-1.2, 0.8, -0.4),
                    (0.5, 0.2, 0.1),
                    (0.0, 0.0, 0.0),
                    (0.4, 0.3, 0.0),  # degenerate shortest-axis interior plane z == 0
                )
                qe = shape_query(ell_t, pt..., 3)
                q = qe.closest
                @test (q[1] / 2.0)^2 + (q[2] / 1.0)^2 + (q[3] / 0.5)^2 ≈ 1.0 atol = 1.0e-11
                @test abs(qe.signed_dist) ≈ norm(SVector(pt...) - q) atol = 1.0e-11
                if pt != (0.0, 0.0, 0.0)
                    g = SVector(q[1] / 4.0, q[2], q[3] / 0.25)
                    ghat = g / norm(g)
                    @test qe.normal ≈ ghat atol = 1.0e-10
                end
            end
            @test bounding_radius(ell_t, nothing, 3) ≈ 2.0
            @test bounding_radius(ell_t, nothing, 2) ≈ 2.0

            # CylinderShape (3D + 2D)
            qc_side = shape_query(cyl, 2.0, 0.0, 0.5, 3)
            @test qc_side.signed_dist ≈ 1.0
            @test qc_side.normal ≈ SVector(1.0, 0.0, 0.0)
            @test qc_side.closest ≈ SVector(1.0, 0.0, 0.5)
            qc_cap = shape_query(cyl, 0.5, 0.0, 2.5, 3)
            @test qc_cap.signed_dist ≈ 0.5
            @test qc_cap.normal ≈ SVector(0.0, 0.0, 1.0)
            @test qc_cap.closest ≈ SVector(0.5, 0.0, 2.0)
            cyl_short = CylinderShape((0.0, 0.0, 0.0), 1.0, 0.2; axis = :z)
            qc_2d = shape_query(cyl_short, 0.4, 0.0, 0.0, 2)
            @test qc_2d.signed_dist ≈ -0.6
            @test qc_2d.normal ≈ SVector(1.0, 0.0, 0.0)

            # CSG exposed-boundary march guard (overlapping union + subtracted cavity)
            lobe1 = SphereShape((0.0, -0.5, 0.0), 0.7)
            lobe2 = EllipsoidShape((0.0, 0.5, 0.0), (0.85, 0.55, 0.7))
            cavity = CylinderShape((0.55, 0.0, 0.0), 0.35, 2.0; axis = :z)
            csg = DifferenceShape(UnionShape(lobe1, lobe2), cavity)
            q_csg = shape_query(csg, 0.0, 0.0, 0.0, 2)
            @test q_csg.signed_dist < 0.0
            @test signed_distance(
                csg, q_csg.closest[1] + 1.0e-4 * q_csg.normal[1],
                q_csg.closest[2] + 1.0e-4 * q_csg.normal[2], 0.0, 2
            ) > 0.0

            # 0 B allocation checks for shape_query on isbits shapes
            for sh in (box, sph, shell, cyl, ell_t, par_cap, csg)
                _ = shape_query(sh, 1.5, 0.2, -0.3, 3)
                @test (@allocated shape_query(sh, 1.5, 0.2, -0.3, 3)) == 0
                @test (@allocated shape_query(sh, 0.3, 0.2, 0.0, 2)) == 0
            end
        end

        @testset "TriangleMeshShape (.obj, ASCII/binary .stl, BVH 3D & 2D slice)" begin
            mktempdir() do tmpdir
                # 1. Unit cube OBJ with quad faces + inward winding to test fan triangulation & auto-flip
                obj_path = joinpath(tmpdir, "cube.obj")
                open(obj_path, "w") do io
                    for (x, y, z) in (
                            (-0.5, -0.5, -0.5), (0.5, -0.5, -0.5),
                            (0.5, 0.5, -0.5), (-0.5, 0.5, -0.5),
                            (-0.5, -0.5, 0.5), (0.5, -0.5, 0.5),
                            (0.5, 0.5, 0.5), (-0.5, 0.5, 0.5),
                        )
                        println(io, "v $x $y $z")
                    end
                    # Reverse bottom/top winding intentionally so total signed volume < 0
                    println(io, "f 1 2 3 4")
                    println(io, "f 5 8 7 6")
                    println(io, "f 1 5 6 2")
                    println(io, "f 2 6 7 3")
                    println(io, "f 3 7 8 4")
                    println(io, "f 4 8 5 1")
                end
                mesh_obj = @test_logs (:warn, r"inward winding") load_triangle_mesh(
                    obj_path; scale = 2.0, center = (1.0, 0.0, 0.0), rot_deg = (0.0, 0.0, 0.0),
                )
                @test length(mesh_obj.vertices) == 8
                @test length(mesh_obj.triangles) == 12
                @test contains_point(mesh_obj, 1.0, 0.0, 0.0, 3)
                @test !contains_point(mesh_obj, 2.5, 0.0, 0.0, 3)
                qm_out = shape_query(mesh_obj, 3.0, 0.0, 0.0, 3)
                @test qm_out.signed_dist ≈ 1.0 atol = 1.0e-12
                @test qm_out.normal ≈ SVector(1.0, 0.0, 0.0) atol = 1.0e-12
                @test qm_out.closest ≈ SVector(2.0, 0.0, 0.0) atol = 1.0e-12
                qm_in = shape_query(mesh_obj, 1.7, 0.1, -0.1, 3)
                @test qm_in.signed_dist ≈ -0.3 atol = 1.0e-12
                @test qm_in.normal ≈ SVector(1.0, 0.0, 0.0) atol = 1.0e-12
                # 2D slice at z = 0 is [-0, 2] x [-1, 1]
                qm_2d = shape_query(mesh_obj, 1.7, 0.2, 0.0, 2)
                @test qm_2d.signed_dist ≈ -0.3 atol = 1.0e-12
                @test qm_2d.normal ≈ SVector(1.0, 0.0, 0.0) atol = 1.0e-12
                @test !contains_point(mesh_obj, -0.5, 0.0, 0.0, 2)
                @test contains_point(mesh_obj, 1.0, 0.5, 0.0, 2)

                # Zero heap allocations on mesh 3D & 2D queries
                _ = shape_query(mesh_obj, 3.0, 0.0, 0.0, 3)
                @test (@allocated shape_query(mesh_obj, 3.0, 0.0, 0.0, 3)) == 0
                @test (@allocated shape_query(mesh_obj, 1.7, 0.2, 0.0, 2)) == 0
                @test (@allocated signed_distance(mesh_obj, 3.0, 0.0, 0.0, 3)) == 0
                @test (@allocated contains_point(mesh_obj, 1.0, 0.0, 0.0, 3)) == 0

                # 2. Binary STL starting with "solid " header + rotation
                bin_stl = joinpath(tmpdir, "cube_bin.stl")
                open(bin_stl, "w") do io
                    hdr = zeros(UInt8, 80)
                    prefix = codeunits("solid binary_cube")
                    hdr[1:length(prefix)] .= prefix
                    write(io, hdr)
                    write(io, htol(UInt32(length(mesh_obj.triangles))))
                    for tri in mesh_obj.triangles
                        for _ in 1:3
                            write(io, htol(Float32(0.0)))
                        end
                        for vi in tri
                            v = (mesh_obj.vertices[vi] - SVector(1.0, 0.0, 0.0)) * 0.5
                            write(io, htol(Float32(v[1])), htol(Float32(v[2])), htol(Float32(v[3])))
                        end
                        write(io, htol(UInt16(0)))
                    end
                end
                mesh_bin = load_triangle_mesh(bin_stl; rot_deg = (0.0, 0.0, 45.0))
                @test length(mesh_bin.vertices) == 8
                @test length(mesh_bin.triangles) == 12
                @test contains_point(mesh_bin, 0.65, 0.0, 0.0, 3)
                @test !contains_point(mesh_bin, 0.6, 0.6, 0.0, 3)

                # 3. ASCII STL
                ascii_stl = joinpath(tmpdir, "cube_ascii.stl")
                open(ascii_stl, "w") do io
                    println(io, "solid cube")
                    for tri in mesh_obj.triangles
                        println(io, "  facet normal 0 0 0")
                        println(io, "    outer loop")
                        for vi in tri
                            v = mesh_obj.vertices[vi]
                            println(io, "      vertex $(v[1]) $(v[2]) $(v[3])")
                        end
                        println(io, "    endloop")
                        println(io, "  endfacet")
                    end
                    println(io, "endsolid cube")
                end
                mesh_asc = load_triangle_mesh(ascii_stl)
                @test length(mesh_asc.vertices) == 8
                @test length(mesh_asc.triangles) == 12
                @test signed_distance(mesh_asc, 3.0, 0.0, 0.0, 3) ≈ 1.0 atol = 1.0e-12
            end
        end
    end

    @testset "AbstractCallback" begin
        struct NoOpCb <: AbstractCallback end
        cb = NoOpCb()
        @test initialize_callback!(cb, nothing) === nothing
        @test finalize_callback!(cb, nothing) === nothing
    end

    @testset "Plasma Unit Systems & Unitful Extension" begin
        nu = NormalizedUnits()
        @test to_code(nu, :number_density, 2.5) == 2.5
        @test to_code(nu, 2.5, :length) == 2.5
        @test_throws ArgumentError to_code(nu, 2.5, :bogus_kind)
        @test_throws ArgumentError to_physical(nu, 2.5, :velocity)
        @test_throws ArgumentError to_code(nu, :number_density, 5.0u"cm^-3")
        @test_throws ArgumentError to_code(nu, 1.0u"m", :length)
        @test_throws ArgumentError to_physical(nu, :length, 1.0)

        hu = HybridUnits(; B0 = 5.0e-9, n0 = 1.0e7)
        @test code_speed_of_light(hu) ≈ 2.99792458e8 / hu.vA rtol = 1.0e-12
        @test to_normalized_B(5.0e-9, hu) ≈ 1.0
        @test to_si_B(1.0, hu) ≈ 5.0e-9
        @test to_code(hu, hu.di, :length) ≈ 1.0
        @test to_physical(hu, 1.0, :velocity) ≈ hu.vA

        pu_mhd = PlanetaryMhdUnits(; R_planet = 6371.0u"km", n_ref = 1.0u"cm^-3", U_ref = 100.0u"km/s")
        @test code_speed_of_light(pu_mhd) ≈ pu_mhd.c_no
        @test to_code(pu_mhd, 6371.0u"km", :length) ≈ 1.0 rtol = 1.0e-12
        @test to_code(pu_mhd, 100.0u"km/s", :velocity) ≈ 1.0 rtol = 1.0e-12
        b_code = to_code(pu_mhd, 5.0u"nT", :magnetic)
        @test to_physical(pu_mhd, b_code, :magnetic) ≈ 5.0e-9 rtol = 1.0e-12

        hmu = HermiteUnits(; n0 = 1.0e7, wpe_wce = 2.0, mass_ratio = 25.0)
        @test hmu.wpe_wce ≈ 2.0
        @test hmu.mass_ratio ≈ 25.0
        @test to_code(hmu, hmu.L0 * 1.0u"m", :length) ≈ 1.0 rtol = 1.0e-12
        @test to_code(hmu, hmu.B0 * 1.0u"T", :magnetic) ≈ 1.0 rtol = 1.0e-12
        @test to_physical(hmu, 1.0, :electric) ≈ hmu.E0 rtol = 1.0e-12

        us = PlanetaryUnits(3389.5u"km"; c = 1.0e4u"km/s")
        @test code_speed_of_light(us) == 1.0
        @test @inferred(to_code(us, :length, 1.0u"km")) ≈ 1.0 / 3389.5
        @test to_physical(us, :length, 1.0, u"km") ≈ 3389.5u"km" rtol = 1.0e-12
        @test to_code(us, :temperature, 1.0u"eV") ≈ to_code(us, :temperature, 11604.518u"K") rtol = 1.0e-6
        @test to_physical(us, :temperature, to_code(us, :temperature, 2.0u"eV"), u"eV") ≈ 2.0u"eV" rtol = 1.0e-12
        @test_throws ArgumentError PhysicalUnits(; L = 1.0)

        # FLEKS normalization written out independently of `src/units.jl`
        for L0 in (1.0, 3389.5e3, 6.371e6, 7.1492e7)
            pu = @inferred PhysicalUnits(MhdUnits(; L0 = L0, rho0 = 5.0e-21, U0 = 4.0e5))
            mp, qe, c = 1.67262192369e-27, 1.602176634e-19, 299792458.0
            M0 = 1.0e7 * L0 * (mp / qe) * (mp / qe)
            rho0 = M0 / (L0 * L0 * L0)
            B0 = sqrt(1.0e-7 * rho0) * c
            Lcgs, Ucgs = 100.0 * L0, 100.0 * c
            J0 = sqrt(1000.0 * M0 * Lcgs) * Ucgs * Ucgs / (Lcgs * Lcgs * Lcgs) / (1.0e-5 * Ucgs)
            @test pu === PhysicalUnits(L0, c, L0 / c, M0, rho0, rho0 / mp, B0, c * B0, rho0 * c * c, J0, 1.0)
            @test pu === PhysicalUnits(; L = L0 * u"m")
        end
        @test_throws ArgumentError to_code(us, :number_density, 5.0)
        @test to_code(us, :velocity, 0) == 0.0

        # HybridUnits{Float32} accuracy and Unitful precision preservation
        hu32 = HybridUnits(; B0 = 5.0e-9, n0 = 1.0e7, T = Float32)
        @test hu32.vA ≈ Float32(hu.vA) rtol = 1.0f-6
        @test hu32.di ≈ Float32(hu.di) rtol = 1.0f-6
        @test _const_to_code_val_len(hu32, 1.0u"km") isa Float32
        @test @inferred(_const_to_code_val_len(hu32, 1.0u"km")) ≈ Float32(1000.0 / hu.di)

        # StaticVector returns SVector{N} and Tuple returns NTuple{N} with 0 allocations
        sv_q = SVector(1.0u"km", 2.0u"km", 3.0u"km")
        tup_q = (1.0u"km", 2.0u"km", 3.0u"km")
        @test @inferred(_const_to_code_len(us, sv_q)) isa SVector{3, Float64}
        @test @inferred(_const_to_code_len(us, tup_q)) isa NTuple{3, Float64}
        @test _const_to_code_len(us, sv_q) ≈ SVector(1.0, 2.0, 3.0) ./ 3389.5

        # Constant-propagated 0-alloc & type-stable Unitful conversions
        _const_to_code_len(us, 1.0u"km")
        _const_to_code_temp(us, 1.0u"eV")
        _const_to_code_val_len(pu_mhd, 1.0u"km")
        _const_to_code_val_len(hu32, 1.0u"km")
        _const_to_code_len(us, sv_q)
        _const_to_code_len(us, tup_q)
        _const_to_phys_len(us, 1.0)
        _const_to_phys_len_u(us, 1.0)
        @test @inferred(_const_to_code_len(us, 1.0u"km")) ≈ 1.0 / 3389.5
        @test @inferred(_const_to_phys_len(us, 1.0)) ≈ 3389.5e3u"m"
        @test @inferred(_const_to_phys_len_u(us, 1.0)) ≈ 3389.5u"km"
        @test (@allocated _const_to_code_len(us, 1.0u"km")) == 0
        @test (@allocated _const_to_code_temp(us, 1.0u"eV")) == 0
        @test (@allocated _const_to_code_val_len(pu_mhd, 1.0u"km")) == 0
        @test (@allocated _const_to_code_val_len(hu32, 1.0u"km")) == 0
        @test (@allocated _const_to_code_len(us, sv_q)) == 0
        @test (@allocated _const_to_code_len(us, tup_q)) == 0
        @test (@allocated _const_to_phys_len(us, 1.0)) == 0
        @test (@allocated _const_to_phys_len_u(us, 1.0)) == 0
    end

    @testset "Execution Macros & Host Staging" begin
        to = TimerOutput()
        @test @optional_timeit(nothing, "noop", 1 + 2) == 3
        @test @optional_timeit(to, "work", 3 + 4) == 7
        @test _host_array([1.0, 2.0]) == [1.0, 2.0]

        @test (@_fma 1.5 * 2.0 + 0.5) == fma(1.5, 2.0, 0.5)
        @test (@_fma 1.5 2.0 0.5) == fma(1.5, 2.0, 0.5)

        out = zeros(Float64, 16)
        @_cpu_batch for i in 1:16
            _inner_cpu_batch_helper!(out, i)
        end
        @test out == collect(1.0:16.0)

        dst = zeros(Float64, 64)
        a = ones(Float64, 64)
        b = fill(2.0, 64)
        allocs = _fast_bcast_alloc_test!(dst, a, b)
        @test dst == fill(5.0, 64)
        @test allocs == 0

        # Host SubArray fast broadcast is also 0-alloc
        vdst = view(dst, 1:32)
        va = view(a, 1:32)
        vb = view(b, 1:32)
        allocs_view = _fast_bcast_alloc_test!(vdst, va, vb)
        @test vdst == fill(5.0, 32)
        @test allocs_view == 0
    end

    @testset "Backend Services (Nothing & KA CPU)" begin
        for be in (nothing, CPU())
            ws = device_workspace(be, Float64, 4, 5)
            @test ws isa Matrix{Float64}
            @test size(ws) == (4, 5)
            @test all(iszero, ws)

            ws_t = device_workspace(be, Float64, (4, 5))
            @test ws_t isa Matrix{Float64} && size(ws_t) == (4, 5)

            ab = allocate_backend(be, Float32, 8)
            @test eltype(ab) === Float32
            @test length(ab) == 8

            ab_t = allocate_backend(be, Float32, (2, 4))
            @test eltype(ab_t) === Float32 && size(ab_t) == (2, 4)

            pin = pinned_buffer(be, Float64, 4, 5)
            pin_t = pinned_buffer(be, Float64, (4, 5))
            @test size(pin_t) == (4, 5)
            fill!(ws, 3.0)
            stage_to_host!(pin, ws)
            @test pin == fill(3.0, 4, 5)
            @test (@allocated stage_to_host!(pin, ws)) == 0
            vws = view(ws, :, :)
            stage_to_host!(pin, vws)
            @test (@allocated stage_to_host!(pin, vws)) == 0
            @test sync_backend(be) === nothing
            @test !isempty(device_kind(be))
            @test (@allocated device_kind(be)) == 0
        end
        @test size(pinned_buffer(Float32, (3, 4))) == (3, 4)
        @test_throws ErrorException cuda_backend()
    end

    @testset "Distributed Primitives & SimulatedMPIComm" begin
        @test compute_process_dims(4, 2, (16, 16)) == (2, 2)
        @test compute_process_dims(6, 3, (12, 12, 6)) == (2, 3, 1) || compute_process_dims(6, 3, (12, 12, 6)) == (3, 2, 1)
        @test @inferred(compute_process_dims(4, Val(1))) == (4,)
        @test @inferred(compute_process_dims(4, Val(2), (16, 16))) == (2, 2)
        @test @inferred(compute_process_dims(6, Val(3), (12, 12, 6))) isa NTuple{3, Int}
        @test @inferred(_cpd_2d(4, (16, 16))) == (2, 2)
        @test @inferred(_cpd_3d(6, (12, 12, 6))) isa NTuple{3, Int}
        @test (@allocated _cpd_2d(4, (16, 16))) == 0
        @test (@allocated _cpd_3d(6, (12, 12, 6))) == 0
        @test comm_rank(nothing) == 0
        @test comm_size(nothing) == 1
        @test local_comm_rank(nothing) == 0
        @test local_comm_size(nothing) == 1
        @test bind_local_gpu!() == -1
        @test [LingXiaoBase._select_local_gpu_id(r, 1) for r in 0:3] == [0, 0, 0, 0]
        @test [LingXiaoBase._select_local_gpu_id(r, 4) for r in 0:7] == [0, 1, 2, 3, 0, 1, 2, 3]
        @test_throws ArgumentError LingXiaoBase._select_local_gpu_id(0, 0)
        @test mpi_has_cuda(nothing) == false
        @test mpi_barrier(nothing) === nothing
        @test global_reduce(7.0, nothing) == 7.0
        @test global_reduce([1.0, 2.0], nothing) == [1.0, 2.0]
        arr_noop = [1.0, 2.0]
        @test global_reduce!(arr_noop, nothing) === arr_noop
        v_noop = view(arr_noop, 1:2)
        @test global_reduce!(v_noop, nothing) === v_noop

        comms = make_simulated_comms(4)
        for (i, c) in enumerate(comms)
            @test local_comm_rank(c) == i - 1
            @test local_comm_size(c) == 4
            @test bind_local_gpu!(c) == -1
        end
        results = run_simulated_ranks(comms) do comm
            rk = comm_rank(comm)
            nr = comm_size(comm)
            @assert nr == 4
            mpi_barrier(comm)
            s = global_reduce(Float64(rk + 1), +, comm)
            sc = global_reduce(ComplexF64(rk + 1, 1.0), +, comm)
            sv = global_reduce(SVector(1.0, Float64(rk)), +, comm)
            sm = global_reduce(SMatrix{2, 2, Float64}(rk, 1.0, 2.0, -Float64(rk)), +, comm)
            arr = [Float64(rk + 1), 1.0]
            global_reduce!(arr, +, comm)
            arr_ro = global_reduce(view([Float64(rk + 1), 2.0, 3.0], 1:2), +, comm)
            mv = MVector{2, Float64}(Float64(rk + 1), 2.0)
            global_reduce!(mv, +, comm)
            arr_sub = Float64[rk + 1, 99.0, 2.0]
            global_reduce!(view(arr_sub, 1:2:3), +, comm)
            sub = comm_split(comm, rk < 2 ? 0 : -1, rk)
            sub_size = sub === nothing ? 0 : comm_size(sub)
            peer = mod(rk + 1, nr)
            prev = mod(rk - 1, nr)
            rbuf = [zeros(Float64, 2)]
            mpi_p2p_exchange!([peer], [Float64[rk + 10, rk + 20]], [2], [prev], rbuf, [2], comm)
            rbuf32 = [zeros(Float32, 2)]
            mpi_p2p_exchange!(Int32[peer], [Float32[rk + 10, rk + 20]], Int32[2], Int32[prev], rbuf32, Int32[2], comm)
            rbuf_i64 = [zeros(Int64, 2)]
            mpi_p2p_exchange!([peer], [Int64[rk + 1, rk + 2]], [2], [prev], rbuf_i64, [2], comm)
            return (s, sc, sv, sm, copy(arr), arr_ro, SVector(mv), arr_sub, sub_size, rbuf[1], rbuf32[1], rbuf_i64[1], prev)
        end
        for rk in 0:3
            s, sc, sv, sm, arr, arr_ro, mv_sv, arr_sub, sub_size, recv_v, recv_v32, recv_i64, prev = results[rk + 1]
            @test s == 10.0
            @test sc == ComplexF64(10.0, 4.0)
            @test sv == SVector(4.0, 6.0)
            @test sm == SMatrix{2, 2, Float64}(6.0, 4.0, 8.0, -6.0)
            @test arr == [10.0, 4.0]
            @test arr_ro == [10.0, 8.0]
            @test mv_sv == SVector(10.0, 8.0)
            @test arr_sub == [10.0, 99.0, 8.0]
            @test sub_size == (rk < 2 ? 2 : 0)
            @test recv_v == Float64[prev + 10, prev + 20]
            @test recv_v32 == Float32[prev + 10, prev + 20]
            @test recv_i64 == Int64[prev + 1, prev + 2]
        end

        @testset "Non-host DenseArray safety (SimulatedMPIComm & sync_array_stream!)" begin
            m_local = _MockDeviceDenseVector(Float64[1.0, 2.0, 3.0, 4.0])
            @test !LingXiaoBase._is_host_array(m_local)
            @test !LingXiaoBase._is_contiguous_dense(m_local)
            @test LingXiaoBase._is_device_contiguous(m_local)
            @test !LingXiaoBase._is_cuda_array(m_local)
            @test sync_array_stream!(zeros(4)) === nothing
            @test sync_array_stream!(m_local) === nothing
            @test global_reduce!(m_local, +, nothing; gpu_aware = false) === m_local
            @test_throws ArgumentError global_reduce!(m_local, +, nothing; gpu_aware = :invalid)

            dev_res = run_simulated_ranks(comms) do comm
                rk = comm_rank(comm)
                nr = comm_size(comm)
                peer = mod(rk + 1, nr)
                prev = mod(rk - 1, nr)
                mbuf = _MockDeviceDenseVector(Float64[rk + 1, 2.0])
                global_reduce!(mbuf, +, comm; gpu_aware = false)
                msend = _MockDeviceDenseVector(Float64[rk + 10, rk + 20])
                mrecv = _MockDeviceDenseVector(zeros(Float64, 2))
                mpi_p2p_exchange!([peer], [msend], [2], [prev], [mrecv], [2], comm; gpu_aware = :auto)
                @test_throws ArgumentError global_reduce!(mbuf, +, comm; gpu_aware = :bad)
                @test_throws ArgumentError mpi_p2p_exchange!([peer], [msend], [2], [prev], [mrecv], [2], comm; gpu_aware = :bad)
                return (copy(mbuf.host_data), copy(mrecv.host_data), prev)
            end
            for rk in 0:3
                mb, mr, prev = dev_res[rk + 1]
                @test mb == [10.0, 8.0]
                @test mr == Float64[prev + 10, prev + 20]
            end
        end
    end

    @testset "AMReX Extension (LingXiaoBaseAMReXExt)" begin
        struct _TestAMReXGrid{ND} <: AbstractAMReXGrid{ND}
            amr::AMReX.JlAmrCoreAllocated
            geoms::Vector{AMReX.JlGeometryAllocated}
        end

        AMReX.ensure_amrex_init()
        try
            amr = AMReX.build_amrcore(
                (16, 16, 1), (-4.0, -4.0, 0.0), (4.0, 4.0, 1.0);
                is_periodic = (true, false, true),
                max_level = 1,
                init = false,
            )
            register_refine_shape!(amr, BoxShape((-1.0, -1.0, 0.0), (1.0, 1.0, 1.0)))
            AMReX.init_from_scratch!(amr, 0.0)
            g = _TestAMReXGrid{2}(amr, AMReX.cache_level_geometries(amr))

            @test ndim_spatial(g) == 2
            @test !is_fake_1d(g) && is_fake_2d(g)
            @test AMReX.n_levels(g) == 2
            @test AMReX.max_level(g) == 1
            @test cell_volume(g, 0) ≈ 0.25
            @test inv_cell_volume(g, 0) ≈ 4.0
            @test total_spatial_cells(g, 0) == 256

            cs0 = AMReX.allocate_cell_imf(g, 0, 1, 1)
            cs1 = AMReX.allocate_cell_imf(g, 1, 1, 1)
            update_cell_status!(
                cs0, AMReX.geometry(g, 0), (true, false, true);
                is_fake_2d = true, mark_edges_and_new = true,
            )
            @test (
                @allocated update_cell_status!(
                    cs0, AMReX.geometry(g, 0), (true, false, true);
                    is_fake_2d = true, mark_edges_and_new = true,
                )
            ) <= 64

            update_cell_status!(
                cs1, AMReX.geometry(g, 1), (true, false, true);
                is_fake_2d = true, use_body = true,
                body_center = SVector(0.0, 0.0, 0.5), body_radius = 1.0f0,
                mark_edges_and_new = true,
            )
            mark_refined_cells!([cs0, cs1], g; mark_neighbours = true)

            _host_imf(mf) = AMReX.is_host_accessible(mf) ? mf : begin
                    h = AMReX.pinned_imultifab(mf)
                    AMReX.copy_mf_to_host!(h, mf; nghost = -1, sync = true)
                    h
                end

            # body_shape with non-origin center in fake_2d mode (without passing body_center)
            cs_sh = AMReX.allocate_cell_imf(g, 0, 1, 1; init_val = 0)
            sh_body = SphereShape((1.0, 1.0, 5.0), 1.0)
            update_cell_status!(
                cs_sh, AMReX.geometry(g, 0), (true, false, true);
                is_fake_2d = true, use_body = true, body_shape = sh_body, mark_edges_and_new = true,
            )
            n_body_sh = 0
            AMReX.each_fab(_host_imf(cs_sh)) do _, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    Bit.is_body(arr[i, j, k, 1]) && (n_body_sh += 1)
                end
            end
            @test n_body_sh > 0

            n_ref = 0
            AMReX.each_fab(_host_imf(cs0)) do _, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    Bit.is_refined(arr[i, j, k, 1]) && (n_ref += 1)
                end
            end
            @test n_ref > 0

            ns0 = AMReX.allocate_node_imf(g, 0, 1, 1)
            update_node_status!(ns0, AMReX.geometry(g, 0), (true, false, true); is_fake_2d = true)
            @test (@allocated update_node_status!(ns0, AMReX.geometry(g, 0), (true, false, true); is_fake_2d = true)) <= 64
            n_owned = 0
            AMReX.each_fab(_host_imf(ns0)) do _, vbx, arr
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    Bit.is_owner(arr[i, j, k, 1]) && (n_owned += 1)
                end
            end
            @test n_owned == 16 * 17

            # mark_region_bits! & sync_region_bits!
            tup_shapes = (BoxShape((-1.0, -1.0, 0.0), (1.0, 1.0, 1.0)), SphereShape((2.0, 2.0, 0.5), 0.75))
            vec_shapes = AbstractGeoShape[tup_shapes[1], tup_shapes[2]]
            cs_vec = [AMReX.allocate_cell_imf(g, 0, 1, 1), AMReX.allocate_cell_imf(g, 1, 1, 1)]
            for l in 0:1
                update_cell_status!(cs_vec[l + 1], AMReX.geometry(g, l), (true, false, true); is_fake_2d = true)
            end
            cs_tup = [cs0, cs1]
            mark_region_bits!(cs_tup, g, tup_shapes; buffer_width = 0.5, ndim = 2)
            mark_region_bits!(cs_vec, g, vec_shapes; buffer_width = 0.5, ndim = 2)
            act_tup, buf_tup, region_match = 0, 0, true
            cs0_h = _host_imf(cs0)
            cs_vec1_h = _host_imf(cs_vec[1])
            @test (@allocated mark_region_bits!(cs0_h, AMReX.geometry(g, 0), tup_shapes; buffer_width = 0.5, ndim = 2)) == 0
            AMReX.each_fab(cs0_h) do mfi, vbx, a1
                a2 = AMReX.iarray4(cs_vec1_h, mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    Bit.is_pic_active(a1[i, j, k, 1]) && (act_tup += 1)
                    Bit.is_pic_buffer(a1[i, j, k, 1]) && (buf_tup += 1)
                    (
                        Bit.is_pic_active(a1[i, j, k, 1]) == Bit.is_pic_active(a2[i, j, k, 1]) &&
                            Bit.is_pic_buffer(a1[i, j, k, 1]) == Bit.is_pic_buffer(a2[i, j, k, 1])
                    ) || (region_match = false)
                end
            end
            @test act_tup > 0 && buf_tup > 0 && region_match

            cs_dst = AMReX.allocate_cell_imf(g, 0, 1, 1)
            update_cell_status!(cs_dst, AMReX.geometry(g, 0), (true, false, true); is_fake_2d = true, mark_edges_and_new = true)
            sync_region_bits!(cs_dst, cs0, AMReX.geometry(g, 0))
            sync_ok = true
            cs_dst_h = _host_imf(cs_dst)
            @test (@allocated sync_region_bits!(cs_dst_h, cs0_h, AMReX.geometry(g, 0))) == 0
            AMReX.each_fab(cs_dst_h) do mfi, vbx, ad
                as = AMReX.iarray4(cs0_h, mfi)
                rx, ry, rz = AMReX.bounds(vbx)
                for k in rz, j in ry, i in rx
                    (Bit.is_owner(ad[i, j, k, 1]) && Bit.is_new(ad[i, j, k, 1])) || (sync_ok = false)
                    (
                        Bit.is_pic_active(ad[i, j, k, 1]) == Bit.is_pic_active(as[i, j, k, 1]) &&
                            Bit.is_pic_buffer(ad[i, j, k, 1]) == Bit.is_pic_buffer(as[i, j, k, 1])
                    ) || (sync_ok = false)
                end
            end
            @test sync_ok

            @testset "MultiFab descriptors, streams & parallel_for_cells!" begin
                mf_a = AMReX.allocate_cell_mf(g, 0, 1, 2; init_val = 0.0)
                desc, fab_dims = amrex_mf_descriptor_and_dims(mf_a)
                @test fab_dims == desc.max_valid_dims .+ Int32(4)
                @test amrex_mf_descriptor(mf_a) === desc
                clear_amrex_descriptor_cache!(mf_a)
                @test amrex_mf_descriptor(mf_a) !== desc
                clear_amrex_descriptor_cache!()

                @test with_amrex_stream(() -> with_amrex_stream(() -> 1, g; sync_on_exit = true)) == 1
                @test_throws ErrorException with_amrex_stream(() -> error("x"), mf_a)
                @test LingXiaoBase._AMREX_STREAM_DEPTH[] == 0

                if !AMReX.is_gpu_build()
                    @test Base.get_extension(LingXiaoBase, :LingXiaoBaseAMReXKAExt) !== nothing
                    src = AMReX.allocate_cell_mf(g, 0, 1, 2; init_val = 0.5)
                    isrc = AMReX.allocate_cell_imf(g, 0, 1, 2; init_val = 3)
                    for n_in in 0:5, ng in ((0, 0, 0), (2, 1, 0))
                        mfs = (mf_a, ntuple(m -> isodd(m) ? src : isrc, n_in)...)
                        @test _alloc_parallel_for_cells(mf_a, mfs, 2.0, ng) == 0
                    end

                    # Every index of the grown boxes is written, nothing outside, and the
                    # KernelAbstractions path agrees with the CPU loop.
                    ba, dm = AMReX.box_array(g, 0), AMReX.dist_map(g, 0)
                    for on in (mf_a, AMReX.MultiFab(AMReX.face_box_array(g, 0, 0), dm, 1, 0)),
                            ng in (0, (2, 1, 0))

                        ng3 = LingXiaoBase._nghost3(ng)
                        nodal_x = on !== mf_a
                        oba = nodal_x ? AMReX.face_box_array(g, 0, 0) : ba
                        cpu, ka = AMReX.MultiFab(oba, dm, 1, 2), AMReX.MultiFab(oba, dm, 1, 2)
                        AMReX.set_val!(cpu, -1.0)
                        AMReX.set_val!(ka, -1.0)
                        parallel_for_cells!(_cells_test_op, on, (cpu, src, isrc), 2.0; nghost = ng)
                        LingXiaoBase._gpu_parallel_for_cells!(
                            _cells_test_op, on, (ka, src, isrc), 2.0, ng3, 128,
                        )
                        ok = true
                        AMReX.each_fab(cpu) do mfi, vbx, a
                            b = AMReX.array4(ka, mfi)
                            rs = AMReX.bounds(vbx)
                            for k in axes(a, 3), j in axes(a, 2), i in axes(a, 1)
                                inside = all(
                                    map((x, r, n) -> first(r) - n <= x <= last(r) + n, (i, j, k), rs, ng3),
                                )
                                want = inside ? 2.0 * (i + 100 * j + 10_000 * k) + 3.5 : -1.0
                                ok &= a[i, j, k, 1] == b[i, j, k, 1] == want
                            end
                        end
                        @test ok
                    end
                end
                @test_throws ArgumentError LingXiaoBase._gpu_parallel_for_cells!(
                    identity, nothing, (), nothing, (0, 0, 0), 128,
                )
                for lims in ((16, 16, 1, 128), (64, 64, 64, 256), (64, 64, 64, 16), (1, 1, 1, 128))
                    wg = LingXiaoBase._choose_wg(lims[1:3]...; max_threads = lims[4])
                    @test 1 <= prod(wg) <= lims[4]
                end
            end

            pool = AMReX.ScratchMultiFabPool()
            AMReX.with_scratch_mf!(pool, g, 0, 1, 0; init_val = 3.0f0) do mf
                @test AMReX.max_val(mf, 0, 0) ≈ 3.0
            end
            mktempdir() do tmp
                mf0 = AMReX.allocate_cell_mf(g, 0, 1, 0; init_val = 1.0f0)
                plt = joinpath(tmp, "plt_ext")
                AMReX.write_plotfile(plt, [mf0], g; varnames = ["phi"], time = 0.0, step = 0)
                @test isfile(joinpath(plt, "Header"))
            end
        finally
            GC.gc()
            AMReX.amrex_initialized() && AMReX.amrex_finalize()
        end
    end

    @testset "GLL Spectral-Element Basis, Mortars & Indexing" begin
        @test isconcretetype(GLLBasis4{Float64})
        @test isconcretetype(GLLBasis4{Float32})
        @test sizeof(gll_basis(Val(4), Float64)) == 512
        @test sizeof(gll_basis(Val(6), Float64)) == 1056

        for FT in (Float64, Float32)
            tol = FT === Float64 ? 1.0e-12 : 1.0e-5
            @test @inferred(gll_basis4(FT)) isa GLLBasis4{FT}
            @test gll_basis4(FT) === gll_basis(Val(4), FT)
            @test @inferred(_const_gll_int(FT)) === gll_basis(Val(4), FT)
            @test @inferred(_const_gll_deg(FT)) === gll_basis(Val(4), FT)
            @test @inferred(_const_gll_nod(FT)) === gll_basis(Val(4), FT)
            @test @inferred(_const_mortar_int(FT)) === gll_mortar(Val(4), FT)
            @test (@allocated _const_gll_int(FT)) == 0
            @test (@allocated _const_gll_deg(FT)) == 0
            @test (@allocated _const_gll_nod(FT)) == 0
            @test (@allocated _const_mortar_int(FT)) == 0

            for P in 1:8
                b = @inferred gll_basis(Val(P), FT)
                m = @inferred gll_mortar(Val(P), FT)
                @test m === @inferred gll_mortar(b)
                @test isbits(b) && isbits(m)
                @test _alloc_gll_basis(Val(P), FT) == 0
                @test _alloc_gll_mortar(Val(P), FT) == 0
                @test _alloc_gll_nw(Val(P), FT) == 0

                ξ_nw, w_nw = @inferred gll_nodes_weights(Val(P), FT)
                @test ξ_nw == b.ξ
                @test w_nw == b.w
                @test gll_basis_nodes(P, FT) == b
                @test gll_basis_degree(P - 1, FT) == b
                @test gll_basis(P, FT) == b
                @test sum(b.w) ≈ FT(2) atol = tol
                @test b.w .* b.w_inv ≈ ones(FT, P) atol = tol

                @test b.D * ones(FT, P) ≈ zeros(FT, P) atol = tol
                if P >= 2
                    @test b.ξ[1] == FT(-1)
                    @test b.ξ[end] == FT(1)
                    W = diagm(Vector{Float64}(b.w))
                    Df = Matrix{Float64}(b.D)
                    Dwf = Matrix{Float64}(b.D_weak)
                    @test Dwf ≈ -inv(W) * Df' * W atol = tol
                    B = zeros(Float64, P, P)
                    B[1, 1] = -1.0
                    B[end, end] = 1.0
                    @test W * Df + Df' * W ≈ B atol = tol

                    deg = P - 1
                    u = Float64.(b.ξ) .^ deg
                    du_exact = deg .* (Float64.(b.ξ) .^ max(0, deg - 1))
                    @test Df * u ≈ du_exact atol = tol * 20
                    int_exact = (Float64.(b.ξ) .^ (deg + 1) .- (-1.0)^(deg + 1)) ./ (deg + 1)
                    @test Matrix{Float64}(b.M_int) * u ≈ int_exact atol = tol
                end

                mhi = Float64.(b.modal_hi)
                wf = Float64.(b.w)
                @test sum(wf[i] * mhi[i]^2 for i in 1:P) ≈ 1.0 atol = tol
                if P >= 2
                    @test abs(sum(wf[i] * mhi[i] for i in 1:P)) < tol
                end

                PL = Matrix{Float64}(m.P_left)
                PR = Matrix{Float64}(m.P_right)
                RL = Matrix{Float64}(m.R_left)
                RR = Matrix{Float64}(m.R_right)
                @test RL * PL + RR * PR ≈ Matrix{Float64}(I, P, P) atol = tol

                ξf = Float64.(b.ξ)
                ξL = 0.5 .* (ξf .- 1.0)
                ξR = 0.5 .* (ξf .+ 1.0)
                for d in 0:(P - 1)
                    vals = ξf .^ d
                    @test PL * vals ≈ (ξL .^ d) atol = tol
                    @test PR * vals ≈ (ξR .^ d) atol = tol
                end
                uL = ξL .^ max(0, P - 1)
                uR = ξR .^ max(0, P - 1)
                @test 0.5 * (wf' * uL + wf' * uR) ≈ wf' * (RL * uL + RR * uR) atol = tol
            end
        end

        # High-order P=12 discrete-Legendre M_int conditioning check
        b12 = gll_basis(Val(12), Float64)
        u11 = Float64.(b12.ξ) .^ 11
        @test Matrix{Float64}(b12.M_int) * u11 ≈ (Float64.(b12.ξ) .^ 12 .- 1.0) ./ 12.0 atol = 1.0e-13

        # Dynamic integer gll_nodes_weights for large quadrature orders
        ξ32, w32 = gll_nodes_weights(32)
        @test length(ξ32) == 32 && eltype(ξ32) === Float64
        @test ξ32 ≈ -reverse(ξ32) atol = 1.0e-15
        @test w32 ≈ reverse(w32) atol = 1.0e-15
        @test sum(w32) ≈ 2.0 atol = 1.0e-13

        @test_throws ArgumentError gll_basis(Val(0), Float64)
        @test_throws ArgumentError gll_mortar(Val(0), Float64)
        @test_throws ArgumentError gll_basis_degree(-1, Float64)
        @test_throws ArgumentError gll_nodes_weights(0)

        @test node_index_1d(3) == 3
        @test node_index_2d(2, 3, 4) == 10
        @test node_index_3d(2, 3, 4, 4) == 58

        b4 = gll_basis(Val(4), Float64)
        @test cell_node_coord(1.0, 2.0, b4.ξ[1]) ≈ 1.0
        @test cell_node_coord(1.0, 2.0, b4.ξ[end]) ≈ 3.0
        @test cell_node_coord(1.0, 2.0, 2, b4.ξ[1]) ≈ 5.0
        @test @inferred(cell_node_coord(1.0f0, 2.0f0, Float32(b4.ξ[end]))) isa Float32
        @test @inferred(cell_node_coord(0, 0.5f0, -1.0f0)) isa Float32
        @test @inferred(cell_node_coord(1.0f0, 2.0f0, 2, Float32(b4.ξ[1]))) isa Float32

        for nd in (1, 2, 3)
            w_raw = @inferred spatial_node_weights(b4, Val(nd))
            w_norm = @inferred spatial_node_weights(b4, Val(nd); normalize = true)
            @test length(w_raw) == 4^nd
            @test sum(w_raw) ≈ 2.0^nd atol = 1.0e-12
            @test sum(w_norm) ≈ 1.0 atol = 1.0e-12
            @test _alloc_spatial_w(b4, Val(nd), false) == 0
            @test _alloc_spatial_w(b4, Val(nd), true) == 0
        end
    end

    @testset "M2B: AbstractRegionDetector & DynamicRegionShape" begin
        @test isabstracttype(AbstractRegionDetector)

        dyn = DynamicRegionShape()
        @test dyn isa AbstractGeoShape
        @test dyn isa DynamicRegionShape{Float64}
        @test isempty(dyn.boxes)
        @test isinf(signed_distance(dyn, 0.0, 0.0, 0.0)) && signed_distance(dyn, 0.0, 0.0, 0.0) > 0
        @test isinf(signed_distance(dyn, 0.0, 0.0, 0.0, 2))
        @test !contains_point(dyn, 0.0, 0.0, 0.0)
        @test !in_expanded_buffer(dyn, 0.0, 0.0, 0.0, 1.0)
        lo_empty, hi_empty = bounding_box(dyn)
        @test all(isinf.(lo_empty)) && all(lo_empty .> 0)
        @test all(isinf.(hi_empty)) && all(hi_empty .< 0)

        b1 = BoxShape((-1.0, -2.0, -3.0), (1.0, 2.0, 3.0))
        set_boxes!(dyn, [b1])
        @test length(dyn.boxes) == 1
        @test signed_distance(dyn, 0.0, 0.0, 0.0) ≈ -1.0
        @test signed_distance(dyn, 2.0, 0.0, 0.0) ≈ 1.0
        @test contains_point(dyn, 0.5, 1.0, -2.0)
        @test !contains_point(dyn, 1.5, 0.0, 0.0)
        @test in_expanded_buffer(dyn, 1.5, 0.0, 0.0, 0.6)
        @test !in_expanded_buffer(dyn, 1.5, 0.0, 0.0, 0.4)
        lo1, hi1 = bounding_box(dyn)
        @test lo1 == SVector(-1.0, -2.0, -3.0)
        @test hi1 == SVector(1.0, 2.0, 3.0)

        b2 = BoxShape((3.0, -1.0, -1.0), (5.0, 4.0, 2.0))
        dyn2 = DynamicRegionShape([b1, b2])
        @test signed_distance(dyn2, 4.0, 1.5, 0.5) < 0.0
        @test signed_distance(dyn2, 2.0, 0.0, 0.0) ≈ 1.0
        @test contains_point(dyn2, 4.0, 1.5, 0.5, 2)
        @test in_expanded_buffer(dyn2, 2.0, 0.0, 0.0, 1.0, 2)
        lo2, hi2 = bounding_box(dyn2)
        @test lo2 == SVector(-1.0, -2.0, -3.0)
        @test hi2 == SVector(5.0, 4.0, 3.0)
        @test surface_normal(dyn2, 5.5, 1.5, 0.5) ≈ SVector(1.0, 0.0, 0.0)

        # Update boxes in place to empty and verify no stale boxes remain
        set_boxes!(dyn2, BoxShape{Float64}[])
        @test isempty(dyn2.boxes)
        @test isinf(signed_distance(dyn2, 4.0, 1.5, 0.5))

        # Float32 dynamic shape
        b32 = BoxShape((-1.0f0, -1.0f0, -1.0f0), (1.0f0, 1.0f0, 1.0f0))
        dyn32 = DynamicRegionShape(; FT = Float32)
        set_boxes!(dyn32, [b32])
        @test signed_distance(dyn32, 0.0, 0.0, 0.0) isa Float32
    end

    @testset "M3A: MagnetostaticsCore, Units Conversion & IonSpecies" begin
        d = Dipole(SVector(0.0, 0.0, -1.0); k = 1.0)
        @test d isa AbstractMagneticField
        @test d(1.0, 0.0, 0.0) ≈ SVector(0.0, 0.0, 1.0)
        ld = LingXiaoBase.MagnetostaticsCore.LineDipole2D(SVector(0.0, -1.0); k = 1.0)
        @test ld isa AbstractMagneticField
        @test ld(1.0, 0.0, 0.0) ≈ SVector(0.0, 1.0, 0.0)
        cf = CompositeField((UniformField(SVector(1.0, 0.0, 0.0)), NullField()))
        @test cf(0.0, 0.0, 0.0) ≈ SVector(1.0, 0.0, 0.0)

        mhd_u = PlanetaryMhdUnits()
        hyb_u = HybridUnits()
        pic_u = PlanetaryUnits(6371.0u"km"; c = 1.0e4u"km/s")
        for kind in (:length, :velocity, :time, :magnetic_field, :electric_field, :pressure, :temperature, :resistivity)
            @test kind in QUANTITY_KINDS
            v_hyb = convert_units(2.5, mhd_u, hyb_u, kind)
            v_pic = convert_units(v_hyb, hyb_u, pic_u, kind)
            v_back = convert_units(v_pic, pic_u, mhd_u, kind)
            @test v_back ≈ 2.5 rtol = 1.0e-12
            @test unit_scale(mhd_u, kind) > 0.0
        end
        @test convert_units(3.0, NormalizedUnits(), NormalizedUnits(), :length) == 3.0
        @test_throws ArgumentError convert_units(1.0, NormalizedUnits(), mhd_u, :length)

        sp = IonSpecies(; name = "O+", mass = 16.0, charge = 1.0, density_fraction = 0.2)
        @test sp isa AbstractPlasmaSpecies
        @test sp.name == "O+" && sp.mass == 16.0 && sp.charge == 1.0 && sp.density_fraction == 0.2
    end

    include("test_benchmarks.jl")
end
