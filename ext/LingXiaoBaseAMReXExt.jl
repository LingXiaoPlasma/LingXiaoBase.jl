module LingXiaoBaseAMReXExt

using AMReX: AMReX
using LingXiaoBase: LingXiaoBase, AbstractAMReXGrid, AbstractGeoShape, Bit, amr_core, bounding_box,
    contains_point, in_expanded_buffer, is_fake_1d, is_fake_2d, ndim_spatial, signed_distance,
    _AMREX_STREAM_DEPTH, _gpu_parallel_for_cells!, _nghost3
using StaticArrays: SVector
import LingXiaoBase: amrex_mf_descriptor, amrex_mf_descriptor_and_dims, cell_volume,
    clear_amrex_descriptor_cache!, inv_cell_volume, mark_refined_cells!, mark_region_bits!,
    parallel_for_cells!, register_refine_shape!, sync_region_bits!, total_spatial_cells,
    update_cell_status!, update_node_status!, with_amrex_stream

@inline _to_ntuple3(c::NTuple{3, Real}) = (Float64(c[1]), Float64(c[2]), Float64(c[3]))
@inline _to_ntuple3(c::SVector{3, <:Real}) = (Float64(c[1]), Float64(c[2]), Float64(c[3]))

# Forwarding AMReX hierarchy & allocation accessors owned by AbstractAMReXGrid (zero piracy)
@inline AMReX.finest_level(g::AbstractAMReXGrid)::Int = Int(AMReX.finest_level(amr_core(g)))
@inline AMReX.max_level(g::AbstractAMReXGrid)::Int = Int(AMReX.max_level(amr_core(g)))
@inline AMReX.n_levels(g::AbstractAMReXGrid)::Int = AMReX.finest_level(g) + 1

@inline function AMReX.geometry(g::AbstractAMReXGrid, lev::Integer = 0)
    if hasfield(typeof(g), :geoms)
        return getfield(g, :geoms)[Int(lev) + 1]
    end
    return AMReX.geometry(amr_core(g), Int32(lev))
end
@inline AMReX.box_array(g::AbstractAMReXGrid, lev::Integer = 0) = AMReX.box_array(amr_core(g), Int32(lev))
@inline AMReX.node_box_array(g::AbstractAMReXGrid, lev::Integer = 0) = AMReX.nodal_box_array(AMReX.box_array(g, lev))
@inline AMReX.face_box_array(g::AbstractAMReXGrid, lev::Integer, dir::Integer) =
    AMReX.face_box_array(AMReX.box_array(g, lev), dir)
@inline AMReX.dist_map(g::AbstractAMReXGrid, lev::Integer = 0) = AMReX.dist_map(amr_core(g), Int32(lev))
@inline AMReX.cell_sizes(g::AbstractAMReXGrid, lev::Integer = 0) = AMReX.cell_sizes(AMReX.geometry(g, lev))
@inline AMReX.inv_cell_sizes(g::AbstractAMReXGrid, lev::Integer = 0) = AMReX.inv_cell_sizes(AMReX.geometry(g, lev))
@inline AMReX.cell_size(g::AbstractAMReXGrid, lev::Integer = 0) = AMReX.cell_sizes(AMReX.geometry(g, lev))
@inline AMReX.inv_cell_size(g::AbstractAMReXGrid, lev::Integer = 0) = AMReX.inv_cell_sizes(AMReX.geometry(g, lev))
@inline AMReX.prob_lo_tuple(g::AbstractAMReXGrid, lev::Integer = 0) = AMReX.prob_lo_tuple(AMReX.geometry(g, lev))
@inline AMReX.prob_hi_tuple(g::AbstractAMReXGrid, lev::Integer = 0) = AMReX.prob_hi_tuple(AMReX.geometry(g, lev))
@inline AMReX.prob_lo(g::AbstractAMReXGrid, lev::Integer = 0) = AMReX.prob_lo_tuple(AMReX.geometry(g, lev))
@inline AMReX.prob_hi(g::AbstractAMReXGrid, lev::Integer = 0) = AMReX.prob_hi_tuple(AMReX.geometry(g, lev))
@inline AMReX.ref_ratio_tuple(g::AbstractAMReXGrid, lev::Integer = 0) = AMReX.ref_ratio_tuple(amr_core(g), Int32(lev))

@inline function AMReX.allocate_cell_mf(
        g::AbstractAMReXGrid, lev::Integer, ncomp::Integer,
        nghost::Union{Integer, NTuple{3, Integer}} = 0;
        init_val::Real = 0.0,
    )::AMReX.JlMultiFabAllocated
    return AMReX.allocate_cell_mf(amr_core(g), lev, ncomp, nghost; init_val = Float64(init_val))
end

@inline function AMReX.allocate_face_mf(
        g::AbstractAMReXGrid, lev::Integer, dir::Integer, ncomp::Integer,
        nghost::Union{Integer, NTuple{3, Integer}} = 0;
        init_val::Real = 0.0,
    )::AMReX.JlMultiFabAllocated
    return AMReX.allocate_face_mf(amr_core(g), lev, dir, ncomp, nghost; init_val = Float64(init_val))
end

@inline function AMReX.allocate_node_mf(
        g::AbstractAMReXGrid, lev::Integer, ncomp::Integer,
        nghost::Union{Integer, NTuple{3, Integer}} = 0;
        init_val::Real = 0.0,
    )::AMReX.JlMultiFabAllocated
    return AMReX.allocate_node_mf(amr_core(g), lev, ncomp, nghost; init_val = Float64(init_val))
end

@inline function AMReX.allocate_cell_imf(
        g::AbstractAMReXGrid, lev::Integer, ncomp::Integer,
        nghost::Union{Integer, NTuple{3, Integer}} = 0;
        init_val::Integer = Int32(0),
    )::AMReX.JliMultiFabAllocated
    return AMReX.allocate_cell_imf(amr_core(g), lev, ncomp, nghost; init_val = Int32(init_val))
end

@inline function AMReX.allocate_node_imf(
        g::AbstractAMReXGrid, lev::Integer, ncomp::Integer,
        nghost::Union{Integer, NTuple{3, Integer}} = 0;
        init_val::Integer = Int32(0),
    )::AMReX.JliMultiFabAllocated
    return AMReX.allocate_node_imf(amr_core(g), lev, ncomp, nghost; init_val = Int32(init_val))
end

@inline function AMReX.checkout_scratch_mf!(
        pool::AMReX.ScratchMultiFabPool,
        g::AbstractAMReXGrid,
        lev::Integer,
        ncomp::Integer,
        nghost::Union{Integer, NTuple{3, Integer}} = 0;
        dirs::NTuple{3, Bool} = (false, false, false),
        init_val::Union{Nothing, Real} = nothing,
    )::AMReX.JlMultiFabAllocated
    iv = init_val === nothing ? nothing : Float64(init_val)
    return AMReX.checkout_scratch_mf!(
        pool, amr_core(g), lev, ncomp, nghost; dirs = dirs, init_val = iv,
    )
end

@inline function AMReX.with_scratch_mf!(
        f,
        pool::AMReX.ScratchMultiFabPool,
        g::AbstractAMReXGrid,
        lev::Integer,
        ncomp::Integer,
        nghost::Union{Integer, NTuple{3, Integer}} = 0;
        dirs::NTuple{3, Bool} = (false, false, false),
        init_val::Union{Nothing, Real} = nothing,
    )
    iv = init_val === nothing ? nothing : Float64(init_val)
    return AMReX.with_scratch_mf!(
        f, pool, amr_core(g), lev, ncomp, nghost; dirs = dirs, init_val = iv,
    )
end

function AMReX.write_plotfile(
        filename::AbstractString,
        mfs::AbstractVector{<:AMReX.JlMultiFab},
        g::AbstractAMReXGrid;
        varnames::AbstractVector{<:AbstractString} = String[],
        time::Real = 0.0,
        step::Union{Integer, AbstractVector{<:Integer}} = 0,
    )
    nlev = length(mfs)
    geoms = [AMReX.geometry(g, lev) for lev in 0:(nlev - 1)]
    vnames = varnames isa Vector{String} ? varnames : String.(varnames)
    if nlev == 1
        st = step isa Integer ? Int(step) : Int(step[1])
        return AMReX.write_plotfile(filename, mfs[1], geoms[1]; varnames = vnames, time = time, step = st)
    else
        rrs = [AMReX.ref_ratio_tuple(g, lev) for lev in 0:(nlev - 2)]
        return AMReX.write_plotfile(filename, mfs, geoms; varnames = vnames, time = time, step = step, ref_ratio = rrs)
    end
end

# Geometric & dimensionality helpers on AbstractAMReXGrid
@inline function cell_volume(g::AbstractAMReXGrid, lev::Integer = 0)::Float64
    dx = AMReX.cell_sizes(g, lev)
    is_fake_1d(g) && return dx[1]
    is_fake_2d(g) && return dx[1] * dx[2]
    return dx[1] * dx[2] * dx[3]
end

@inline inv_cell_volume(g::AbstractAMReXGrid, lev::Integer = 0)::Float64 = 1.0 / cell_volume(g, lev)

@inline function total_spatial_cells(g::AbstractAMReXGrid{ND}, lev::Integer = 0)::Int where {ND}
    dom = AMReX.domain(AMReX.geometry(g, lev))
    rx, ry, rz = AMReX.bounds(dom)
    return length(rx) * (ND >= 2 ? length(ry) : 1) * (ND >= 3 ? length(rz) : 1)
end

function register_refine_shape!(amr::AMReX.JlAmrCore, shape::AbstractGeoShape; lev::Integer = 0)
    bb = bounding_box(shape)
    if bb !== nothing
        lo, hi = bb
        AMReX.add_tag_box!(
            amr,
            Float64(lo[1]), Float64(lo[2]), Float64(lo[3]),
            Float64(hi[1]), Float64(hi[2]), Float64(hi[3]);
            lev = lev,
        )
    end
    return nothing
end

# LingXiaoBase.Bit status-mask builders
@inline function _point_in_body(
        x::Float64, y::Float64, z::Float64,
        fake_2d::Bool,
        use_body::Bool,
        body_center::NTuple{3, Float64},
        brad2::Float64,
        body_shape::BS,
        strict_lt::Bool,
    )::Bool where {BS <: Union{Nothing, AbstractGeoShape}}
    use_body || return false
    if body_shape !== nothing
        ndim = fake_2d ? 2 : 3
        return strict_lt ? (signed_distance(body_shape, x, y, z, ndim) < 0) :
            contains_point(body_shape, x, y, z, ndim)
    end
    dx = x - body_center[1]
    dy = y - body_center[2]
    dz = fake_2d ? 0.0 : (z - body_center[3])
    r2 = dx * dx + dy * dy + dz * dz
    return strict_lt ? (r2 < brad2) : (r2 <= brad2)
end

@inline function _fill_valid_imf!(arr, rx, ry, rz, val::Int32)
    @inbounds for k in rz, j in ry, i in rx
        arr[i, j, k, 1] = val
    end
    return nothing
end

function _update_cell_status_fab!(
        arr,
        rx, ry, rz,
        dlo::NTuple{3, Int},
        dhi::NTuple{3, Int},
        plo::NTuple{3, Float64},
        dx::NTuple{3, Float64},
        is_periodic::NTuple{3, Bool},
        is_fake_2d::Bool,
        ignore_fake2d_z::Bool,
        mark_edges_and_new::Bool,
        use_body::Bool,
        bcenter::NTuple{3, Float64},
        brad2::Float64,
        body_shape::BS,
    ) where {BS <: Union{Nothing, AbstractGeoShape}}
    vlo = (first(rx), first(ry), first(rz))
    vhi = (last(rx), last(ry), last(rz))
    ax, ay, az = axes(arr, 1), axes(arr, 2), axes(arr, 3)

    @inbounds for k in az
        in_valid_k = !mark_edges_and_new || (vlo[3] <= k <= vhi[3])
        out_z = !(ignore_fake2d_z || is_periodic[3]) && (k < dlo[3] || k > dhi[3])
        edge_z = mark_edges_and_new && !is_fake_2d && !is_periodic[3] && (k == dlo[3] || k == dhi[3])
        zc = plo[3] + (k + 0.5) * dx[3]
        for j in ay
            in_valid_jk = in_valid_k && (!mark_edges_and_new || (vlo[2] <= j <= vhi[2]))
            out_yz = out_z || (!is_periodic[2] && (j < dlo[2] || j > dhi[2]))
            edge_yz = edge_z || (mark_edges_and_new && !is_periodic[2] && (j == dlo[2] || j == dhi[2]))
            yc = plo[2] + (j + 0.5) * dx[2]
            for i in ax
                s = arr[i, j, k, 1]
                if mark_edges_and_new
                    in_valid = in_valid_jk && (vlo[1] <= i <= vhi[1])
                    in_valid || (s = Bit.remove_owner(s))
                end

                out_xyz = out_yz || (!is_periodic[1] && (i < dlo[1] || i > dhi[1]))
                if out_xyz
                    s = Bit.set_domain_boundary(s)
                    if mark_edges_and_new
                        s = Bit.set_lev_boundary(s)
                    end
                elseif mark_edges_and_new
                    is_edge = edge_yz || (!is_periodic[1] && (i == dlo[1] || i == dhi[1]))
                    is_edge && (s = Bit.set_domain_edge(s))
                end

                if use_body
                    xc = plo[1] + (i + 0.5) * dx[1]
                    if _point_in_body(xc, yc, zc, is_fake_2d, true, bcenter, brad2, body_shape, mark_edges_and_new)
                        s = Bit.set_body(s)
                    end
                end
                arr[i, j, k, 1] = s
            end
        end
    end

    if mark_edges_and_new
        k_off = is_fake_2d ? 0 : 1
        @inbounds for k in rz, j in ry, i in rx
            st = arr[i, j, k, 1]
            has_lev_bny_nbr = false
            all_body_nbr = Bit.is_body(st)
            for dk in (-k_off):k_off, dj in -1:1, di in -1:1
                nst = arr[i + di, j + dj, k + dk, 1]
                Bit.is_lev_boundary(nst) && (has_lev_bny_nbr = true)
                Bit.is_body(nst) || (all_body_nbr = false)
            end
            has_lev_bny_nbr && (st = Bit.set_lev_edge(st))
            all_body_nbr && (st = Bit.set_body_interior(st))
            arr[i, j, k, 1] = st
        end
    end
    return nothing
end

function update_cell_status!(
        cs::AMReX.JliMultiFab,
        geom::AMReX.JlGeometry,
        is_periodic::NTuple{3, Bool};
        is_fake_2d::Bool = false,
        use_body::Bool = false,
        body_center::Union{NTuple{3, Real}, SVector{3, <:Real}} = (0.0, 0.0, 0.0),
        body_radius::Real = 0.0,
        body_shape::Union{Nothing, AbstractGeoShape} = nothing,
        mark_edges_and_new::Bool = false,
    )
    if !AMReX.is_host_accessible(cs)
        host_cs = AMReX.pinned_imultifab(cs)
        update_cell_status!(
            host_cs, geom, is_periodic;
            is_fake_2d = is_fake_2d, use_body = use_body,
            body_center = body_center, body_radius = body_radius,
            body_shape = body_shape, mark_edges_and_new = mark_edges_and_new,
        )
        AMReX.copy_mf_to_device!(cs, host_cs; nghost = -1)
        return cs
    end
    dom = AMReX.domain(geom)
    rx_dom, ry_dom, rz_dom = AMReX.bounds(dom)
    dlo = (first(rx_dom), first(ry_dom), first(rz_dom))
    dhi = (last(rx_dom), last(ry_dom), last(rz_dom))
    plo = AMReX.prob_lo_tuple(geom)
    dx = AMReX.cell_sizes(geom)
    bcenter = _to_ntuple3(body_center)
    brad = Float64(body_radius)
    brad2 = brad * brad

    init_ghost = mark_edges_and_new ? Bit.set_new(Bit.set_lev_boundary(Int32(0))) : Bit.set_lev_boundary(Int32(0))
    init_valid = mark_edges_and_new ? Bit.set_new(Bit.set_owner(Int32(0))) : Bit.set_owner(Int32(0))
    AMReX.set_val!(cs, init_ghost)

    AMReX.each_fab(cs) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        _fill_valid_imf!(arr, rx, ry, rz, init_valid)
    end

    AMReX.fill_boundary!(cs, geom)

    ignore_fake2d_z = is_fake_2d && mark_edges_and_new
    AMReX.each_fab(cs) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        _update_cell_status_fab!(
            arr, rx, ry, rz, dlo, dhi, plo, dx, is_periodic,
            is_fake_2d, ignore_fake2d_z, mark_edges_and_new,
            use_body, bcenter, brad2, body_shape,
        )
    end
    return cs
end

function _update_node_status_fab!(
        arr,
        rx, ry, rz,
        dlo::NTuple{3, Int},
        dhi::NTuple{3, Int},
        plo::NTuple{3, Float64},
        dx::NTuple{3, Float64},
        is_periodic::NTuple{3, Bool},
        is_fake_2d::Bool,
        use_body::Bool,
        bcenter::NTuple{3, Float64},
        brad2::Float64,
        body_shape::BS,
    ) where {BS <: Union{Nothing, AbstractGeoShape}}
    vlo = (first(rx), first(ry), first(rz))
    vhi = (last(rx), last(ry), last(rz))
    frx, fry, frz = axes(arr, 1), axes(arr, 2), axes(arr, 3)

    @inbounds for k in frz
        in_valid_k = (vlo[3] <= k <= vhi[3])
        owned_z_base = is_fake_2d ? (k == dlo[3]) : ((k < vhi[3]) || (!is_periodic[3] && k == dhi[3]))
        per_excl_k = (is_fake_2d && k > dlo[3]) || (!is_fake_2d && is_periodic[3] && k == dhi[3])
        is_dom_bny_k = !is_fake_2d && !is_periodic[3] && (k < dlo[3] || k > dhi[3])
        is_dom_edge_k = !is_fake_2d && !is_periodic[3] && (k == dlo[3] || k == dhi[3])
        zn = is_fake_2d ? bcenter[3] : (plo[3] + k * dx[3])
        for j in fry
            in_valid_jk = in_valid_k && (vlo[2] <= j <= vhi[2])
            owned_y_base = (j < vhi[2]) || (!is_periodic[2] && j == dhi[2])
            per_excl_jk = per_excl_k || (is_periodic[2] && j == dhi[2])
            is_dom_bny_jk = is_dom_bny_k || (!is_periodic[2] && (j < dlo[2] || j > dhi[2]))
            is_dom_edge_jk = is_dom_edge_k || (!is_periodic[2] && (j == dlo[2] || j == dhi[2]))
            yn = plo[2] + j * dx[2]
            for i in frx
                st = arr[i, j, k, 1]
                in_valid = in_valid_jk && (vlo[1] <= i <= vhi[1])
                is_unique_owner = if in_valid && !per_excl_jk && !(is_periodic[1] && i == dhi[1])
                    owned_x = (i < vhi[1]) || (!is_periodic[1] && i == dhi[1]) || Bit.is_lev_boundary(arr[i + 1, j, k, 1])
                    owned_y = owned_y_base || Bit.is_lev_boundary(arr[i, j + 1, k, 1])
                    owned_z = owned_z_base || (!is_fake_2d && Bit.is_lev_boundary(arr[i, j, k + 1, 1]))
                    owned_x && owned_y && owned_z
                else
                    false
                end
                is_unique_owner || (st = Bit.remove_owner(st))

                is_dom_bny = is_dom_bny_jk || (!is_periodic[1] && (i < dlo[1] || i > dhi[1]))
                if is_dom_bny
                    st = Bit.set_domain_boundary(st)
                    st = Bit.set_lev_boundary(st)
                else
                    is_dom_edge = is_dom_edge_jk || (!is_periodic[1] && (i == dlo[1] || i == dhi[1]))
                    is_dom_edge && (st = Bit.set_domain_edge(st))
                end

                if use_body
                    xn = plo[1] + i * dx[1]
                    if _point_in_body(xn, yn, zn, is_fake_2d, true, bcenter, brad2, body_shape, true)
                        st = Bit.set_body(st)
                    end
                end
                arr[i, j, k, 1] = st
            end
        end
    end

    k_off = is_fake_2d ? 0 : 1
    @inbounds for k in rz, j in ry, i in rx
        st = arr[i, j, k, 1]
        if !Bit.is_lev_boundary(st)
            has_lev_bny_nbr = false
            all_body_nbr = Bit.is_body(st)
            for dk in (-k_off):k_off, dj in -1:1, di in -1:1
                nst = arr[i + di, j + dj, k + dk, 1]
                Bit.is_lev_boundary(nst) && (has_lev_bny_nbr = true)
                Bit.is_body(nst) || (all_body_nbr = false)
            end
            has_lev_bny_nbr && (st = Bit.set_lev_edge(st))
            all_body_nbr && (st = Bit.set_body_interior(st))
            arr[i, j, k, 1] = st
        end
    end
    return nothing
end

function update_node_status!(
        ns::AMReX.JliMultiFab,
        geom::AMReX.JlGeometry,
        is_periodic::NTuple{3, Bool};
        is_fake_2d::Bool = false,
        use_body::Bool = false,
        body_center::Union{NTuple{3, Real}, SVector{3, <:Real}} = (0.0, 0.0, 0.0),
        body_radius::Real = 0.0,
        body_shape::Union{Nothing, AbstractGeoShape} = nothing,
    )
    if !AMReX.is_host_accessible(ns)
        host_ns = AMReX.pinned_imultifab(ns)
        update_node_status!(
            host_ns, geom, is_periodic;
            is_fake_2d = is_fake_2d, use_body = use_body,
            body_center = body_center, body_radius = body_radius,
            body_shape = body_shape,
        )
        AMReX.copy_mf_to_device!(ns, host_ns; nghost = -1)
        return ns
    end
    dom = AMReX.domain(geom)
    rx_dom, ry_dom, rz_dom = AMReX.bounds(dom)
    dlo = (first(rx_dom), first(ry_dom), first(rz_dom))
    dhi = (last(rx_dom) + 1, last(ry_dom) + 1, last(rz_dom) + 1)
    plo = AMReX.prob_lo_tuple(geom)
    dx = AMReX.cell_sizes(geom)
    bcenter = _to_ntuple3(body_center)
    brad = Float64(body_radius)
    brad2 = brad * brad

    init_ghost = Bit.set_new(Bit.set_lev_boundary(Int32(0)))
    init_valid = Bit.set_owner(Bit.set_new(Int32(0)))
    AMReX.set_val!(ns, init_ghost)

    AMReX.each_fab(ns) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        _fill_valid_imf!(arr, rx, ry, rz, init_valid)
    end

    AMReX.fill_boundary!(ns, geom)

    AMReX.each_fab(ns) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        _update_node_status_fab!(
            arr, rx, ry, rz, dlo, dhi, plo, dx, is_periodic,
            is_fake_2d, use_body, bcenter, brad2, body_shape,
        )
    end
    return ns
end

function _mark_refined_fab!(arr, rx, ry, rz, fba, rrx::Int, rry::Int, rrz::Int, fake_2d::Bool)
    @inbounds for k in rz
        fk = Int32(fake_2d ? k : k * rrz)
        for j in ry
            fj = Int32(j * rry)
            for i in rx
                fi = Int32(i * rrx)
                if AMReX.contains_cell(fba, fi, fj, fk)
                    arr[i, j, k, 1] = Bit.set_refined(arr[i, j, k, 1])
                end
            end
        end
    end
    return nothing
end

function _mark_refined_nbrs_fab!(arr, rx, ry, rz, k_off::Int)
    @inbounds for k in rz, j in ry, i in rx
        st = arr[i, j, k, 1]
        if !Bit.is_refined(st)
            has_ref = false
            for dk in (-k_off):k_off, dj in -1:1, di in -1:1
                if Bit.is_refined(arr[i + di, j + dj, k + dk, 1])
                    has_ref = true
                    break
                end
            end
            has_ref && (arr[i, j, k, 1] = Bit.set_refined_neighbour(st))
        end
    end
    return nothing
end

function _mark_refined_level!(
        cs::AMReX.JliMultiFab, fba, geom::AMReX.JlGeometry,
        rrx::Int, rry::Int, rrz::Int, fake_2d::Bool, mark_neighbours::Bool,
    )
    if !AMReX.is_host_accessible(cs)
        host_cs = AMReX.pinned_imultifab(cs)
        AMReX.copy_mf_to_host!(host_cs, cs; nghost = -1)
        _mark_refined_level!(host_cs, fba, geom, rrx, rry, rrz, fake_2d, mark_neighbours)
        AMReX.copy_mf_to_device!(cs, host_cs; nghost = -1)
        return nothing
    end
    AMReX.each_fab(cs) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        _mark_refined_fab!(arr, rx, ry, rz, fba, rrx, rry, rrz, fake_2d)
    end
    AMReX.fill_boundary!(cs, geom)

    if mark_neighbours
        k_off = fake_2d ? 0 : 1
        AMReX.each_fab(cs) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            _mark_refined_nbrs_fab!(arr, rx, ry, rz, k_off)
        end
        AMReX.fill_boundary!(cs, geom)
    end
    return nothing
end

function mark_refined_cells!(
        cell_status::AbstractVector{<:AMReX.JliMultiFab},
        g::AbstractAMReXGrid;
        mark_neighbours::Bool = false,
    )
    nlev = AMReX.n_levels(g)
    fake_2d = is_fake_2d(g)
    for lev in 0:(nlev - 2)
        cs = cell_status[lev + 1]
        fba = AMReX.box_array(g, lev + 1)
        rr = AMReX.ref_ratio_tuple(g, lev)
        rrx, rry, rrz = Int(rr[1]), Int(rr[2]), Int(rr[3])
        geom = AMReX.geometry(g, lev)
        _mark_refined_level!(cs, fba, geom, rrx, rry, rrz, fake_2d, mark_neighbours)
    end
    return nothing
end

# Zero-allocation region-bit tagging & bit-slice synchronization
@inline _any_contains(::Tuple{}, ::Float64, ::Float64, ::Float64, ::Int)::Bool = false
@inline function _any_contains(shapes::Tuple, x::Float64, y::Float64, z::Float64, ndim::Int)::Bool
    return contains_point(first(shapes), x, y, z, ndim) || _any_contains(Base.tail(shapes), x, y, z, ndim)
end

@inline _any_in_buffer(::Tuple{}, ::Float64, ::Float64, ::Float64, ::Float64, ::Int)::Bool = false
@inline function _any_in_buffer(shapes::Tuple, x::Float64, y::Float64, z::Float64, buf::Float64, ndim::Int)::Bool
    return in_expanded_buffer(first(shapes), x, y, z, buf, ndim) || _any_in_buffer(Base.tail(shapes), x, y, z, buf, ndim)
end

function _clear_bits_fab!(arr, rx, ry, rz, keep_mask::Int32)
    @inbounds for k in rz, j in ry, i in rx
        arr[i, j, k, 1] = arr[i, j, k, 1] & keep_mask
    end
    return nothing
end

function _mark_region_tuple_fab!(
        arr, rx, ry, rz,
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64}, ndim::Int,
        shapes::S, buf::Float64,
        active_mask::Int32, buffer_mask::Int32, keep_mask::Int32,
    ) where {S <: Tuple}
    has_buf = buf > 0.0
    @inbounds for k in rz, j in ry, i in rx
        s = arr[i, j, k, 1] & keep_mask
        xc, yc, zc = AMReX.cell_center(plo, dx, i, j, k)
        if _any_contains(shapes, xc, yc, zc, ndim)
            s |= active_mask
        elseif has_buf && _any_in_buffer(shapes, xc, yc, zc, buf, ndim)
            s |= buffer_mask
        end
        arr[i, j, k, 1] = s
    end
    return nothing
end

function _mark_region_concrete_vec_fab!(
        arr, rx, ry, rz,
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64}, ndim::Int,
        shapes::AbstractVector{S}, buf::Float64,
        active_mask::Int32, buffer_mask::Int32, keep_mask::Int32,
    ) where {S <: AbstractGeoShape}
    has_buf = buf > 0.0
    @inbounds for k in rz, j in ry, i in rx
        s = arr[i, j, k, 1] & keep_mask
        xc, yc, zc = AMReX.cell_center(plo, dx, i, j, k)
        in_act = false
        for sh in shapes
            if contains_point(sh, xc, yc, zc, ndim)
                in_act = true
                break
            end
        end
        if in_act
            s |= active_mask
        elseif has_buf
            for sh in shapes
                if in_expanded_buffer(sh, xc, yc, zc, buf, ndim)
                    s |= buffer_mask
                    break
                end
            end
        end
        arr[i, j, k, 1] = s
    end
    return nothing
end

function _mark_single_shape_mf!(
        cs::AMReX.JliMultiFab,
        plo::NTuple{3, Float64}, dx::NTuple{3, Float64}, ndim::Int,
        sh::S, buf::Float64,
        active_mask::Int32, buffer_mask::Int32,
    ) where {S <: AbstractGeoShape}
    has_buf = buf > 0.0
    clear_buf_mask = ~buffer_mask
    AMReX.each_fab(cs) do _, vbx, arr
        rx, ry, rz = AMReX.bounds(vbx)
        @inbounds for k in rz, j in ry, i in rx
            s = arr[i, j, k, 1]
            xc, yc, zc = AMReX.cell_center(plo, dx, i, j, k)
            if contains_point(sh, xc, yc, zc, ndim)
                arr[i, j, k, 1] = (s & clear_buf_mask) | active_mask
            elseif has_buf && (s & active_mask) == Int32(0) && in_expanded_buffer(sh, xc, yc, zc, buf, ndim)
                arr[i, j, k, 1] = s | buffer_mask
            end
        end
    end
    return nothing
end

function mark_region_bits!(
        cs::AMReX.JliMultiFab,
        geom::AMReX.JlGeometry,
        shapes::Union{Tuple{Vararg{AbstractGeoShape}}, AbstractVector{<:AbstractGeoShape}};
        buffer_width::Real = 0.0,
        ndim::Integer = 3,
        active_bit::Integer = Bit.iPicActive_,
        buffer_bit::Integer = Bit.iPicBuffer_,
    )
    if !AMReX.is_host_accessible(cs)
        host_cs = AMReX.pinned_imultifab(cs)
        AMReX.copy_mf_to_host!(host_cs, cs; nghost = -1)
        mark_region_bits!(
            host_cs, geom, shapes;
            buffer_width = buffer_width, ndim = ndim,
            active_bit = active_bit, buffer_bit = buffer_bit,
        )
        AMReX.copy_mf_to_device!(cs, host_cs; nghost = -1)
        return cs
    end
    plo = AMReX.prob_lo_tuple(geom)
    dx = AMReX.cell_sizes(geom)
    nd = Int(ndim)
    buf = Float64(buffer_width)
    active_mask = Int32(1) << active_bit
    buffer_mask = Int32(1) << buffer_bit
    keep_mask = ~(active_mask | buffer_mask)

    if shapes isa Tuple
        AMReX.each_fab(cs) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            _mark_region_tuple_fab!(arr, rx, ry, rz, plo, dx, nd, shapes, buf, active_mask, buffer_mask, keep_mask)
        end
    elseif isconcretetype(eltype(shapes))
        AMReX.each_fab(cs) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            _mark_region_concrete_vec_fab!(arr, rx, ry, rz, plo, dx, nd, shapes, buf, active_mask, buffer_mask, keep_mask)
        end
    else
        AMReX.each_fab(cs) do _, vbx, arr
            rx, ry, rz = AMReX.bounds(vbx)
            _clear_bits_fab!(arr, rx, ry, rz, keep_mask)
        end
        for sh in shapes
            _mark_single_shape_mf!(cs, plo, dx, nd, sh, buf, active_mask, buffer_mask)
        end
    end
    AMReX.fill_boundary!(cs, geom)
    return cs
end

function mark_region_bits!(
        cell_status::AbstractVector{<:AMReX.JliMultiFab},
        g::AbstractAMReXGrid,
        shapes::Union{Tuple{Vararg{AbstractGeoShape}}, AbstractVector{<:AbstractGeoShape}};
        buffer_width::Real = 0.0,
        ndim::Integer = hasfield(typeof(g), :ndim) ? Int(getfield(g, :ndim)) : ndim_spatial(g),
        active_bit::Integer = Bit.iPicActive_,
        buffer_bit::Integer = Bit.iPicBuffer_,
    )
    nd = Int(ndim)
    buf = Float64(buffer_width)
    ab = Int32(active_bit)
    bb = Int32(buffer_bit)
    for lev in 0:(AMReX.n_levels(g) - 1)
        mark_region_bits!(
            cell_status[lev + 1], AMReX.geometry(g, lev), shapes;
            buffer_width = buf, ndim = nd, active_bit = ab, buffer_bit = bb,
        )
    end
    return cell_status
end

function _sync_region_bits_fab!(dst_arr, src_arr, rx, ry, rz, mask::Int32, keep::Int32)
    @inbounds for k in rz, j in ry, i in rx
        dst_arr[i, j, k, 1] = (dst_arr[i, j, k, 1] & keep) | (src_arr[i, j, k, 1] & mask)
    end
    return nothing
end

function sync_region_bits!(
        dst::AMReX.JliMultiFab,
        src::AMReX.JliMultiFab,
        geom::AMReX.JlGeometry;
        mask::Int32 = (Int32(1) << Bit.iPicActive_) | (Int32(1) << Bit.iPicBuffer_),
    )
    dst_dev = !AMReX.is_host_accessible(dst)
    src_dev = !AMReX.is_host_accessible(src)
    if dst_dev || src_dev
        host_dst = dst_dev ? AMReX.pinned_imultifab(dst) : dst
        dst_dev && AMReX.copy_mf_to_host!(host_dst, dst; nghost = -1)
        host_src = src_dev ? AMReX.pinned_imultifab(src) : src
        src_dev && AMReX.copy_mf_to_host!(host_src, src; nghost = -1)
        sync_region_bits!(host_dst, host_src, geom; mask = mask)
        dst_dev && AMReX.copy_mf_to_device!(dst, host_dst; nghost = -1)
        return dst
    end
    keep = ~mask
    AMReX.each_fab(dst) do mfi, vbx, dst_arr
        src_arr = AMReX.iarray4(src, mfi)
        rx, ry, rz = AMReX.bounds(vbx)
        _sync_region_bits_fab!(dst_arr, src_arr, rx, ry, rz, mask, keep)
    end
    AMReX.fill_boundary!(dst, geom)
    return dst
end

function sync_region_bits!(
        dst_levels::AbstractVector{<:AMReX.JliMultiFab},
        src_levels::AbstractVector{<:AMReX.JliMultiFab},
        g::AbstractAMReXGrid;
        mask::Int32 = (Int32(1) << Bit.iPicActive_) | (Int32(1) << Bit.iPicBuffer_),
    )
    for lev in 0:(AMReX.n_levels(g) - 1)
        sync_region_bits!(dst_levels[lev + 1], src_levels[lev + 1], AMReX.geometry(g, lev); mask = mask)
    end
    return dst_levels
end

# ------------------------------------------------------------------------------
# MultiFab descriptor cache, GPU stream scope & cell loops
# ------------------------------------------------------------------------------

const _AnyMultiFab = Union{AMReX.JlMultiFab, AMReX.JliMultiFab}
const _OwnedMultiFab = Union{AMReX.JlMultiFabAllocated, AMReX.JliMultiFabAllocated}
const _DescAndDims = Tuple{AMReX.BatchedMFDescriptor, NTuple{3, Int32}}

const _MF_DESC_CACHE = WeakKeyDict{Any, Any}()

function _build_descriptor_and_dims(mf::_AnyMultiFab)
    mx, my, mz = Int32(0), Int32(0), Int32(0)
    for e in AMReX._collect_raw_fab_batch(mf)
        mx = max(mx, e.fab_nx)
        my = max(my, e.fab_ny)
        mz = max(mz, e.fab_nz)
    end
    return (AMReX.batched_mf_descriptor(mf), (mx, my, mz))
end

# Non-owning references may be temporaries for a MultiFab that C++ can free or replace.
amrex_mf_descriptor_and_dims(mf::_AnyMultiFab)::_DescAndDims = _build_descriptor_and_dims(mf)
function amrex_mf_descriptor_and_dims(mf::_OwnedMultiFab)::_DescAndDims
    cached = get(_MF_DESC_CACHE, mf, nothing)
    cached === nothing || return cached::_DescAndDims
    pair = _build_descriptor_and_dims(mf)
    _MF_DESC_CACHE[mf] = pair
    return pair
end

amrex_mf_descriptor(mf::_AnyMultiFab) = amrex_mf_descriptor_and_dims(mf)[1]

clear_amrex_descriptor_cache!()::Nothing = (empty!(_MF_DESC_CACHE); nothing)
clear_amrex_descriptor_cache!(mf::_AnyMultiFab)::Nothing = (delete!(_MF_DESC_CACHE, mf); nothing)

function with_amrex_stream(f::F, on_gpu::Bool; sync_on_exit::Bool = false) where {F}
    (on_gpu && AMReX.is_gpu_build()) || return f()
    nested = _AMREX_STREAM_DEPTH[] > 0
    _AMREX_STREAM_DEPTH[] += 1
    try
        nested || return AMReX.with_julia_stream(f; sync_on_exit = sync_on_exit)
        res = f()
        sync_on_exit && AMReX.sync_julia_stream!()
        return res
    finally
        _AMREX_STREAM_DEPTH[] -= 1
    end
end

with_amrex_stream(f::F; sync_on_exit::Bool = false) where {F} =
    with_amrex_stream(f, true; sync_on_exit = sync_on_exit)
with_amrex_stream(f::F, mf::_AnyMultiFab; sync_on_exit::Bool = false) where {F} =
    with_amrex_stream(f, AMReX.is_device_accessible(mf); sync_on_exit = sync_on_exit)
function with_amrex_stream(f::F, g::AbstractAMReXGrid; sync_on_exit::Bool = false) where {F}
    on_gpu = hasfield(typeof(g), :is_gpu) ? getfield(g, :is_gpu)::Bool : true
    return with_amrex_stream(f, on_gpu; sync_on_exit = sync_on_exit)
end

@inline _host_array4(mf::AMReX.JlMultiFab, mfi) = AMReX.array4(mf, mfi)
@inline _host_array4(mf::AMReX.JliMultiFab, mfi) = AMReX.iarray4(mf, mfi)

@inline _grow_range(r::UnitRange{Int}, n::Int) = (first(r) - n):(last(r) + n)

function _cells_fab!(f::F, rx, ry, rz, arrs::A, params::P)::Nothing where {F, A <: Tuple, P}
    # A call left out of line prevents vectorization.
    @inbounds for k in rz, j in ry, i in rx
        @inline f(i, j, k, arrs..., params)
    end
    return nothing
end

function parallel_for_cells!(
        f::F, on::_AnyMultiFab, mfs::M, params::P = nothing;
        nghost::Union{Integer, NTuple{3, Integer}} = (0, 0, 0), workgroup::Int = 128,
    )::Nothing where {F, M <: Tuple, P}
    ng = _nghost3(nghost)
    if AMReX.is_device_accessible(on)
        _gpu_parallel_for_cells!(f, on, mfs, params, ng, workgroup)
        return nothing
    end
    AMReX.each_fab(on; tiling = false) do mfi, vbx, _
        rx, ry, rz = map(_grow_range, AMReX.bounds(vbx), ng)
        arrs = map(mf -> _host_array4(mf, mfi), mfs)
        _cells_fab!(f, rx, ry, rz, arrs, params)
    end
    return nothing
end

function __init__()
    LingXiaoBase._AMREX_GPU_DEVICE_FN[] = () -> (
        AMReX.amrex_initialized() && AMReX.is_gpu_build() ? Int(AMReX.amrex_gpu_device_id()) : -1
    )
    return nothing
end

end # module LingXiaoBaseAMReXExt
