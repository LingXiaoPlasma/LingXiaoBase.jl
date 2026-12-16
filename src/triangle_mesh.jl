# Closed triangulated surface mesh (.obj / ASCII & binary .stl) with flat-array BVH
# exact 3D signed-distance queries, angle-weighted pseudonormals, and 2D cross-section slicing.
# Direct Julia port of FLEKS TriangleMesh.h / TriangleMesh.cpp.

"""
    BVHNode{FT<:AbstractFloat}

Flat-array AABB BVH node for [`TriangleMeshShape`](@ref).
When `count > 0`, `left` is the 1-based start index into `bvh_tri_indices` and `count` is
the number of leaf triangles. When `count <= 0`, `left` is the 1-based left child node
index and `-count` is the 1-based right child node index.
"""
struct BVHNode{FT <: AbstractFloat}
    lo::SVector{3, FT}
    hi::SVector{3, FT}
    left::Int32
    count::Int32
end

"""
    SliceSeg2D{FT<:AbstractFloat}

Oriented 2D cross-section contour segment in the `(x, y)` plane with outward unit normal
`(nx, ny)`.
"""
struct SliceSeg2D{FT <: AbstractFloat}
    ax::FT
    ay::FT
    bx::FT
    by::FT
    nx::FT
    ny::FT
end

"""
    TriangleMeshShape{FT<:AbstractFloat, ...} <: AbstractGeoShape

Closed triangulated surface mesh with BVH-accelerated exact 3D signed distance,
angle-weighted pseudonormals (Bærentzen & Aanæs 2005), and exact 2D cross-section slicing
for `ndim == 2` / Fake-2D simulations.

Construct via [`load_triangle_mesh`](@ref) or directly from `(vertices, triangles)`.
"""
struct TriangleMeshShape{
        FT <: AbstractFloat,
        V3 <: AbstractVector{SVector{3, FT}},
        VI3 <: AbstractVector{SVector{3, Int32}},
        VE3 <: AbstractVector{NTuple{3, SVector{3, FT}}},
        BN <: AbstractVector{BVHNode{FT}},
        BI <: AbstractVector{Int32},
        SS <: AbstractVector{SliceSeg2D{FT}},
    } <: AbstractGeoShape
    vertices::V3
    triangles::VI3
    face_normals::V3
    vertex_normals::V3
    edge_normals::VE3
    bvh_nodes::BN
    bvh_tri_indices::BI
    bb_lo::SVector{3, FT}
    bb_hi::SVector{3, FT}
    center::SVector{3, FT}
    bounding_radius_3d::FT
    char_len::FT
    slice_segs::SS
    slice_lo::SVector{2, FT}
    slice_hi::SVector{2, FT}
    slice_z::FT
    slice_center::SVector{2, FT}
    slice_bounding_radius::FT
end

@inline _shape_ft(::TriangleMeshShape{FT}) where {FT} = FT

# ---------------------------------------------------------------------------
# Vector & Topology Helpers
# ---------------------------------------------------------------------------

@inline function _cross3(a::SVector{3, FT}, b::SVector{3, FT})::SVector{3, FT} where {FT}
    return SVector{3, FT}(
        a[2] * b[3] - a[3] * b[2],
        a[3] * b[1] - a[1] * b[3],
        a[1] * b[2] - a[2] * b[1],
    )
end

@inline function _normalize3(
        a::SVector{3, FT},
        fallback::SVector{3, FT} = zero(SVector{3, FT}),
    )::SVector{3, FT} where {FT}
    n2 = a[1] * a[1] + a[2] * a[2] + a[3] * a[3]
    n2 <= zero(FT) && return fallback
    return a * inv(sqrt(n2))
end

@inline _undirected_edge(a::Int32, b::Int32)::Tuple{Int32, Int32} = a < b ? (a, b) : (b, a)

# ---------------------------------------------------------------------------
# Vertex Welding & Mesh File Parsers (.obj, ASCII & Binary .stl)
# ---------------------------------------------------------------------------

function _weld_triangle_soup(raw_verts::Vector{SVector{3, FT}}) where {FT <: AbstractFloat}
    out_verts = SVector{3, FT}[]
    out_tris = SVector{3, Int32}[]
    isempty(raw_verts) && return (out_verts, out_tris)

    lo = raw_verts[1]
    hi = raw_verts[1]
    @inbounds for v in raw_verts
        lo = min.(lo, v)
        hi = max.(hi, v)
    end
    span = hi - lo
    diag = sqrt(span[1]^2 + span[2]^2 + span[3]^2)
    diag <= zero(FT) && return (out_verts, out_tris)

    tol = FT(1.0e-7) * diag
    tol2 = tol * tol
    inv_tol = inv(tol)

    grid = Dict{NTuple{3, Int64}, Vector{Int32}}()
    sizehint!(grid, length(raw_verts) ÷ 2 + 16)

    @inline function get_welded_idx(p::SVector{3, FT})::Int32
        cx = floor(Int64, (p[1] - lo[1]) * inv_tol)
        cy = floor(Int64, (p[2] - lo[2]) * inv_tol)
        cz = floor(Int64, (p[3] - lo[3]) * inv_tol)
        for dz in Int64(-1):Int64(1), dy in Int64(-1):Int64(1), dx in Int64(-1):Int64(1)
            bucket = get(grid, (cx + dx, cy + dy, cz + dz), nothing)
            bucket === nothing && continue
            @inbounds for idx in bucket
                d = out_verts[idx] - p
                if d[1]^2 + d[2]^2 + d[3]^2 <= tol2
                    return idx
                end
            end
        end
        push!(out_verts, p)
        new_idx = Int32(length(out_verts))
        key = (cx, cy, cz)
        bucket = get(grid, key, nothing)
        if bucket === nothing
            grid[key] = Int32[new_idx]
        else
            push!(bucket, new_idx)
        end
        return new_idx
    end

    n_tri = length(raw_verts) ÷ 3
    sizehint!(out_tris, n_tri)
    @inbounds for t in 1:n_tri
        base = 3 * (t - 1)
        i0 = get_welded_idx(raw_verts[base + 1])
        i1 = get_welded_idx(raw_verts[base + 2])
        i2 = get_welded_idx(raw_verts[base + 3])
        push!(out_tris, SVector{3, Int32}(i0, i1, i2))
    end
    return (out_verts, out_tris)
end

function _parse_obj(path::AbstractString, ::Type{FT}) where {FT <: AbstractFloat}
    isfile(path) || throw(ArgumentError("TriangleMeshShape: cannot open OBJ file '$path'."))
    verts = SVector{3, FT}[]
    tris = SVector{3, Int32}[]
    face_idx = Int32[]

    open(path, "r") do io
        for raw_line in eachline(io)
            s = strip(raw_line)
            (isempty(s) || startswith(s, '#')) && continue
            toks = split(s)
            isempty(toks) && continue
            tag = toks[1]
            if tag == "v"
                length(toks) >= 4 || throw(
                    ArgumentError("TriangleMeshShape: malformed vertex line in '$path'."),
                )
                x = parse(FT, toks[2])
                y = parse(FT, toks[3])
                z = parse(FT, toks[4])
                push!(verts, SVector{3, FT}(x, y, z))
            elseif tag == "f"
                empty!(face_idx)
                n_v = length(verts)
                for k in 2:length(toks)
                    tok = toks[k]
                    slash = findfirst('/', tok)
                    v_str = slash === nothing ? tok : tok[1:prevind(tok, slash)]
                    isempty(v_str) && continue
                    raw_idx = parse(Int, v_str)
                    idx = raw_idx > 0 ? raw_idx : (n_v + raw_idx + 1)
                    (1 <= idx <= n_v) || throw(
                        ArgumentError(
                            "TriangleMeshShape: out-of-range face vertex index in '$path'.",
                        ),
                    )
                    push!(face_idx, Int32(idx))
                end
                for k in 2:(length(face_idx) - 1)
                    push!(tris, SVector{3, Int32}(face_idx[1], face_idx[k], face_idx[k + 1]))
                end
            end
        end
    end
    return (verts, tris)
end

function _ascii_probe_lower(bytes::Vector{UInt8}, n::Int)::Union{Nothing, String}
    buf = Vector{UInt8}(undef, n)
    @inbounds for i in 1:n
        c = bytes[i]
        if (c < 0x20 && c != 0x0a && c != 0x0d && c != 0x09) || c > 0x7e
            return nothing
        end
        buf[i] = (0x41 <= c <= 0x5a) ? (c + 0x20) : c
    end
    return String(buf)
end

function _looks_like_binary_stl(bytes::Vector{UInt8})::Bool
    length(bytes) < 84 && return false
    n_tri = ltoh(reinterpret(UInt32, @view bytes[81:84])[1])
    expected_size = Int64(84) + Int64(50) * Int64(n_tri)
    length(bytes) == expected_size || return false

    probe_end = min(length(bytes), 512)
    head = _ascii_probe_lower(bytes, probe_end)
    head === nothing && return true
    if occursin("facet", head) && occursin("vertex", head)
        return false
    end
    return true
end

function _read_f32_le(bytes::Vector{UInt8}, off::Int)::Float32
    val = UInt32(bytes[off]) |
        (UInt32(bytes[off + 1]) << 8) |
        (UInt32(bytes[off + 2]) << 16) |
        (UInt32(bytes[off + 3]) << 24)
    return reinterpret(Float32, val)
end

function _parse_stl(path::AbstractString, ::Type{FT}) where {FT <: AbstractFloat}
    isfile(path) || throw(ArgumentError("TriangleMeshShape: cannot open STL file '$path'."))
    bytes = read(path)
    isempty(bytes) && throw(ArgumentError("TriangleMeshShape: STL file '$path' is empty."))

    raw_verts = SVector{3, FT}[]
    if _looks_like_binary_stl(bytes)
        n_tri = Int(ltoh(reinterpret(UInt32, @view bytes[81:84])[1]))
        sizehint!(raw_verts, 3 * n_tri)
        @inbounds for t in 1:n_tri
            rec = 85 + (t - 1) * 50
            for iv in 0:2
                vp = rec + 12 + iv * 12
                x = FT(_read_f32_le(bytes, vp))
                y = FT(_read_f32_le(bytes, vp + 4))
                z = FT(_read_f32_le(bytes, vp + 8))
                push!(raw_verts, SVector{3, FT}(x, y, z))
            end
        end
    else
        content = String(bytes)
        toks = split(content)
        i = 1
        n_tok = length(toks)
        while i <= n_tok
            if lowercase(toks[i]) == "vertex"
                i + 3 <= n_tok || throw(
                    ArgumentError("TriangleMeshShape: malformed ASCII STL vertex in '$path'."),
                )
                x = parse(FT, toks[i + 1])
                y = parse(FT, toks[i + 2])
                z = parse(FT, toks[i + 3])
                push!(raw_verts, SVector{3, FT}(x, y, z))
                i += 4
            else
                i += 1
            end
        end
        length(raw_verts) % 3 == 0 || throw(
            ArgumentError(
                "TriangleMeshShape: ASCII STL vertex count is not a multiple of 3 in '$path'.",
            ),
        )
    end
    return _weld_triangle_soup(raw_verts)
end

# ---------------------------------------------------------------------------
# Derived Data, Pseudonormals, BVH Builder, and 2D Cross-Section Slicing
# ---------------------------------------------------------------------------

function _build_derived_data(
        vertices::Vector{SVector{3, FT}},
        triangles::Vector{SVector{3, Int32}},
        center::SVector{3, FT},
    ) where {FT <: AbstractFloat}
    n_v = length(vertices)
    n_t = length(triangles)

    bb_lo = SVector{3, FT}(FT(Inf), FT(Inf), FT(Inf))
    bb_hi = SVector{3, FT}(-FT(Inf), -FT(Inf), -FT(Inf))
    max_r2 = zero(FT)
    @inbounds for v in vertices
        bb_lo = min.(bb_lo, v)
        bb_hi = max.(bb_hi, v)
        d = v - center
        max_r2 = max(max_r2, d[1]^2 + d[2]^2 + d[3]^2)
    end
    br_3d = sqrt(max_r2)
    span = bb_hi - bb_lo
    char_len = sqrt(span[1]^2 + span[2]^2 + span[3]^2)

    face_normals = fill(SVector{3, FT}(zero(FT), zero(FT), one(FT)), n_t)
    vertex_normals = fill(zero(SVector{3, FT}), n_v)
    edge_normals = Vector{NTuple{3, SVector{3, FT}}}(undef, n_t)

    edge_normal_sum = Dict{Tuple{Int32, Int32}, SVector{3, FT}}()
    sizehint!(edge_normal_sum, 2 * n_t)

    @inbounds for t in 1:n_t
        tri = triangles[t]
        i0, i1, i2 = tri[1], tri[2], tri[3]
        v0, v1, v2 = vertices[i0], vertices[i1], vertices[i2]
        fn = _normalize3(_cross3(v1 - v0, v2 - v0))
        face_normals[t] = fn

        # Angle-weighted vertex pseudonormals (Bærentzen & Aanæs 2005).
        pts = (v0, v1, v2)
        idxs = (i0, i1, i2)
        for c in 1:3
            p_c = pts[c]
            e_prev = _normalize3(pts[mod1(c + 2, 3)] - p_c)
            e_next = _normalize3(pts[mod1(c + 1, 3)] - p_c)
            cos_a = clamp(dot(e_prev, e_next), -one(FT), one(FT))
            angle = acos(cos_a)
            vertex_normals[idxs[c]] += fn * angle
        end

        for e in 1:3
            ue = _undirected_edge(tri[e], tri[mod1(e + 1, 3)])
            edge_normal_sum[ue] = get(edge_normal_sum, ue, zero(SVector{3, FT})) + fn
        end
    end

    fallback_v = SVector{3, FT}(zero(FT), zero(FT), one(FT))
    @inbounds for i in 1:n_v
        vertex_normals[i] = _normalize3(vertex_normals[i], fallback_v)
    end

    @inbounds for t in 1:n_t
        tri = triangles[t]
        fn = face_normals[t]
        en1 = _normalize3(edge_normal_sum[_undirected_edge(tri[1], tri[2])], fn)
        en2 = _normalize3(edge_normal_sum[_undirected_edge(tri[2], tri[3])], fn)
        en3 = _normalize3(edge_normal_sum[_undirected_edge(tri[3], tri[1])], fn)
        edge_normals[t] = (en1, en2, en3)
    end

    return (face_normals, vertex_normals, edge_normals, bb_lo, bb_hi, br_3d, char_len)
end

function _build_bvh_node!(
        nodes::Vector{BVHNode{FT}},
        tri_indices::Vector{Int32},
        start::Int,
        stop::Int,
        tri_min::Vector{SVector{3, FT}},
        tri_max::Vector{SVector{3, FT}},
        tri_cen::Vector{SVector{3, FT}},
    )::Int32 where {FT <: AbstractFloat}
    push!(
        nodes,
        BVHNode{FT}(
            SVector{3, FT}(zero(FT), zero(FT), zero(FT)),
            SVector{3, FT}(zero(FT), zero(FT), zero(FT)),
            Int32(0),
            Int32(0),
        ),
    )
    node_idx = length(nodes)

    lo = SVector{3, FT}(FT(Inf), FT(Inf), FT(Inf))
    hi = SVector{3, FT}(-FT(Inf), -FT(Inf), -FT(Inf))
    c_lo = lo
    c_hi = hi
    @inbounds for k in start:stop
        t = tri_indices[k]
        lo = min.(lo, tri_min[t])
        hi = max.(hi, tri_max[t])
        c_lo = min.(c_lo, tri_cen[t])
        c_hi = max.(c_hi, tri_cen[t])
    end

    count = stop - start + 1
    max_leaf_tris = 8
    if count <= max_leaf_tris
        nodes[node_idx] = BVHNode{FT}(lo, hi, Int32(start), Int32(count))
        return Int32(node_idx)
    end

    c_span = c_hi - c_lo
    axis = 1
    max_span = c_span[1]
    if c_span[2] > max_span
        max_span = c_span[2]
        axis = 2
    end
    if c_span[3] > max_span
        max_span = c_span[3]
        axis = 3
    end

    mid_offset = count ÷ 2
    mid = start + mid_offset - 1
    if max_span > zero(FT)
        sub = @view tri_indices[start:stop]
        partialsort!(sub, mid_offset; by = t -> @inbounds tri_cen[t][axis])
    end

    left_child = _build_bvh_node!(nodes, tri_indices, start, mid, tri_min, tri_max, tri_cen)
    right_child = _build_bvh_node!(
        nodes, tri_indices, mid + 1, stop, tri_min, tri_max, tri_cen,
    )
    nodes[node_idx] = BVHNode{FT}(lo, hi, left_child, -right_child)
    return Int32(node_idx)
end

function _build_bvh(
        vertices::Vector{SVector{3, FT}},
        triangles::Vector{SVector{3, Int32}},
    ) where {FT <: AbstractFloat}
    n_t = length(triangles)
    nodes = BVHNode{FT}[]
    tri_indices = Int32[Int32(t) for t in 1:n_t]
    n_t == 0 && return (nodes, tri_indices)

    tri_min = Vector{SVector{3, FT}}(undef, n_t)
    tri_max = Vector{SVector{3, FT}}(undef, n_t)
    tri_cen = Vector{SVector{3, FT}}(undef, n_t)
    inv3 = inv(FT(3))
    @inbounds for t in 1:n_t
        tri = triangles[t]
        a = vertices[tri[1]]
        b = vertices[tri[2]]
        c = vertices[tri[3]]
        tri_min[t] = min.(a, min.(b, c))
        tri_max[t] = max.(a, max.(b, c))
        tri_cen[t] = (a + b + c) * inv3
    end

    sizehint!(nodes, 2 * n_t)
    _build_bvh_node!(nodes, tri_indices, 1, n_t, tri_min, tri_max, tri_cen)
    return (nodes, tri_indices)
end

function _extract_2d_slice_at!(
        segs::Vector{SliceSeg2D{FT}},
        vertices::Vector{SVector{3, FT}},
        triangles::Vector{SVector{3, Int32}},
        face_normals::Vector{SVector{3, FT}},
        z_plane::FT,
        seg_tol2::FT,
    ) where {FT <: AbstractFloat}
    empty!(segs)
    x_lo = FT(Inf)
    y_lo = FT(Inf)
    x_hi = -FT(Inf)
    y_hi = -FT(Inf)

    @inbounds for t in eachindex(triangles)
        fn = face_normals[t]
        fn[1]^2 + fn[2]^2 <= FT(1.0e-24) && continue

        tri = triangles[t]
        # Symbolic perturbation z = z_plane + 0+ avoids duplicate/spurious segments on shared edges and caps.
        a1 = vertices[tri[1]][3] > z_plane
        a2 = vertices[tri[2]][3] > z_plane
        a3 = vertices[tri[3]][3] > z_plane
        n_above = Int(a1) + Int(a2) + Int(a3)
        (n_above == 0 || n_above == 3) && continue

        want = (n_above == 2)
        singleton = if a1 != want
            1
        elseif a2 != want
            2
        else
            3
        end
        o1 = mod1(singleton + 1, 3)
        o2 = mod1(singleton + 2, 3)

        vs = vertices[tri[singleton]]
        v1 = vertices[tri[o1]]
        v2 = vertices[tri[o2]]
        denom1 = v1[3] - vs[3]
        denom2 = v2[3] - vs[3]
        (abs(denom1) <= zero(FT) || abs(denom2) <= zero(FT)) && continue

        u1 = (z_plane - vs[3]) / denom1
        u2 = (z_plane - vs[3]) / denom2
        ax = vs[1] + u1 * (v1[1] - vs[1])
        ay = vs[2] + u1 * (v1[2] - vs[2])
        bx = vs[1] + u2 * (v2[1] - vs[1])
        by = vs[2] + u2 * (v2[2] - vs[2])

        ex = bx - ax
        ey = by - ay
        len2 = ex * ex + ey * ey
        len2 <= seg_tol2 && continue

        inv_len = inv(sqrt(len2))
        nx = ey * inv_len
        ny = -ex * inv_len
        if nx * fn[1] + ny * fn[2] < zero(FT)
            nx = -nx
            ny = -ny
        end

        push!(segs, SliceSeg2D{FT}(ax, ay, bx, by, nx, ny))
        x_lo = min(x_lo, min(ax, bx))
        y_lo = min(y_lo, min(ay, by))
        x_hi = max(x_hi, max(ax, bx))
        y_hi = max(y_hi, max(ay, by))
    end

    if isempty(segs)
        return (
            SVector{2, FT}(zero(FT), zero(FT)),
            SVector{2, FT}(zero(FT), zero(FT)),
            SVector{2, FT}(zero(FT), zero(FT)),
        )
    end
    lo2 = SVector{2, FT}(x_lo, y_lo)
    hi2 = SVector{2, FT}(x_hi, y_hi)
    ctr2 = FT(0.5) * (lo2 + hi2)
    return (lo2, hi2, ctr2)
end

function _build_2d_slice(
        vertices::Vector{SVector{3, FT}},
        triangles::Vector{SVector{3, Int32}},
        face_normals::Vector{SVector{3, FT}},
        bb_lo::SVector{3, FT},
        bb_hi::SVector{3, FT},
        char_len::FT,
        z_slice::FT,
    ) where {FT <: AbstractFloat}
    segs = SliceSeg2D{FT}[]
    isempty(triangles) && return (
        segs,
        zero(SVector{2, FT}),
        zero(SVector{2, FT}),
        zero(SVector{2, FT}),
        zero(FT),
    )

    seg_tol = FT(1.0e-12) * max(one(FT), char_len)
    seg_tol2 = seg_tol * seg_tol

    lo2, hi2, ctr2 = _extract_2d_slice_at!(
        segs, vertices, triangles, face_normals, z_slice, seg_tol2,
    )
    # Handle meshes whose top cap sits flush on z = z_slice.
    if isempty(segs) && bb_lo[3] <= z_slice <= bb_hi[3] && bb_hi[3] > bb_lo[3]
        lo2, hi2, ctr2 = _extract_2d_slice_at!(
            segs, vertices, triangles, face_normals,
            z_slice - FT(1.0e-6) * (bb_hi[3] - bb_lo[3]), seg_tol2,
        )
    end

    br2d = zero(FT)
    if !isempty(segs)
        max_r2 = zero(FT)
        @inbounds for s in segs
            d2a = (s.ax - ctr2[1])^2 + (s.ay - ctr2[2])^2
            d2b = (s.bx - ctr2[1])^2 + (s.by - ctr2[2])^2
            max_r2 = max(max_r2, max(d2a, d2b))
        end
        br2d = sqrt(max_r2)
    end
    return (segs, lo2, hi2, ctr2, br2d)
end

# ---------------------------------------------------------------------------
# Constructors & Loaders
# ---------------------------------------------------------------------------

"""
    TriangleMeshShape(vertices, triangles; center=nothing, z_slice=nothing)

Build a [`TriangleMeshShape`](@ref) directly from pre-transformed `vertices` and 1-based
`triangles`, precomputing pseudonormals, the BVH, and the 2D slice at `z_slice`.
"""
function TriangleMeshShape(
        vertices::AbstractVector{SVector{3, FT}},
        triangles::AbstractVector{SVector{3, Int32}};
        center::Union{Nothing, NTuple{3, Real}, SVector{3, <:Real}} = nothing,
        z_slice::Union{Nothing, Real} = nothing,
    ) where {FT <: AbstractFloat}
    verts = vertices isa Vector{SVector{3, FT}} ? copy(vertices) : collect(SVector{3, FT}, vertices)
    tris = triangles isa Vector{SVector{3, Int32}} ? copy(triangles) : collect(SVector{3, Int32}, triangles)
    isempty(verts) && throw(ArgumentError("TriangleMeshShape: vertices cannot be empty."))
    isempty(tris) && throw(ArgumentError("TriangleMeshShape: triangles cannot be empty."))

    ctr = if center === nothing
        lo = verts[1]
        hi = verts[1]
        @inbounds for v in verts
            lo = min.(lo, v)
            hi = max.(hi, v)
        end
        FT(0.5) * (lo + hi)
    else
        SVector{3, FT}(FT(center[1]), FT(center[2]), FT(center[3]))
    end

    face_n, vert_n, edge_n, bb_lo, bb_hi, br_3d, char_len = _build_derived_data(verts, tris, ctr)
    bvh_nodes, bvh_tri_idx = _build_bvh(verts, tris)
    zs = z_slice === nothing ? ctr[3] : FT(z_slice)
    segs, s_lo, s_hi, s_ctr, s_br = _build_2d_slice(
        verts, tris, face_n, bb_lo, bb_hi, char_len, zs,
    )

    return TriangleMeshShape{
        FT,
        typeof(verts),
        typeof(tris),
        typeof(edge_n),
        typeof(bvh_nodes),
        typeof(bvh_tri_idx),
        typeof(segs),
    }(
        verts, tris, face_n, vert_n, edge_n, bvh_nodes, bvh_tri_idx,
        bb_lo, bb_hi, ctr, br_3d, char_len,
        segs, s_lo, s_hi, zs, s_ctr, s_br,
    )
end

function _load_raw_triangle_mesh(
        path::AbstractString;
        scale::Real = 1.0,
        center::Union{NTuple{3, Real}, SVector{3, <:Real}} = (0.0, 0.0, 0.0),
        rot_deg::Union{NTuple{3, Real}, SVector{3, <:Real}} = (0.0, 0.0, 0.0),
        FT::Type{<:AbstractFloat} = Float64,
    )
    sc = FT(scale)
    sc > zero(FT) || throw(ArgumentError("TriangleMeshShape: scale must be positive (got $scale)."))
    ctr = SVector{3, FT}(FT(center[1]), FT(center[2]), FT(center[3]))

    lower_name = lowercase(String(path))
    verts, tris = if endswith(lower_name, ".obj")
        _parse_obj(path, FT)
    elseif endswith(lower_name, ".stl")
        _parse_stl(path, FT)
    else
        isfile(path) || throw(ArgumentError("TriangleMeshShape: cannot open mesh file '$path'."))
        bytes = read(path)
        probe_end = min(length(bytes), 512)
        head = _ascii_probe_lower(bytes, probe_end)
        is_bin_stl = length(bytes) >= 84 &&
            Int64(length(bytes)) == Int64(84) + Int64(50) * Int64(ltoh(reinterpret(UInt32, @view bytes[81:84])[1]))
        if (head !== nothing && occursin("facet", head)) || is_bin_stl
            _parse_stl(path, FT)
        else
            _parse_obj(path, FT)
        end
    end

    (isempty(verts) || isempty(tris)) && throw(
        ArgumentError("TriangleMeshShape: mesh file '$path' contains no triangles."),
    )

    # Apply scale, extrinsic X -> Y -> Z Euler rotation (R = Rz * Ry * Rx), and translation.
    rx = FT(rot_deg[1])
    ry = FT(rot_deg[2])
    rz = FT(rot_deg[3])
    cx = cosd(rx); sx = sind(rx)
    cy = cosd(ry); sy = sind(ry)
    cz = cosd(rz); sz = sind(rz)

    r00 = cz * cy
    r01 = cz * sy * sx - sz * cx
    r02 = cz * sy * cx + sz * sx
    r10 = sz * cy
    r11 = sz * sy * sx + cz * cx
    r12 = sz * sy * cx - cz * sx
    r20 = -sy
    r21 = cy * sx
    r22 = cy * cx

    lo = SVector{3, FT}(FT(Inf), FT(Inf), FT(Inf))
    hi = SVector{3, FT}(-FT(Inf), -FT(Inf), -FT(Inf))
    @inbounds for i in eachindex(verts)
        v = verts[i]
        x = v[1] * sc
        y = v[2] * sc
        z = v[3] * sc
        vt = SVector{3, FT}(
            r00 * x + r01 * y + r02 * z + ctr[1],
            r10 * x + r11 * y + r12 * z + ctr[2],
            r20 * x + r21 * y + r22 * z + ctr[3],
        )
        verts[i] = vt
        lo = min.(lo, vt)
        hi = max.(hi, vt)
    end

    span = hi - lo
    raw_diag = sqrt(span[1]^2 + span[2]^2 + span[3]^2)
    area_tol = FT(1.0e-30) * raw_diag * raw_diag

    clean_tris = SVector{3, Int32}[]
    sizehint!(clean_tris, length(tris))
    n_degenerate = 0
    @inbounds for tri in tris
        e1 = verts[tri[2]] - verts[tri[1]]
        e2 = verts[tri[3]] - verts[tri[1]]
        c = _cross3(e1, e2)
        if sqrt(c[1]^2 + c[2]^2 + c[3]^2) <= area_tol
            n_degenerate += 1
            continue
        end
        push!(clean_tris, tri)
    end
    if n_degenerate > 0
        @warn "TriangleMeshShape '$path' dropped $n_degenerate degenerate zero-area triangle(s)."
    end
    isempty(clean_tris) && throw(
        ArgumentError("TriangleMeshShape: all triangles in '$path' are degenerate."),
    )
    tris = clean_tris

    # Signed volume shifted by AABB midpoint for numerical conditioning.
    ref_pt = FT(0.5) * (lo + hi)
    signed_vol = zero(FT)
    @inbounds for tri in tris
        a = verts[tri[1]] - ref_pt
        b = verts[tri[2]] - ref_pt
        c = verts[tri[3]] - ref_pt
        signed_vol += dot(a, _cross3(b, c))
    end
    signed_vol /= FT(6)

    if abs(signed_vol) <= FT(1.0e-30) * raw_diag^3
        throw(ArgumentError("TriangleMeshShape: mesh '$path' has zero enclosed volume."))
    end
    if signed_vol < zero(FT)
        @inbounds for t in eachindex(tris)
            tri = tris[t]
            tris[t] = SVector{3, Int32}(tri[1], tri[3], tri[2])
        end
        @warn "TriangleMeshShape '$path' had inward winding (negative volume); flipped orientation to outward."
    end

    # Watertight / manifold topology diagnostic.
    edge_counts = Dict{Tuple{Int32, Int32}, Int}()
    dir_balance = Dict{Tuple{Int32, Int32}, Int}()
    sizehint!(edge_counts, 2 * length(tris))
    sizehint!(dir_balance, 2 * length(tris))
    @inbounds for tri in tris
        for e in 1:3
            a = tri[e]
            b = tri[mod1(e + 1, 3)]
            ue = _undirected_edge(a, b)
            edge_counts[ue] = get(edge_counts, ue, 0) + 1
            dir_balance[ue] = get(dir_balance, ue, 0) + (a < b ? 1 : -1)
        end
    end
    n_open = 0
    n_non_manifold = 0
    n_mismatch = 0
    for (ue, cnt) in edge_counts
        if cnt == 1
            n_open += 1
        elseif cnt > 2
            n_non_manifold += 1
        elseif dir_balance[ue] != 0
            n_mismatch += 1
        end
    end
    if n_open > 0 || n_non_manifold > 0 || n_mismatch > 0
        @warn "TriangleMeshShape '$path' is not a clean closed manifold (open=$n_open, non_manifold=$n_non_manifold, inconsistent=$n_mismatch)."
    end

    return (verts, tris, ctr)
end

"""
    load_triangle_mesh(path; scale=1.0, center=(0,0,0), rot_deg=(0,0,0), z_slice=nothing, FT=Float64)
        -> TriangleMeshShape{FT}

Load a closed Wavefront `.obj` or ASCII/binary `.stl` surface mesh from `path`, apply
uniform `scale`, extrinsic `X -> Y -> Z` Euler rotations `rot_deg` (degrees), and
translation `center`, validate closed orientation, and construct a [`TriangleMeshShape`](@ref).
"""
function load_triangle_mesh(
        path::AbstractString;
        scale::Real = 1.0,
        center::Union{NTuple{3, Real}, SVector{3, <:Real}} = (0.0, 0.0, 0.0),
        rot_deg::Union{NTuple{3, Real}, SVector{3, <:Real}} = (0.0, 0.0, 0.0),
        z_slice::Union{Nothing, Real} = nothing,
        FT::Type{<:AbstractFloat} = Float64,
    )::TriangleMeshShape{FT}
    verts, tris, ctr = _load_raw_triangle_mesh(
        path; scale = scale, center = center, rot_deg = rot_deg, FT = FT,
    )
    return TriangleMeshShape(verts, tris; center = ctr, z_slice = z_slice)
end

# ---------------------------------------------------------------------------
# Exact Closest-Point / Signed-Distance / 2D Slice Queries
# ---------------------------------------------------------------------------

const _FEAT_VERT0 = Int32(0)
const _FEAT_VERT1 = Int32(1)
const _FEAT_VERT2 = Int32(2)
const _FEAT_EDGE01 = Int32(3)
const _FEAT_EDGE12 = Int32(4)
const _FEAT_EDGE20 = Int32(5)
const _FEAT_FACE = Int32(6)

# Ericson, Real-Time Collision Detection, Sec. 5.1.5
@inline function _closest_point_on_triangle(
        p::SVector{3, FT}, a::SVector{3, FT}, b::SVector{3, FT}, c::SVector{3, FT},
    )::Tuple{SVector{3, FT}, FT, Int32} where {FT <: AbstractFloat}
    ab = b - a
    ac = c - a
    ap = p - a

    d1 = dot(ab, ap)
    d2 = dot(ac, ap)
    if d1 <= zero(FT) && d2 <= zero(FT)
        return (a, dot(ap, ap), _FEAT_VERT0)
    end

    bp = p - b
    d3 = dot(ab, bp)
    d4 = dot(ac, bp)
    if d3 >= zero(FT) && d4 <= d3
        return (b, dot(bp, bp), _FEAT_VERT1)
    end

    vc = d1 * d4 - d3 * d2
    if vc <= zero(FT) && d1 >= zero(FT) && d3 <= zero(FT)
        v = d1 / (d1 - d3)
        q = a + v * ab
        pq = p - q
        return (q, dot(pq, pq), _FEAT_EDGE01)
    end

    cp = p - c
    d5 = dot(ab, cp)
    d6 = dot(ac, cp)
    if d6 >= zero(FT) && d5 <= d6
        return (c, dot(cp, cp), _FEAT_VERT2)
    end

    vb = d5 * d2 - d1 * d6
    if vb <= zero(FT) && d2 >= zero(FT) && d6 <= zero(FT)
        w = d2 / (d2 - d6)
        q = a + w * ac
        pq = p - q
        return (q, dot(pq, pq), _FEAT_EDGE20)
    end

    va = d3 * d6 - d5 * d4
    if va <= zero(FT) && (d4 - d3) >= zero(FT) && (d5 - d6) >= zero(FT)
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        q = b + w * (c - b)
        pq = p - q
        return (q, dot(pq, pq), _FEAT_EDGE12)
    end

    denom = inv(va + vb + vc)
    v = vb * denom
    w = vc * denom
    q = a + v * ab + w * ac
    pq = p - q
    return (q, dot(pq, pq), _FEAT_FACE)
end

@inline function _point_aabb_dist2(
        p::SVector{3, FT}, lo::SVector{3, FT}, hi::SVector{3, FT},
    )::FT where {FT <: AbstractFloat}
    dx = p[1] < lo[1] ? (lo[1] - p[1]) : (p[1] > hi[1] ? (p[1] - hi[1]) : zero(FT))
    dy = p[2] < lo[2] ? (lo[2] - p[2]) : (p[2] > hi[2] ? (p[2] - hi[2]) : zero(FT))
    dz = p[3] < lo[3] ? (lo[3] - p[3]) : (p[3] > hi[3] ? (p[3] - hi[3]) : zero(FT))
    return dx * dx + dy * dy + dz * dz
end

function _bvh_search(
        nodes::AbstractVector{BVHNode{FT}},
        tris::AbstractVector{SVector{3, Int32}},
        verts::AbstractVector{SVector{3, FT}},
        tri_idx::AbstractVector{Int32},
        pt::SVector{3, FT},
        n_idx::Int32,
        best_d2::FT,
        best_q::SVector{3, FT},
        best_tri::Int32,
        best_feat::Int32,
    ) where {FT <: AbstractFloat}
    @inbounds begin
        node = nodes[n_idx]
        _point_aabb_dist2(pt, node.lo, node.hi) >= best_d2 &&
            return (best_d2, best_q, best_tri, best_feat)
        if node.count > Int32(0)
            start = Int(node.left)
            stop = start + Int(node.count) - 1
            for k in start:stop
                t = tri_idx[k]
                tri = tris[t]
                q, d2, feat = _closest_point_on_triangle(
                    pt, verts[tri[1]], verts[tri[2]], verts[tri[3]],
                )
                if d2 < best_d2
                    best_d2 = d2
                    best_q = q
                    best_tri = t
                    best_feat = feat
                end
            end
            return (best_d2, best_q, best_tri, best_feat)
        end
        left_idx = node.left
        right_idx = -node.count
        d2_l = _point_aabb_dist2(pt, nodes[left_idx].lo, nodes[left_idx].hi)
        d2_r = _point_aabb_dist2(pt, nodes[right_idx].lo, nodes[right_idx].hi)
        # Visit closer child first so tighter bound prunes farther child.
        if d2_l < d2_r
            if d2_l < best_d2
                best_d2, best_q, best_tri, best_feat = _bvh_search(
                    nodes, tris, verts, tri_idx, pt, left_idx,
                    best_d2, best_q, best_tri, best_feat,
                )
            end
            if d2_r < best_d2
                best_d2, best_q, best_tri, best_feat = _bvh_search(
                    nodes, tris, verts, tri_idx, pt, right_idx,
                    best_d2, best_q, best_tri, best_feat,
                )
            end
        else
            if d2_r < best_d2
                best_d2, best_q, best_tri, best_feat = _bvh_search(
                    nodes, tris, verts, tri_idx, pt, right_idx,
                    best_d2, best_q, best_tri, best_feat,
                )
            end
            if d2_l < best_d2
                best_d2, best_q, best_tri, best_feat = _bvh_search(
                    nodes, tris, verts, tri_idx, pt, left_idx,
                    best_d2, best_q, best_tri, best_feat,
                )
            end
        end
        return (best_d2, best_q, best_tri, best_feat)
    end
end

@inline function _mesh_query_3d(
        m::TriangleMeshShape{FT}, pt::SVector{3, FT},
    )::ShapeQuery{FT} where {FT <: AbstractFloat}
    nodes = m.bvh_nodes
    isempty(nodes) && return ShapeQuery{FT}(
        one(FT), zero(SVector{3, FT}), zero(SVector{3, FT}),
    )

    best_d2, best_q, best_tri, best_feat = _bvh_search(
        nodes,
        m.triangles,
        m.vertices,
        m.bvh_tri_indices,
        pt,
        Int32(1),
        FT(Inf),
        zero(SVector{3, FT}),
        Int32(1),
        _FEAT_FACE,
    )
    tris = m.triangles

    @inbounds begin
        tri = tris[best_tri]
        n_pseudo = if best_feat == _FEAT_VERT0
            m.vertex_normals[tri[1]]
        elseif best_feat == _FEAT_VERT1
            m.vertex_normals[tri[2]]
        elseif best_feat == _FEAT_VERT2
            m.vertex_normals[tri[3]]
        elseif best_feat == _FEAT_EDGE01
            m.edge_normals[best_tri][1]
        elseif best_feat == _FEAT_EDGE12
            m.edge_normals[best_tri][2]
        elseif best_feat == _FEAT_EDGE20
            m.edge_normals[best_tri][3]
        else
            m.face_normals[best_tri]
        end
    end

    diff = pt - best_q
    inside = dot(diff, n_pseudo) < zero(FT)
    dist = sqrt(best_d2)
    sd = inside ? -dist : dist

    tol = (FT === Float32 ? FT(1.0e-5) : FT(1.0e-12)) * m.char_len
    nrm = if dist > tol
        sgn = inside ? -one(FT) : one(FT)
        diff * (sgn / dist)
    else
        n_pseudo
    end
    return ShapeQuery{FT}(sd, nrm, best_q)
end

@inline function _is_inside_2d_slice(
        m::TriangleMeshShape{FT}, x::FT, y::FT,
    )::Bool where {FT <: AbstractFloat}
    segs = m.slice_segs
    isempty(segs) && return false
    (x < m.slice_lo[1] || x > m.slice_hi[1] || y < m.slice_lo[2] || y > m.slice_hi[2]) &&
        return false
    inside = false
    @inbounds for i in eachindex(segs)
        s = segs[i]
        cond = (s.ay > y) != (s.by > y)
        cond || continue
        x_int = (s.bx - s.ax) * (y - s.ay) / (s.by - s.ay) + s.ax
        x < x_int && (inside = !inside)
    end
    return inside
end

@inline function _mesh_query_2d_slice(
        m::TriangleMeshShape{FT}, x::FT, y::FT,
    )::ShapeQuery{FT} where {FT <: AbstractFloat}
    segs = m.slice_segs
    isempty(segs) && return ShapeQuery{FT}(
        one(FT), zero(SVector{3, FT}), zero(SVector{3, FT}),
    )

    best_d2 = FT(Inf)
    best_qx = zero(FT)
    best_qy = zero(FT)
    best_idx = 1

    @inbounds for i in eachindex(segs)
        s = segs[i]
        abx = s.bx - s.ax
        aby = s.by - s.ay
        denom = abx * abx + aby * aby
        t = zero(FT)
        if denom > zero(FT)
            t = clamp(((x - s.ax) * abx + (y - s.ay) * aby) / denom, zero(FT), one(FT))
        end
        qx = s.ax + t * abx
        qy = s.ay + t * aby
        dx = x - qx
        dy = y - qy
        d2 = dx * dx + dy * dy
        if d2 < best_d2
            best_d2 = d2
            best_qx = qx
            best_qy = qy
            best_idx = i
        end
    end

    inside = _is_inside_2d_slice(m, x, y)
    dist = sqrt(best_d2)
    sd = inside ? -dist : dist
    closest = SVector{3, FT}(best_qx, best_qy, m.slice_z)

    scale_tol = (FT === Float32 ? FT(1.0e-5) : FT(1.0e-12)) * max(one(FT), m.char_len)
    if dist > scale_tol
        sgn = inside ? -one(FT) : one(FT)
        inv_d = sgn / dist
        nrm = SVector{3, FT}((x - best_qx) * inv_d, (y - best_qy) * inv_d, zero(FT))
        return ShapeQuery{FT}(sd, nrm, closest)
    end

    # On or within roundoff of the 2D contour: average incident segment normals.
    inc_tol = (FT === Float32 ? FT(1.0e-4) : FT(1.0e-10)) * max(one(FT), m.char_len)
    inc_tol2 = inc_tol * inc_tol
    n_sum_x = zero(FT)
    n_sum_y = zero(FT)
    @inbounds for i in eachindex(segs)
        s = segs[i]
        abx = s.bx - s.ax
        aby = s.by - s.ay
        denom = abx * abx + aby * aby
        t = zero(FT)
        if denom > zero(FT)
            t = clamp(((x - s.ax) * abx + (y - s.ay) * aby) / denom, zero(FT), one(FT))
        end
        dx = x - (s.ax + t * abx)
        dy = y - (s.ay + t * aby)
        if dx * dx + dy * dy <= inc_tol2
            n_sum_x += s.nx
            n_sum_y += s.ny
        end
    end
    n2 = n_sum_x * n_sum_x + n_sum_y * n_sum_y
    if n2 > zero(FT)
        inv_n = inv(sqrt(n2))
        return ShapeQuery{FT}(sd, SVector{3, FT}(n_sum_x * inv_n, n_sum_y * inv_n, zero(FT)), closest)
    end
    @inbounds s_best = segs[best_idx]
    return ShapeQuery{FT}(sd, SVector{3, FT}(s_best.nx, s_best.ny, zero(FT)), closest)
end

@inline function shape_query(
        m::TriangleMeshShape{FT}, x::Real, y::Real, z::Real, ndim::Integer = 3,
    ) where {FT <: AbstractFloat}
    dim = clamp(Int(ndim), 1, 3)
    if dim == 2
        return _mesh_query_2d_slice(m, FT(x), FT(y))
    elseif dim == 1
        q = _mesh_query_3d(m, SVector{3, FT}(FT(x), m.center[2], m.center[3]))
        return ShapeQuery{FT}(
            q.signed_dist,
            _project_active_normal(q.normal, 1),
            SVector{3, FT}(q.closest[1], m.center[2], m.center[3]),
        )
    end
    return _mesh_query_3d(m, SVector{3, FT}(FT(x), FT(y), FT(z)))
end

@inline function signed_distance(
        m::TriangleMeshShape{FT}, x::Real, y::Real, z::Real,
    )::FT where {FT <: AbstractFloat}
    return _mesh_query_3d(m, SVector{3, FT}(FT(x), FT(y), FT(z))).signed_dist
end

@inline function signed_distance(
        m::TriangleMeshShape{FT}, x::Real, y::Real, z::Real, ndim::Integer,
    )::FT where {FT <: AbstractFloat}
    dim = clamp(Int(ndim), 1, 3)
    dim == 2 && return _mesh_query_2d_slice(m, FT(x), FT(y)).signed_dist
    dim == 1 && return _mesh_query_3d(m, SVector{3, FT}(FT(x), m.center[2], m.center[3])).signed_dist
    return _mesh_query_3d(m, SVector{3, FT}(FT(x), FT(y), FT(z))).signed_dist
end

@inline function contains_point(
        m::TriangleMeshShape{FT}, x::Real, y::Real, z::Real, ndim::Integer = 3,
    )::Bool where {FT <: AbstractFloat}
    dim = clamp(Int(ndim), 1, 3)
    if dim == 2
        return _is_inside_2d_slice(m, FT(x), FT(y))
    end
    px = FT(x)
    py = dim >= 2 ? FT(y) : m.center[2]
    pz = dim >= 3 ? FT(z) : m.center[3]
    (
        px < m.bb_lo[1] || px > m.bb_hi[1] || py < m.bb_lo[2] || py > m.bb_hi[2] ||
            pz < m.bb_lo[3] || pz > m.bb_hi[3]
    ) && return false
    return _mesh_query_3d(m, SVector{3, FT}(px, py, pz)).signed_dist <= zero(FT)
end

@inline function surface_normal(
        m::TriangleMeshShape{FT}, x::Real, y::Real, z::Real, ndim::Integer = 3,
    )::SVector{3, FT} where {FT <: AbstractFloat}
    return shape_query(m, x, y, z, ndim).normal
end

@inline function bounding_box(m::TriangleMeshShape{FT}) where {FT <: AbstractFloat}
    return (m.bb_lo, m.bb_hi)
end

@inline function bounding_radius(
        m::TriangleMeshShape{FT}, center = nothing, ndim::Integer = 3,
    )::Float64 where {FT <: AbstractFloat}
    dim = clamp(Int(ndim), 1, 3)
    if center === nothing
        if dim == 3
            return Float64(m.bounding_radius_3d)
        elseif dim == 2 && !isempty(m.slice_segs)
            return Float64(m.slice_bounding_radius)
        end
    end
    if dim == 2 && !isempty(m.slice_segs)
        cx = center === nothing ? Float64(m.slice_center[1]) : Float64(center[1])
        cy = center === nothing ? Float64(m.slice_center[2]) : Float64(center[2])
        dx = max(abs(Float64(m.slice_lo[1]) - cx), abs(Float64(m.slice_hi[1]) - cx))
        dy = max(abs(Float64(m.slice_lo[2]) - cy), abs(Float64(m.slice_hi[2]) - cy))
        return sqrt(dx * dx + dy * dy)
    end
    c = center === nothing ? m.center : SVector{3, FT}(FT(center[1]), FT(center[2]), FT(center[3]))
    r2 = zero(Float64)
    @inbounds for d in 1:dim
        dm = max(abs(Float64(m.bb_lo[d]) - Float64(c[d])), abs(Float64(m.bb_hi[d]) - Float64(c[d])))
        r2 += dm * dm
    end
    return sqrt(r2)
end
