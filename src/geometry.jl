const _Point3 = Union{NTuple{3, Real}, SVector{3, <:Real}}

@inline _elem_promote_type(x::Real) = typeof(x)
@inline _elem_promote_type(t::NTuple{3, Real}) = promote_type(typeof(t[1]), typeof(t[2]), typeof(t[3]))
@inline _elem_promote_type(::SVector{3, T}) where {T <: Real} = T
@inline _coord_float_type(args...) = float(promote_type(map(_elem_promote_type, args)...))

"""
    geo_shape(obs::AbstractObstacle) -> AbstractGeoShape

Return the underlying `AbstractGeoShape` describing the geometry of obstacle `obs`.
"""
function geo_shape end

"""
    signed_distance(shape::AbstractGeoShape, x, y, z) -> Real
    signed_distance(shape::AbstractGeoShape, x, y, z, ndim::Integer) -> Real
    signed_distance(shape::AbstractGeoShape, r::Union{AbstractVector, NTuple{3, Real}}) -> Real

Evaluate the signed distance from point `(x, y, z)` to `shape` (`<= 0` inside or on boundary,
`> 0` outside). When `ndim < 3`, concrete shapes project unused trailing dimensions onto
their center/reference coordinate.
"""
function signed_distance end

@inline signed_distance(shape::AbstractGeoShape, r::Union{AbstractVector, NTuple{3, Real}}) =
    signed_distance(shape, r[1], r[2], r[3])

@inline signed_distance(shape::AbstractGeoShape, x::Real, y::Real, z::Real, ::Integer) =
    signed_distance(shape, x, y, z)

"""
    contains_point(shape::AbstractGeoShape, x, y, z) -> Bool
    contains_point(shape::AbstractGeoShape, r::Union{AbstractVector, NTuple{3, Real}}) -> Bool
    contains_point(shape::AbstractGeoShape, x, y, z, ndim::Integer) -> Bool

Return `true` when `(x, y, z)` lies inside or on the surface of `shape` (`signed_distance <= 0`).
"""
@inline contains_point(shape::AbstractGeoShape, x, y, z)::Bool =
    signed_distance(shape, x, y, z) <= 0

@inline contains_point(shape::AbstractGeoShape, r::Union{AbstractVector, NTuple{3, Real}})::Bool =
    contains_point(shape, r[1], r[2], r[3])

@inline contains_point(shape::AbstractGeoShape, x::Real, y::Real, z::Real, ndim::Integer)::Bool =
    signed_distance(shape, x, y, z, ndim) <= 0

"""
    surface_normal(shape::AbstractGeoShape, x, y, z; h = nothing) -> SVector{3}
    surface_normal(shape::AbstractGeoShape, x, y, z, ndim::Integer; h = nothing) -> SVector{3}
    surface_normal(shape::AbstractGeoShape, r::Union{AbstractVector, NTuple{3, Real}}; h = nothing) -> SVector{3}

Return the unit outward surface normal of `shape` at `(x, y, z)`. Defaults to central
finite differences over `signed_distance` with precision-aware step `cbrt(eps(FT))`;
concrete shapes override with exact analytical formulas.
"""
@inline function surface_normal(shape::AbstractGeoShape, x, y, z; h = nothing)
    FT = float(promote_type(typeof(x), typeof(y), typeof(z)))
    hh = h === nothing ? cbrt(eps(FT)) : FT(h)
    inv2h = inv(2 * hh)
    gx = (signed_distance(shape, x + hh, y, z) - signed_distance(shape, x - hh, y, z)) * inv2h
    gy = (signed_distance(shape, x, y + hh, z) - signed_distance(shape, x, y - hh, z)) * inv2h
    gz = (signed_distance(shape, x, y, z + hh) - signed_distance(shape, x, y, z - hh)) * inv2h
    nrm = hypot(gx, gy, gz)
    return nrm > 0 ? SVector(gx / nrm, gy / nrm, gz / nrm) : SVector(one(gx), zero(gx), zero(gx))
end

@inline surface_normal(shape::AbstractGeoShape, r::Union{AbstractVector, NTuple{3, Real}}; kwargs...) =
    surface_normal(shape, r[1], r[2], r[3]; kwargs...)

@inline surface_normal(shape::AbstractGeoShape, x::Real, y::Real, z::Real, ::Integer; kwargs...) =
    surface_normal(shape, x, y, z; kwargs...)

"""
    bounding_box(shape::AbstractGeoShape) -> Union{Nothing, Tuple{SVector{3}, SVector{3}}}

Return `(lo, hi)` axis-aligned bounding box coordinates enclosing `shape`, or `nothing` if
`shape` is unbounded or opaque (e.g. infinite cylinder, unbounded paraboloid, `CustomSDFShape`).
"""
@inline bounding_box(::AbstractGeoShape) = nothing

"""
    in_expanded_buffer(shape::AbstractGeoShape, x, y, z, buf, ndim = 3) -> Bool

Return `true` when `(x, y, z)` lies within distance `buf` of `shape` (including its interior).
Uses exact L∞ box expansion for `BoxShape`, squared-radius expansion for `SphereShape`, and
`signed_distance(shape, x, y, z, ndim) <= buf` for general shapes.
"""
@inline in_expanded_buffer(shape::AbstractGeoShape, x::Real, y::Real, z::Real, buf::Real, ndim::Integer = 3)::Bool =
    signed_distance(shape, x, y, z, ndim) <= buf

"""
    BoxShape{FT<:AbstractFloat} <: AbstractGeoShape

Axis-aligned box centered at `center` with half-extents `half_extents`.
"""
struct BoxShape{FT <: AbstractFloat} <: AbstractGeoShape
    center::SVector{3, FT}
    half_extents::SVector{3, FT}
end

function BoxShape(
        cx::Real, cy::Real, cz::Real,
        hx::Real, hy::Real, hz::Real,
    )
    FT = _coord_float_type(cx, cy, cz, hx, hy, hz)
    return BoxShape{FT}(SVector{3, FT}(cx, cy, cz), SVector{3, FT}(hx, hy, hz))
end

function BoxShape(lo::NTuple{3, Real}, hi::NTuple{3, Real})
    FT = _coord_float_type(lo, hi)
    l = SVector{3, FT}(lo[1], lo[2], lo[3])
    h = SVector{3, FT}(hi[1], hi[2], hi[3])
    return BoxShape{FT}(FT(0.5) * (l + h), FT(0.5) * (h - l))
end

Base.@constprop :aggressive @inline function Base.getproperty(s::BoxShape, sym::Symbol)
    if sym === :lo
        return Tuple(getfield(s, :center) - getfield(s, :half_extents))
    elseif sym === :hi
        return Tuple(getfield(s, :center) + getfield(s, :half_extents))
    end
    return getfield(s, sym)
end

Base.propertynames(::BoxShape) = (:center, :half_extents, :lo, :hi)

@inline function signed_distance(s::BoxShape{FT}, x::Real, y::Real, z::Real) where {FT}
    c = getfield(s, :center)
    h = getfield(s, :half_extents)
    qx = abs(FT(x) - c[1]) - h[1]
    qy = abs(FT(y) - c[2]) - h[2]
    qz = abs(FT(z) - c[3]) - h[3]
    outside = sqrt(max(qx, zero(FT))^2 + max(qy, zero(FT))^2 + max(qz, zero(FT))^2)
    inside = min(max(qx, max(qy, qz)), zero(FT))
    return outside + inside
end

@inline function signed_distance(s::BoxShape{FT}, x::Real, y::Real, z::Real, ndim::Integer) where {FT}
    ndim >= 3 && return signed_distance(s, x, y, z)
    c = getfield(s, :center)
    h = getfield(s, :half_extents)
    qx = abs(FT(x) - c[1]) - h[1]
    ndim == 1 && return qx
    qy = abs(FT(y) - c[2]) - h[2]
    return sqrt(max(qx, zero(FT))^2 + max(qy, zero(FT))^2) + min(max(qx, qy), zero(FT))
end

@inline function contains_point(s::BoxShape{FT}, x::Real, y::Real, z::Real, ndim::Integer = 3)::Bool where {FT}
    c = getfield(s, :center)
    h = getfield(s, :half_extents)
    in_x = abs(FT(x) - c[1]) <= h[1]
    in_y = ndim < 2 || (abs(FT(y) - c[2]) <= h[2])
    in_z = ndim < 3 || (abs(FT(z) - c[3]) <= h[3])
    return in_x && in_y && in_z
end

@inline function surface_normal(s::BoxShape{FT}, x::Real, y::Real, z::Real, ndim::Integer = 3) where {FT}
    c = getfield(s, :center)
    h = getfield(s, :half_extents)
    px = FT(x) - c[1]
    py = ndim >= 2 ? (FT(y) - c[2]) : zero(FT)
    pz = ndim >= 3 ? (FT(z) - c[3]) : zero(FT)
    qx = abs(px) - h[1]
    qy = ndim >= 2 ? (abs(py) - h[2]) : -FT(Inf)
    qz = ndim >= 3 ? (abs(pz) - h[3]) : -FT(Inf)
    ox = max(qx, zero(FT))
    oy = max(qy, zero(FT))
    oz = max(qz, zero(FT))
    out_sq = ox * ox + oy * oy + oz * oz
    if out_sq > zero(FT)
        inv_l = inv(sqrt(out_sq))
        return SVector{3, FT}(
            qx > zero(FT) ? copysign(ox * inv_l, px) : zero(FT),
            qy > zero(FT) ? copysign(oy * inv_l, py) : zero(FT),
            qz > zero(FT) ? copysign(oz * inv_l, pz) : zero(FT),
        )
    elseif qx >= qy && qx >= qz
        return SVector{3, FT}(px >= zero(FT) ? one(FT) : -one(FT), zero(FT), zero(FT))
    elseif qy >= qz
        return SVector{3, FT}(zero(FT), py >= zero(FT) ? one(FT) : -one(FT), zero(FT))
    else
        return SVector{3, FT}(zero(FT), zero(FT), pz >= zero(FT) ? one(FT) : -one(FT))
    end
end

@inline bounding_box(s::BoxShape) =
    (getfield(s, :center) - getfield(s, :half_extents), getfield(s, :center) + getfield(s, :half_extents))

@inline function in_expanded_buffer(s::BoxShape{FT}, x::Real, y::Real, z::Real, buf::Real, ndim::Integer = 3)::Bool where {FT}
    c = getfield(s, :center)
    h = getfield(s, :half_extents)
    b = FT(buf)
    in_x = abs(FT(x) - c[1]) <= h[1] + b
    in_y = ndim < 2 || (abs(FT(y) - c[2]) <= h[2] + b)
    in_z = ndim < 3 || (abs(FT(z) - c[3]) <= h[3] + b)
    return in_x && in_y && in_z
end

"""
    SphereShape{FT<:AbstractFloat} <: AbstractGeoShape

Sphere centered at `center` with radius `radius`.
"""
struct SphereShape{FT <: AbstractFloat} <: AbstractGeoShape
    center::SVector{3, FT}
    radius::FT
end

function SphereShape(r::Real)
    FT = float(typeof(r))
    return SphereShape{FT}(zero(SVector{3, FT}), FT(r))
end
SphereShape(center::NTuple{3, Real}, radius::Real) =
    SphereShape(center[1], center[2], center[3], radius)
function SphereShape(center::SVector{3, T}, radius::R) where {T <: Real, R <: Real}
    FT = _coord_float_type(center, radius)
    return SphereShape{FT}(SVector{3, FT}(center), FT(radius))
end
function SphereShape(cx::Real, cy::Real, cz::Real, r::Real)
    FT = _coord_float_type(cx, cy, cz, r)
    return SphereShape{FT}(SVector{3, FT}(cx, cy, cz), FT(r))
end

@inline function signed_distance(s::SphereShape{FT}, x::Real, y::Real, z::Real) where {FT}
    return sqrt((FT(x) - s.center[1])^2 + (FT(y) - s.center[2])^2 + (FT(z) - s.center[3])^2) - s.radius
end

@inline function signed_distance(s::SphereShape{FT}, x::Real, y::Real, z::Real, ndim::Integer) where {FT}
    ndim >= 3 && return signed_distance(s, x, y, z)
    dx = FT(x) - s.center[1]
    dy = ndim >= 2 ? (FT(y) - s.center[2]) : zero(FT)
    return sqrt(dx * dx + dy * dy) - s.radius
end

@inline function contains_point(s::SphereShape{FT}, x::Real, y::Real, z::Real, ndim::Integer = 3)::Bool where {FT}
    c = s.center
    dx = FT(x) - c[1]
    dy = ndim >= 2 ? (FT(y) - c[2]) : zero(FT)
    dz = ndim >= 3 ? (FT(z) - c[3]) : zero(FT)
    return (dx * dx + dy * dy + dz * dz) <= s.radius * s.radius
end

@inline function surface_normal(s::SphereShape{FT}, x::Real, y::Real, z::Real, ndim::Integer = 3) where {FT}
    dx = FT(x) - s.center[1]
    dy = ndim >= 2 ? (FT(y) - s.center[2]) : zero(FT)
    dz = ndim >= 3 ? (FT(z) - s.center[3]) : zero(FT)
    r = sqrt(dx * dx + dy * dy + dz * dz)
    return r > zero(FT) ? SVector{3, FT}(dx / r, dy / r, dz / r) : SVector{3, FT}(one(FT), zero(FT), zero(FT))
end

@inline function bounding_box(s::SphereShape{FT}) where {FT}
    rv = SVector{3, FT}(s.radius, s.radius, s.radius)
    return (s.center - rv, s.center + rv)
end

@inline function in_expanded_buffer(s::SphereShape{FT}, x::Real, y::Real, z::Real, buf::Real, ndim::Integer = 3)::Bool where {FT}
    c = s.center
    dx = FT(x) - c[1]
    dy = ndim >= 2 ? (FT(y) - c[2]) : zero(FT)
    dz = ndim >= 3 ? (FT(z) - c[3]) : zero(FT)
    r_exp = s.radius + FT(buf)
    return (dx * dx + dy * dy + dz * dz) <= r_exp * r_exp
end

"""
    CylinderShape{FT<:AbstractFloat} <: AbstractGeoShape

Circular cylinder centered at `center`, oriented along unit vector `axis` (defaults to `+z`),
with `radius` and `half_height` (`half_height = Inf` models an infinite cylinder).
"""
struct CylinderShape{FT <: AbstractFloat} <: AbstractGeoShape
    center::SVector{3, FT}
    axis::SVector{3, FT}
    radius::FT
    half_height::FT
end

@inline function _axis_svec(::Type{FT}, axis::Symbol) where {FT <: AbstractFloat}
    axis === :x && return SVector{3, FT}(one(FT), zero(FT), zero(FT))
    axis === :y && return SVector{3, FT}(zero(FT), one(FT), zero(FT))
    axis === :z && return SVector{3, FT}(zero(FT), zero(FT), one(FT))
    throw(ArgumentError("axis must be :x, :y, or :z, got $(repr(axis))"))
end

@inline function _axis_svec(::Type{FT}, axis::Union{NTuple{3, Real}, SVector{3, <:Real}}) where {FT <: AbstractFloat}
    v = SVector{3, FT}(FT(axis[1]), FT(axis[2]), FT(axis[3]))
    n = norm(v)
    n > zero(FT) || throw(ArgumentError("cylinder axis must be non-zero"))
    return v / n
end

function CylinderShape(
        center::SVector{3, FT},
        radius::Real,
        half_height::Real = FT(Inf);
        axis = SVector{3, FT}(0, 0, 1),
    ) where {FT <: AbstractFloat}
    a = _axis_svec(FT, axis)
    return CylinderShape{FT}(center, a, FT(radius), FT(half_height))
end

function CylinderShape(
        center::NTuple{3, Real},
        radius::Real,
        half_height::Union{Nothing, Real} = nothing;
        axis = :z,
        FT::Type{<:AbstractFloat} = half_height === nothing ? _coord_float_type(center, radius) : _coord_float_type(center, radius, half_height),
    )
    a = _axis_svec(FT, axis)
    c = SVector{3, FT}(FT(center[1]), FT(center[2]), FT(center[3]))
    hh = half_height === nothing ? FT(Inf) : FT(half_height)
    return CylinderShape{FT}(c, a, FT(radius), hh)
end

function CylinderShape(r::Real, half_height::Real = oftype(float(r), Inf); axis = :z)
    FT = _coord_float_type(r, half_height)
    return CylinderShape(zero(SVector{3, FT}), r, half_height; axis = axis)
end

@inline function signed_distance(s::CylinderShape{FT}, x::Real, y::Real, z::Real) where {FT}
    p = SVector{3, FT}(FT(x), FT(y), FT(z)) - s.center
    zproj = dot(p, s.axis)
    pr = p - zproj * s.axis
    # Match SphereShape's `^2` summation order (avoiding `dot`'s FMA) for bitwise equatorial parity
    dr = sqrt(pr[1]^2 + pr[2]^2 + pr[3]^2) - s.radius
    isinf(s.half_height) && return dr
    dz = abs(zproj) - s.half_height
    return min(max(dr, dz), zero(FT)) + sqrt(max(dr, zero(FT))^2 + max(dz, zero(FT))^2)
end

@inline function signed_distance(s::CylinderShape{FT}, x::Real, y::Real, z::Real, ndim::Integer) where {FT}
    ndim >= 3 && return signed_distance(s, x, y, z)
    if abs(s.axis[3]) >= FT(1.0 - 1.0e-12)
        dx = FT(x) - s.center[1]
        dy = ndim >= 2 ? (FT(y) - s.center[2]) : zero(FT)
        return sqrt(dx * dx + dy * dy) - s.radius
    end
    return signed_distance(s, x, ndim >= 2 ? y : s.center[2], s.center[3])
end

@inline function surface_normal(s::CylinderShape{FT}, x::Real, y::Real, z::Real, ndim::Integer = 3) where {FT}
    yc = ndim >= 2 ? y : s.center[2]
    zc = ndim >= 3 ? z : s.center[3]
    p = SVector{3, FT}(FT(x), FT(yc), FT(zc)) - s.center
    zproj = dot(p, s.axis)
    pr = p - zproj * s.axis
    rperp = sqrt(dot(pr, pr))
    a = s.axis
    er = if rperp > zero(FT)
        pr / rperp
    elseif abs(a[1]) < FT(0.9)
        t = SVector{3, FT}(one(FT) - a[1] * a[1], -a[1] * a[2], -a[1] * a[3])
        t / sqrt(dot(t, t))
    else
        t = SVector{3, FT}(-a[2] * a[1], one(FT) - a[2] * a[2], -a[2] * a[3])
        t / sqrt(dot(t, t))
    end
    isinf(s.half_height) && return er
    dr = rperp - s.radius
    dz = abs(zproj) - s.half_height
    sa = zproj >= zero(FT) ? one(FT) : -one(FT)
    if dr > zero(FT) && dz > zero(FT)
        len = hypot(dr, dz)
        return (dr / len) * er + ((dz / len) * sa) * a
    elseif dz > dr
        return sa * a
    else
        return er
    end
end

@inline function bounding_box(s::CylinderShape{FT}) where {FT}
    isinf(s.half_height) && return nothing
    a = s.axis
    hx = s.half_height * abs(a[1]) + s.radius * sqrt(max(zero(FT), one(FT) - a[1] * a[1]))
    hy = s.half_height * abs(a[2]) + s.radius * sqrt(max(zero(FT), one(FT) - a[2] * a[2]))
    hz = s.half_height * abs(a[3]) + s.radius * sqrt(max(zero(FT), one(FT) - a[3] * a[3]))
    hv = SVector{3, FT}(hx, hy, hz)
    return (s.center - hv, s.center + hv)
end

"""
    EllipsoidShape{FT<:AbstractFloat} <: AbstractGeoShape

Tri-axial ellipsoid centered at `center` with semi-axes `radii`.
"""
struct EllipsoidShape{FT <: AbstractFloat} <: AbstractGeoShape
    center::SVector{3, FT}
    radii::SVector{3, FT}
end

function EllipsoidShape(rx::Real, ry::Real, rz::Real; center::Union{Nothing, _Point3} = nothing)
    if center === nothing
        FT = _coord_float_type(rx, ry, rz)
        c = zero(SVector{3, FT})
    else
        FT = _coord_float_type(rx, ry, rz, center)
        c = SVector{3, FT}(FT(center[1]), FT(center[2]), FT(center[3]))
    end
    return EllipsoidShape{FT}(c, SVector{3, FT}(FT(rx), FT(ry), FT(rz)))
end

function EllipsoidShape(
        center::NTuple{3, Real},
        radii::NTuple{3, Real};
        FT::Type{<:AbstractFloat} = _coord_float_type(center, radii),
    )
    return EllipsoidShape{FT}(
        SVector{3, FT}(FT(center[1]), FT(center[2]), FT(center[3])),
        SVector{3, FT}(FT(radii[1]), FT(radii[2]), FT(radii[3])),
    )
end

@inline function signed_distance(s::EllipsoidShape{FT}, x::Real, y::Real, z::Real) where {FT}
    p = SVector{3, FT}(FT(x), FT(y), FT(z)) - s.center
    inv_r = inv.(s.radii)
    s0 = p .* inv_r
    k0_sq = dot(s0, s0)
    k0_sq == zero(FT) && return -minimum(s.radii)
    k0 = sqrt(k0_sq)
    s1 = s0 .* inv_r
    k1 = sqrt(dot(s1, s1))
    return k0 * (k0 - one(FT)) / k1
end

@inline function signed_distance(s::EllipsoidShape{FT}, x::Real, y::Real, z::Real, ndim::Integer) where {FT}
    ndim >= 3 && return signed_distance(s, x, y, z)
    if ndim == 1
        return abs(FT(x) - s.center[1]) - s.radii[1]
    end
    inv_rx = inv(s.radii[1])
    inv_ry = inv(s.radii[2])
    dx = (FT(x) - s.center[1]) * inv_rx
    dy = (FT(y) - s.center[2]) * inv_ry
    k0_sq = dx * dx + dy * dy
    k0_sq == zero(FT) && return -min(s.radii[1], s.radii[2])
    k0 = sqrt(k0_sq)
    sx = dx * inv_rx
    sy = dy * inv_ry
    k1 = sqrt(sx * sx + sy * sy)
    return k0 * (k0 - one(FT)) / k1
end

@inline function surface_normal(s::EllipsoidShape{FT}, x::Real, y::Real, z::Real, ndim::Integer = 3) where {FT}
    inv_rx = inv(s.radii[1])
    inv_ry = inv(s.radii[2])
    inv_rz = inv(s.radii[3])
    gx = (FT(x) - s.center[1]) * (inv_rx * inv_rx)
    gy = ndim >= 2 ? ((FT(y) - s.center[2]) * (inv_ry * inv_ry)) : zero(FT)
    gz = ndim >= 3 ? ((FT(z) - s.center[3]) * (inv_rz * inv_rz)) : zero(FT)
    nrm = sqrt(gx * gx + gy * gy + gz * gz)
    return nrm > zero(FT) ? SVector{3, FT}(gx / nrm, gy / nrm, gz / nrm) : SVector{3, FT}(one(FT), zero(FT), zero(FT))
end

@inline bounding_box(s::EllipsoidShape) = (s.center - s.radii, s.center + s.radii)

"""
    ShellShape{FT<:AbstractFloat} <: AbstractGeoShape

Spherical shell centered at `center` with inner radius `r_inner` and outer radius `r_outer`.
"""
struct ShellShape{FT <: AbstractFloat} <: AbstractGeoShape
    center::SVector{3, FT}
    r_inner::FT
    r_outer::FT
end

function ShellShape(r_inner::Real, r_outer::Real; center::Union{Nothing, _Point3} = nothing)
    if center === nothing
        FT = _coord_float_type(r_inner, r_outer)
        c = zero(SVector{3, FT})
    else
        FT = _coord_float_type(r_inner, r_outer, center)
        c = SVector{3, FT}(FT(center[1]), FT(center[2]), FT(center[3]))
    end
    return ShellShape{FT}(c, FT(r_inner), FT(r_outer))
end

function ShellShape(center::NTuple{3, Real}, r_inner::Real, r_outer::Real)
    FT = _coord_float_type(center, r_inner, r_outer)
    return ShellShape{FT}(SVector{3, FT}(FT(center[1]), FT(center[2]), FT(center[3])), FT(r_inner), FT(r_outer))
end

function ShellShape(center::SVector{3, T}, r_inner::R1, r_outer::R2) where {T <: Real, R1 <: Real, R2 <: Real}
    FT = _coord_float_type(center, r_inner, r_outer)
    return ShellShape{FT}(SVector{3, FT}(center), FT(r_inner), FT(r_outer))
end

@inline function signed_distance(s::ShellShape{FT}, x::Real, y::Real, z::Real) where {FT}
    r = sqrt((FT(x) - s.center[1])^2 + (FT(y) - s.center[2])^2 + (FT(z) - s.center[3])^2)
    return max(r - s.r_outer, s.r_inner - r)
end

@inline function signed_distance(s::ShellShape{FT}, x::Real, y::Real, z::Real, ndim::Integer) where {FT}
    ndim >= 3 && return signed_distance(s, x, y, z)
    dx = FT(x) - s.center[1]
    dy = ndim >= 2 ? (FT(y) - s.center[2]) : zero(FT)
    r = sqrt(dx * dx + dy * dy)
    return max(r - s.r_outer, s.r_inner - r)
end

@inline function contains_point(s::ShellShape{FT}, x::Real, y::Real, z::Real, ndim::Integer = 3)::Bool where {FT}
    c = s.center
    dx = FT(x) - c[1]
    dy = ndim >= 2 ? (FT(y) - c[2]) : zero(FT)
    dz = ndim >= 3 ? (FT(z) - c[3]) : zero(FT)
    r2 = dx * dx + dy * dy + dz * dz
    return (s.r_inner * s.r_inner <= r2) && (r2 <= s.r_outer * s.r_outer)
end

@inline function surface_normal(s::ShellShape{FT}, x::Real, y::Real, z::Real, ndim::Integer = 3) where {FT}
    dx = FT(x) - s.center[1]
    dy = ndim >= 2 ? (FT(y) - s.center[2]) : zero(FT)
    dz = ndim >= 3 ? (FT(z) - s.center[3]) : zero(FT)
    r = sqrt(dx * dx + dy * dy + dz * dz)
    u = r > zero(FT) ? SVector{3, FT}(dx / r, dy / r, dz / r) : SVector{3, FT}(one(FT), zero(FT), zero(FT))
    return (s.r_inner - r > r - s.r_outer) ? -u : u
end

@inline function bounding_box(s::ShellShape{FT}) where {FT}
    rv = SVector{3, FT}(s.r_outer, s.r_outer, s.r_outer)
    return (s.center - rv, s.center + rv)
end

"""
    ParaboloidShape{FT<:AbstractFloat} <: AbstractGeoShape

Bow-shock-like paraboloid `dot(p, axis) + curvature * r_perp^2 <= 0` with outward nose
direction `axis` and optional tail cutoff `height` (`height = Inf` for an unbounded
paraboloid). Negative inside (downstream of `nose`), positive outside (upstream).
"""
struct ParaboloidShape{FT <: AbstractFloat} <: AbstractGeoShape
    nose::SVector{3, FT}
    axis::SVector{3, FT}
    curvature::FT
    height::FT
end

ParaboloidShape{FT}(nose::SVector{3, FT}, axis::SVector{3, FT}, curvature::FT) where {FT <: AbstractFloat} =
    ParaboloidShape{FT}(nose, axis, curvature, FT(Inf))

function ParaboloidShape(
        nose::SVector{3, FT},
        curvature::Real;
        axis = SVector{3, FT}(1, 0, 0),
        height::Real = FT(Inf),
    ) where {FT <: AbstractFloat}
    a = _axis_svec(FT, axis)
    return ParaboloidShape{FT}(nose, a, FT(curvature), FT(height))
end

function ParaboloidShape(
        nose::NTuple{3, Real},
        axis_to_tail::NTuple{3, Real},
        flare_y::Real,
        flare_z::Real,
        height::Real,
    )
    FT = _coord_float_type(nose, axis_to_tail, flare_y, flare_z, height)
    flare_y > 0 || throw(ArgumentError("flare_y must be positive, got $flare_y"))
    flare_z > 0 || throw(ArgumentError("flare_z must be positive, got $flare_z"))
    flare_y == flare_z || throw(ArgumentError("ParaboloidShape is axisymmetric; flare_y and flare_z must match (got $flare_y vs $flare_z)"))
    a_tail = SVector{3, FT}(FT(axis_to_tail[1]), FT(axis_to_tail[2]), FT(axis_to_tail[3]))
    n = norm(a_tail)
    n > zero(FT) || throw(ArgumentError("axis_to_tail must be non-zero"))
    a_out = -(a_tail / n)
    return ParaboloidShape{FT}(SVector{3, FT}(FT(nose[1]), FT(nose[2]), FT(nose[3])), a_out, inv(FT(flare_y)^2), FT(height))
end

@inline function signed_distance(s::ParaboloidShape{FT}, x::Real, y::Real, z::Real) where {FT}
    p = SVector{3, FT}(FT(x), FT(y), FT(z)) - s.nose
    axial = dot(p, s.axis)
    rperp2 = max(dot(p, p) - axial * axial, zero(FT))
    d_parab = axial + s.curvature * rperp2
    isinf(s.height) && return d_parab
    return max(d_parab, -s.height - axial)
end

@inline function signed_distance(s::ParaboloidShape{FT}, x::Real, y::Real, z::Real, ndim::Integer) where {FT}
    ndim >= 3 && return signed_distance(s, x, y, z)
    return signed_distance(s, x, ndim >= 2 ? y : s.nose[2], s.nose[3])
end

@inline function surface_normal(s::ParaboloidShape{FT}, x::Real, y::Real, z::Real, ndim::Integer = 3) where {FT}
    yc = ndim >= 2 ? y : s.nose[2]
    zc = ndim >= 3 ? z : s.nose[3]
    p = SVector{3, FT}(FT(x), FT(yc), FT(zc)) - s.nose
    axial = dot(p, s.axis)
    pr = p - axial * s.axis
    d_parab = axial + s.curvature * dot(pr, pr)
    if !isinf(s.height) && (-s.height - axial) > d_parab
        return -s.axis
    end
    g = s.axis + (FT(2) * s.curvature) * pr
    nrm = sqrt(dot(g, g))
    return nrm > zero(FT) ? (g / nrm) : s.axis
end

@inline function bounding_box(s::ParaboloidShape{FT}) where {FT}
    (isinf(s.height) || s.curvature <= zero(FT)) && return nothing
    a = s.axis
    p0 = s.nose
    p1 = s.nose - s.height * a
    r_max = sqrt(s.height / s.curvature)
    dx = r_max * sqrt(max(zero(FT), one(FT) - a[1] * a[1]))
    dy = r_max * sqrt(max(zero(FT), one(FT) - a[2] * a[2]))
    dz = r_max * sqrt(max(zero(FT), one(FT) - a[3] * a[3]))
    lo = SVector{3, FT}(min(p0[1], p1[1] - dx), min(p0[2], p1[2] - dy), min(p0[3], p1[3] - dz))
    hi = SVector{3, FT}(max(p0[1], p1[1] + dx), max(p0[2], p1[2] + dy), max(p0[3], p1[3] + dz))
    return (lo, hi)
end

"""
    CustomSDFShape{F} <: AbstractGeoShape

Wrapper around a user-supplied callable `f(x, y, z) -> Real` returning a signed distance.
"""
struct CustomSDFShape{F} <: AbstractGeoShape
    f::F
end

@inline signed_distance(s::CustomSDFShape, x::Real, y::Real, z::Real) = s.f(x, y, z)

"""
    UnionShape{A<:AbstractGeoShape, B<:AbstractGeoShape} <: AbstractGeoShape

Boolean union (`min` signed distance) of two `AbstractGeoShape` objects.
"""
struct UnionShape{A <: AbstractGeoShape, B <: AbstractGeoShape} <: AbstractGeoShape
    a::A
    b::B
end

@inline signed_distance(s::UnionShape, x::Real, y::Real, z::Real) =
    min(signed_distance(s.a, x, y, z), signed_distance(s.b, x, y, z))

@inline signed_distance(s::UnionShape, x::Real, y::Real, z::Real, ndim::Integer) =
    min(signed_distance(s.a, x, y, z, ndim), signed_distance(s.b, x, y, z, ndim))

@inline contains_point(s::UnionShape, x::Real, y::Real, z::Real, ndim::Integer = 3)::Bool =
    contains_point(s.a, x, y, z, ndim) || contains_point(s.b, x, y, z, ndim)

@inline in_expanded_buffer(s::UnionShape, x::Real, y::Real, z::Real, buf::Real, ndim::Integer = 3)::Bool =
    in_expanded_buffer(s.a, x, y, z, buf, ndim) || in_expanded_buffer(s.b, x, y, z, buf, ndim)

@inline function surface_normal(s::UnionShape, x::Real, y::Real, z::Real, ndim::Integer = 3)
    da = signed_distance(s.a, x, y, z, ndim)
    db = signed_distance(s.b, x, y, z, ndim)
    return da <= db ? surface_normal(s.a, x, y, z, ndim) : surface_normal(s.b, x, y, z, ndim)
end

@inline function bounding_box(s::UnionShape)
    ba = bounding_box(s.a)
    bb = bounding_box(s.b)
    (ba === nothing || bb === nothing) && return nothing
    return (min.(ba[1], bb[1]), max.(ba[2], bb[2]))
end

"""
    IntersectionShape{A<:AbstractGeoShape, B<:AbstractGeoShape} <: AbstractGeoShape

Boolean intersection (`max` signed distance) of two `AbstractGeoShape` objects.
"""
struct IntersectionShape{A <: AbstractGeoShape, B <: AbstractGeoShape} <: AbstractGeoShape
    a::A
    b::B
end

@inline signed_distance(s::IntersectionShape, x::Real, y::Real, z::Real) =
    max(signed_distance(s.a, x, y, z), signed_distance(s.b, x, y, z))

@inline signed_distance(s::IntersectionShape, x::Real, y::Real, z::Real, ndim::Integer) =
    max(signed_distance(s.a, x, y, z, ndim), signed_distance(s.b, x, y, z, ndim))

@inline contains_point(s::IntersectionShape, x::Real, y::Real, z::Real, ndim::Integer = 3)::Bool =
    contains_point(s.a, x, y, z, ndim) && contains_point(s.b, x, y, z, ndim)

@inline function surface_normal(s::IntersectionShape, x::Real, y::Real, z::Real, ndim::Integer = 3)
    da = signed_distance(s.a, x, y, z, ndim)
    db = signed_distance(s.b, x, y, z, ndim)
    return da >= db ? surface_normal(s.a, x, y, z, ndim) : surface_normal(s.b, x, y, z, ndim)
end

@inline function bounding_box(s::IntersectionShape)
    ba = bounding_box(s.a)
    bb = bounding_box(s.b)
    ba === nothing && return bb
    bb === nothing && return ba
    return (max.(ba[1], bb[1]), min.(ba[2], bb[2]))
end

"""
    DifferenceShape{A<:AbstractGeoShape, B<:AbstractGeoShape} <: AbstractGeoShape

Boolean difference `a \\ b` (`max(d_a, -d_b)` signed distance) of two `AbstractGeoShape` objects.
"""
struct DifferenceShape{A <: AbstractGeoShape, B <: AbstractGeoShape} <: AbstractGeoShape
    a::A
    b::B
end

@inline signed_distance(s::DifferenceShape, x::Real, y::Real, z::Real) =
    max(signed_distance(s.a, x, y, z), -signed_distance(s.b, x, y, z))

@inline signed_distance(s::DifferenceShape, x::Real, y::Real, z::Real, ndim::Integer) =
    max(signed_distance(s.a, x, y, z, ndim), -signed_distance(s.b, x, y, z, ndim))

@inline function surface_normal(s::DifferenceShape, x::Real, y::Real, z::Real, ndim::Integer = 3)
    da = signed_distance(s.a, x, y, z, ndim)
    ndb = -signed_distance(s.b, x, y, z, ndim)
    return da >= ndb ? surface_normal(s.a, x, y, z, ndim) : -surface_normal(s.b, x, y, z, ndim)
end

@inline bounding_box(s::DifferenceShape) = bounding_box(s.a)

"""
    ComplementShape{A<:AbstractGeoShape} <: AbstractGeoShape

Boolean complement (`-signed_distance`) inverting interior and exterior of `a`.
"""
struct ComplementShape{A <: AbstractGeoShape} <: AbstractGeoShape
    a::A
end

@inline signed_distance(s::ComplementShape, x::Real, y::Real, z::Real) =
    -signed_distance(s.a, x, y, z)

@inline signed_distance(s::ComplementShape, x::Real, y::Real, z::Real, ndim::Integer) =
    -signed_distance(s.a, x, y, z, ndim)

@inline surface_normal(s::ComplementShape, x::Real, y::Real, z::Real, ndim::Integer = 3) =
    -surface_normal(s.a, x, y, z, ndim)

"""
    AbstractRegionDetector

Abstract supertype for region detectors that identify spatial subdomains (such as
active kinetic patches inside a fluid domain) and produce geometric region
representations.
"""
abstract type AbstractRegionDetector end

"""
    DynamicRegionShape{FT<:AbstractFloat} <: AbstractGeoShape

Mutable union of axis-aligned [`BoxShape{FT}`](@ref) patches representing a time-varying
spatial region. Its box list can be updated in place with [`set_boxes!`](@ref).
When empty, `signed_distance` returns `FT(Inf)` everywhere.
"""
mutable struct DynamicRegionShape{FT <: AbstractFloat} <: AbstractGeoShape
    boxes::Vector{BoxShape{FT}}
end

DynamicRegionShape(boxes::AbstractVector{BoxShape{FT}}) where {FT <: AbstractFloat} =
    DynamicRegionShape{FT}(collect(boxes))

DynamicRegionShape(; FT::Type{<:AbstractFloat} = Float64) =
    DynamicRegionShape{FT}(BoxShape{FT}[])

"""
    set_boxes!(d::DynamicRegionShape{FT}, boxes) -> DynamicRegionShape{FT}

Replace the active box list in `d` in place with `boxes`.
"""
function set_boxes!(d::DynamicRegionShape{FT}, boxes::AbstractVector{BoxShape{FT}}) where {FT}
    copy!(d.boxes, boxes)
    return d
end

function set_boxes!(d::DynamicRegionShape{FT}, boxes::AbstractVector) where {FT}
    empty!(d.boxes)
    for b in boxes
        lo, hi = bounding_box(b)
        push!(d.boxes, BoxShape(SVector{3, FT}(lo), SVector{3, FT}(hi)))
    end
    return d
end

@inline function signed_distance(d::DynamicRegionShape{FT}, x::Real, y::Real, z::Real) where {FT}
    dmin = FT(Inf)
    @inbounds for b in d.boxes
        dmin = min(dmin, signed_distance(b, x, y, z))
    end
    return dmin
end

@inline function signed_distance(d::DynamicRegionShape{FT}, x::Real, y::Real, z::Real, ndim::Integer) where {FT}
    dmin = FT(Inf)
    @inbounds for b in d.boxes
        dmin = min(dmin, signed_distance(b, x, y, z, ndim))
    end
    return dmin
end

@inline function contains_point(d::DynamicRegionShape{FT}, x::Real, y::Real, z::Real, ndim::Integer = 3)::Bool where {FT}
    @inbounds for b in d.boxes
        contains_point(b, x, y, z, ndim) && return true
    end
    return false
end

@inline function in_expanded_buffer(d::DynamicRegionShape{FT}, x::Real, y::Real, z::Real, buf::Real, ndim::Integer = 3)::Bool where {FT}
    @inbounds for b in d.boxes
        in_expanded_buffer(b, x, y, z, buf, ndim) && return true
    end
    return false
end

function bounding_box(d::DynamicRegionShape{FT}) where {FT}
    isempty(d.boxes) && return (SVector{3, FT}(Inf, Inf, Inf), SVector{3, FT}(-Inf, -Inf, -Inf))
    lo, hi = bounding_box(d.boxes[1])
    @inbounds for i in 2:length(d.boxes)
        b_lo, b_hi = bounding_box(d.boxes[i])
        lo = min.(lo, b_lo)
        hi = max.(hi, b_hi)
    end
    return (lo, hi)
end

@inline function surface_normal(d::DynamicRegionShape{FT}, x::Real, y::Real, z::Real, ndim::Integer = 3) where {FT}
    isempty(d.boxes) && return SVector{3, FT}(one(FT), zero(FT), zero(FT))
    best_i = 1
    dmin = signed_distance(d.boxes[1], x, y, z, ndim)
    @inbounds for i in 2:length(d.boxes)
        di = signed_distance(d.boxes[i], x, y, z, ndim)
        if di < dmin
            dmin = di
            best_i = i
        end
    end
    return surface_normal(d.boxes[best_i], x, y, z, ndim)
end

# ---------------------------------------------------------------------------
# Closest-Point / Signed-Distance / Outward-Normal Queries (`ShapeQuery`)
# ---------------------------------------------------------------------------

"""
    ShapeQuery{FT<:AbstractFloat}

Result of a closest-point / signed-distance query on an [`AbstractGeoShape`](@ref):
- `signed_dist`: signed distance (`< 0` inside, `> 0` outside).
- `normal`: outward unit surface normal (projected to active dimensions when `ndim < 3`).
- `closest`: closest point on the exposed surface.
"""
struct ShapeQuery{FT <: AbstractFloat}
    signed_dist::FT
    normal::SVector{3, FT}
    closest::SVector{3, FT}
end

@inline _shape_ft(::AbstractGeoShape) = Float64
@inline _shape_ft(::BoxShape{FT}) where {FT} = FT
@inline _shape_ft(::SphereShape{FT}) where {FT} = FT
@inline _shape_ft(::CylinderShape{FT}) where {FT} = FT
@inline _shape_ft(::EllipsoidShape{FT}) where {FT} = FT
@inline _shape_ft(::ShellShape{FT}) where {FT} = FT
@inline _shape_ft(::ParaboloidShape{FT}) where {FT} = FT
@inline _shape_ft(::DynamicRegionShape{FT}) where {FT} = FT
@inline _shape_ft(s::UnionShape) = promote_type(_shape_ft(s.a), _shape_ft(s.b))
@inline _shape_ft(s::IntersectionShape) = promote_type(_shape_ft(s.a), _shape_ft(s.b))
@inline _shape_ft(s::DifferenceShape) = promote_type(_shape_ft(s.a), _shape_ft(s.b))
@inline _shape_ft(s::ComplementShape) = _shape_ft(s.a)

@inline function _project_active_normal(n::SVector{3, FT}, dim::Int)::SVector{3, FT} where {FT}
    dim >= 3 && return n
    if dim == 2
        n2 = n[1] * n[1] + n[2] * n[2]
        if n2 > FT(1.0e-24)
            inv_n = inv(sqrt(n2))
            return SVector{3, FT}(n[1] * inv_n, n[2] * inv_n, zero(FT))
        end
        return SVector{3, FT}(zero(FT), zero(FT), zero(FT))
    end
    abs(n[1]) > FT(1.0e-12) && return SVector{3, FT}(n[1] >= zero(FT) ? one(FT) : -one(FT), zero(FT), zero(FT))
    return SVector{3, FT}(zero(FT), zero(FT), zero(FT))
end

"""
    bounding_radius(shape::AbstractGeoShape, center = nothing, ndim::Integer = 3) -> Float64

Return an upper-bound radius enclosing `shape` around `center` (defaults to the AABB
midpoint) over active finite dimensions `1:clamp(ndim, 1, 3)`. Returns `0.0` for
unbounded/opaque shapes.
"""
@inline function bounding_radius(s::SphereShape, center = nothing, ::Integer = 3)::Float64
    if center === nothing
        return Float64(s.radius)
    end
    dx = Float64(s.center[1]) - Float64(center[1])
    dy = Float64(s.center[2]) - Float64(center[2])
    dz = Float64(s.center[3]) - Float64(center[3])
    return sqrt(dx * dx + dy * dy + dz * dz) + Float64(s.radius)
end

@inline function bounding_radius(s::EllipsoidShape, center = nothing, ndim::Integer = 3)::Float64
    dim = clamp(Int(ndim), 1, 3)
    rmax = 0.0
    @inbounds for d in 1:dim
        rmax = max(rmax, Float64(s.radii[d]))
    end
    if center === nothing
        return rmax
    end
    d2 = 0.0
    @inbounds for d in 1:dim
        delta = Float64(s.center[d]) - Float64(center[d])
        d2 += delta * delta
    end
    return sqrt(d2) + rmax
end

@inline function bounding_radius(shape::AbstractGeoShape, center = nothing, ndim::Integer = 3)::Float64
    bb = bounding_box(shape)
    bb === nothing && return 0.0
    lo, hi = bb
    dim = clamp(Int(ndim), 1, 3)
    r2 = 0.0
    @inbounds for d in 1:dim
        l = Float64(lo[d])
        h = Float64(hi[d])
        (!isfinite(l) || !isfinite(h) || l > h || (h - l) > 1.0e20) && continue
        cd = center === nothing ? 0.5 * (l + h) : Float64(center[d])
        dm = max(abs(l - cd), abs(h - cd))
        r2 += dm * dm
    end
    return sqrt(r2)
end

"""
    shape_query(shape::AbstractGeoShape, x, y, z, ndim::Integer = 3) -> ShapeQuery
    shape_query(shape::AbstractGeoShape, r::Union{AbstractVector, NTuple{3, Real}}, ndim::Integer = 3) -> ShapeQuery

Compute the signed distance (`< 0` inside, `> 0` outside), outward unit surface normal,
and closest boundary point on `shape` for point `(x, y, z)` in `ndim` active dimensions.
"""
@inline shape_query(shape::AbstractGeoShape, r::Union{AbstractVector, NTuple{3, Real}}, ndim::Integer = 3) =
    shape_query(shape, r[1], r[2], r[3], ndim)

@inline function shape_query(s::SphereShape, x::Real, y::Real, z::Real, ndim::Integer = 3)
    FT = promote_type(_shape_ft(s), _coord_float_type(x, y, z))
    dim = clamp(Int(ndim), 1, 3)
    c = s.center
    dx = FT(x) - FT(c[1])
    dy = dim >= 2 ? (FT(y) - FT(c[2])) : zero(FT)
    dz = dim >= 3 ? (FT(z) - FT(c[3])) : zero(FT)
    r = sqrt(dx * dx + dy * dy + dz * dz)
    rad = FT(s.radius)
    sd = r - rad
    if r > zero(FT)
        inv_r = inv(r)
        n = SVector{3, FT}(dx * inv_r, dy * inv_r, dz * inv_r)
        q = SVector{3, FT}(
            FT(c[1]) + rad * n[1],
            dim >= 2 ? (FT(c[2]) + rad * n[2]) : FT(c[2]),
            dim >= 3 ? (FT(c[3]) + rad * n[3]) : FT(c[3]),
        )
        return ShapeQuery{FT}(sd, n, q)
    end
    return ShapeQuery{FT}(
        sd,
        SVector{3, FT}(zero(FT), zero(FT), zero(FT)),
        SVector{3, FT}(FT(c[1]), FT(c[2]), FT(c[3])),
    )
end

@inline function shape_query(s::BoxShape, x::Real, y::Real, z::Real, ndim::Integer = 3)
    FT = promote_type(_shape_ft(s), _coord_float_type(x, y, z))
    dim = clamp(Int(ndim), 1, 3)
    c = getfield(s, :center)
    h = getfield(s, :half_extents)
    lo = SVector{3, FT}(FT(c[1]) - FT(h[1]), FT(c[2]) - FT(h[2]), FT(c[3]) - FT(h[3]))
    hi = SVector{3, FT}(FT(c[1]) + FT(h[1]), FT(c[2]) + FT(h[2]), FT(c[3]) + FT(h[3]))
    p = SVector{3, FT}(FT(x), FT(y), FT(z))

    inside = true
    out_d2 = zero(FT)
    best_in_dist = FT(Inf)
    best_in_axis = 1
    best_in_sign = -one(FT)
    cx = zero(FT)
    cy = zero(FT)
    cz = dim < 3 ? FT(c[3]) : zero(FT)

    @inbounds for d in 1:dim
        pd = p[d]
        ld = lo[d]
        hd = hi[d]
        if pd < ld
            inside = false
            cd = ld
            delta = ld - pd
            out_d2 += delta * delta
        elseif pd > hd
            inside = false
            cd = hd
            delta = pd - hd
            out_d2 += delta * delta
        else
            cd = pd
            d_lo = pd - ld
            d_hi = hd - pd
            if d_lo < best_in_dist
                best_in_dist = d_lo
                best_in_axis = d
                best_in_sign = -one(FT)
            end
            if d_hi < best_in_dist
                best_in_dist = d_hi
                best_in_axis = d
                best_in_sign = one(FT)
            end
        end
        if d == 1
            cx = cd
        elseif d == 2
            cy = cd
        else
            cz = cd
        end
    end

    if inside
        val = best_in_sign < zero(FT) ? lo[best_in_axis] : hi[best_in_axis]
        if best_in_axis == 1
            cx = val
            n = SVector{3, FT}(best_in_sign, zero(FT), zero(FT))
        elseif best_in_axis == 2
            cy = val
            n = SVector{3, FT}(zero(FT), best_in_sign, zero(FT))
        else
            cz = val
            n = SVector{3, FT}(zero(FT), zero(FT), best_in_sign)
        end
        return ShapeQuery{FT}(-best_in_dist, n, SVector{3, FT}(cx, cy, cz))
    elseif out_d2 > zero(FT)
        dist = sqrt(out_d2)
        inv_d = inv(dist)
        nx = (p[1] - cx) * inv_d
        ny = dim >= 2 ? ((p[2] - cy) * inv_d) : zero(FT)
        nz = dim >= 3 ? ((p[3] - cz) * inv_d) : zero(FT)
        return ShapeQuery{FT}(dist, SVector{3, FT}(nx, ny, nz), SVector{3, FT}(cx, cy, cz))
    end
    nx = best_in_axis == 1 ? best_in_sign : zero(FT)
    ny = best_in_axis == 2 ? best_in_sign : zero(FT)
    nz = best_in_axis == 3 ? best_in_sign : zero(FT)
    return ShapeQuery{FT}(zero(FT), SVector{3, FT}(nx, ny, nz), SVector{3, FT}(cx, cy, cz))
end

@inline function _ellipsoid_closest_point(
        c::SVector{3, FT}, a::SVector{3, FT}, p::SVector{3, FT}, dim::Int,
    )::Tuple{SVector{3, FT}, FT} where {FT <: AbstractFloat}
    dx1 = p[1] - c[1]
    dx2 = dim >= 2 ? (p[2] - c[2]) : zero(FT)
    dx3 = dim >= 3 ? (p[3] - c[3]) : zero(FT)
    s1 = dx1 < zero(FT) ? -one(FT) : one(FT)
    s2 = dx2 < zero(FT) ? -one(FT) : one(FT)
    s3 = dx3 < zero(FT) ? -one(FT) : one(FT)
    y = SVector{3, FT}(abs(dx1), abs(dx2), abs(dx3))

    quad = zero(FT)
    a_min = FT(Inf)
    a_max = zero(FT)
    i_min = 1
    @inbounds for i in 1:dim
        ratio = y[i] / a[i]
        quad += ratio * ratio
        if a[i] < a_min
            a_min = a[i]
            i_min = i
        end
        a_max = max(a_max, a[i])
    end

    if quad == zero(FT)
        q_c = MVector{3, FT}(c[1], c[2], c[3])
        @inbounds q_c[i_min] = c[i_min] + a_min
        return (SVector{3, FT}(q_c), -a_min)
    end

    inside = quad < one(FT)

    # Degenerate interior case when all shortest-axis coordinates vanish.
    if inside
        sum_rest = zero(FT)
        has_min_zero = true
        tol_axis = FT(1.0e-12) * a_max
        @inbounds for i in 1:dim
            if abs(a[i] - a_min) <= tol_axis
                y[i] > zero(FT) && (has_min_zero = false)
            else
                denom = a[i] * a[i] - a_min * a_min
                term = a[i] * y[i] / denom
                sum_rest += term * term
            end
        end
        if has_min_zero && sum_rest < one(FT)
            d2 = zero(FT)
            q_min = a_min * sqrt(max(zero(FT), one(FT) - sum_rest))
            used_min = false
            q_out = MVector{3, FT}(c[1], c[2], c[3])
            s_vec = SVector{3, FT}(s1, s2, s3)
            @inbounds for i in 1:dim
                if abs(a[i] - a_min) <= tol_axis
                    if !used_min
                        q_out[i] = c[i] + s_vec[i] * q_min
                        d2 += q_min * q_min
                        used_min = true
                    else
                        q_out[i] = c[i]
                    end
                else
                    qi = a[i] * a[i] * y[i] / (a[i] * a[i] - a_min * a_min)
                    q_out[i] = c[i] + s_vec[i] * qi
                    delta = y[i] - qi
                    d2 += delta * delta
                end
            end
            return (SVector{3, FT}(q_out), -sqrt(d2))
        end
    end

    @inline function eval_g(t::FT)
        g = -one(FT)
        dg = zero(FT)
        @inbounds for i in 1:dim
            yi = y[i]
            yi == zero(FT) && continue
            ai = a[i]
            denom = ai * ai + t
            r = (ai * yi) / denom
            g += r * r
            dg -= FT(2) * r * r / denom
        end
        return (g, dg)
    end

    t_lo = zero(FT)
    t_hi = zero(FT)
    if inside
        max_ay = zero(FT)
        a_pole = a_max
        @inbounds for i in 1:dim
            if y[i] > zero(FT)
                max_ay = max(max_ay, a[i] * y[i])
                a_pole = min(a_pole, a[i])
            end
        end
        t_lo = -a_pole * a_pole + FT(1.0e-12) * a_pole * max_ay
        for _ in 1:64
            g_tmp, _ = eval_g(t_lo)
            g_tmp >= zero(FT) && break
            t_lo = FT(0.5) * (t_lo - a_pole * a_pole)
        end
        t_hi = zero(FT)
    else
        t_lo = zero(FT)
        norm_ay = zero(FT)
        @inbounds for i in 1:dim
            ay = a[i] * y[i]
            norm_ay += ay * ay
        end
        t_hi = sqrt(norm_ay)
        for _ in 1:64
            g_tmp, _ = eval_g(t_hi)
            g_tmp <= zero(FT) && break
            t_hi *= FT(2)
        end
    end

    t = FT(0.5) * (t_lo + t_hi)
    tol_t = FT === Float32 ? FT(1.0e-6) : FT(1.0e-14)
    for _ in 1:40
        g, dg = eval_g(t)
        (abs(g) < tol_t || (t_hi - t_lo) <= tol_t * (one(FT) + abs(t))) && break
        if g > zero(FT)
            t_lo = t
        else
            t_hi = t
        end
        t_new = dg != zero(FT) ? (t - g / dg) : FT(0.5) * (t_lo + t_hi)
        t = (t_new > t_lo && t_new < t_hi) ? t_new : FT(0.5) * (t_lo + t_hi)
    end

    d2 = zero(FT)
    q_res = MVector{3, FT}(c[1], c[2], c[3])
    s_vec = SVector{3, FT}(s1, s2, s3)
    @inbounds for i in 1:dim
        if y[i] == zero(FT)
            q_res[i] = c[i]
            continue
        end
        ai2 = a[i] * a[i]
        qi = (ai2 * y[i]) / (ai2 + t)
        q_res[i] = c[i] + s_vec[i] * qi
        delta = y[i] - qi
        d2 += delta * delta
    end
    dist = sqrt(d2)
    return (SVector{3, FT}(q_res), inside ? -dist : dist)
end

@inline function shape_query(s::EllipsoidShape, x::Real, y::Real, z::Real, ndim::Integer = 3)
    FT = promote_type(_shape_ft(s), _coord_float_type(x, y, z))
    dim = clamp(Int(ndim), 1, 3)
    c = SVector{3, FT}(FT(s.center[1]), FT(s.center[2]), FT(s.center[3]))
    a = SVector{3, FT}(FT(s.radii[1]), FT(s.radii[2]), FT(s.radii[3]))
    p = SVector{3, FT}(FT(x), FT(y), FT(z))
    closest, sd = _ellipsoid_closest_point(c, a, p, dim)
    r_bound = FT(bounding_radius(s, nothing, dim))
    dist = abs(sd)
    tol = (FT === Float32 ? FT(1.0e-5) : FT(1.0e-12)) * max(one(FT), r_bound)
    if dist > tol
        sgn = sd < zero(FT) ? -one(FT) : one(FT)
        inv_d = sgn / dist
        nx = (p[1] - closest[1]) * inv_d
        ny = dim >= 2 ? ((p[2] - closest[2]) * inv_d) : zero(FT)
        nz = dim >= 3 ? ((p[3] - closest[3]) * inv_d) : zero(FT)
        return ShapeQuery{FT}(sd, SVector{3, FT}(nx, ny, nz), closest)
    end
    gx = (p[1] - c[1]) / (a[1] * a[1])
    gy = dim >= 2 ? ((p[2] - c[2]) / (a[2] * a[2])) : zero(FT)
    gz = dim >= 3 ? ((p[3] - c[3]) / (a[3] * a[3])) : zero(FT)
    g2 = gx * gx + gy * gy + gz * gz
    if g2 > zero(FT)
        inv_g = inv(sqrt(g2))
        return ShapeQuery{FT}(sd, SVector{3, FT}(gx * inv_g, gy * inv_g, gz * inv_g), closest)
    end
    return ShapeQuery{FT}(sd, SVector{3, FT}(one(FT), zero(FT), zero(FT)), closest)
end

@inline function shape_query(s::CylinderShape, x::Real, y::Real, z::Real, ndim::Integer = 3)
    FT = promote_type(_shape_ft(s), _coord_float_type(x, y, z))
    dim = clamp(Int(ndim), 1, 3)
    c = SVector{3, FT}(FT(s.center[1]), FT(s.center[2]), FT(s.center[3]))
    a = SVector{3, FT}(FT(s.axis[1]), FT(s.axis[2]), FT(s.axis[3]))
    p = SVector{3, FT}(
        FT(x),
        dim >= 2 ? FT(y) : c[2],
        dim >= 3 ? FT(z) : c[3],
    ) - c
    zproj = dot(p, a)
    pr = p - zproj * a
    rperp = sqrt(pr[1] * pr[1] + pr[2] * pr[2] + pr[3] * pr[3])
    rad = FT(s.radius)
    dr = rperp - rad

    er = if rperp > zero(FT)
        pr / rperp
    elseif abs(a[1]) < FT(0.9)
        t = SVector{3, FT}(one(FT) - a[1] * a[1], -a[1] * a[2], -a[1] * a[3])
        t / sqrt(dot(t, t))
    else
        t = SVector{3, FT}(-a[2] * a[1], one(FT) - a[2] * a[2], -a[2] * a[3])
        t / sqrt(dot(t, t))
    end

    use_axial = !isinf(s.half_height) && !(dim < 3 && abs(a[3]) >= FT(1.0 - 1.0e-12))
    hh = FT(s.half_height)
    da = use_axial ? (abs(zproj) - hh) : -FT(Inf)
    sa = zproj >= zero(FT) ? one(FT) : -one(FT)

    if dr > zero(FT) && da > zero(FT)
        dist = hypot(dr, da)
        inv_d = inv(dist)
        q_raw = c + rad * er + (sa * hh) * a
        n_raw = (dr * inv_d) * er + ((sa * da) * inv_d) * a
    elseif dr >= da
        dist = dr
        q_raw = c + rad * er + zproj * a
        n_raw = er
    else
        dist = da
        q_raw = c + pr + (sa * hh) * a
        n_raw = sa * a
    end

    if dim < 3
        n_raw = _project_active_normal(n_raw, dim)
        q_raw = SVector{3, FT}(q_raw[1], dim >= 2 ? q_raw[2] : c[2], c[3])
    end
    return ShapeQuery{FT}(dist, n_raw, q_raw)
end

@inline function shape_query(s::ShellShape, x::Real, y::Real, z::Real, ndim::Integer = 3)
    FT = promote_type(_shape_ft(s), _coord_float_type(x, y, z))
    dim = clamp(Int(ndim), 1, 3)
    c = s.center
    dx = FT(x) - FT(c[1])
    dy = dim >= 2 ? (FT(y) - FT(c[2])) : zero(FT)
    dz = dim >= 3 ? (FT(z) - FT(c[3])) : zero(FT)
    r = sqrt(dx * dx + dy * dy + dz * dz)
    u = r > zero(FT) ? SVector{3, FT}(dx / r, dy / r, dz / r) : SVector{3, FT}(one(FT), zero(FT), zero(FT))
    ri = FT(s.r_inner)
    ro = FT(s.r_outer)
    d_in = ri - r
    d_out = r - ro
    if d_in > d_out
        n = -u
        q = SVector{3, FT}(FT(c[1]) + ri * u[1], dim >= 2 ? (FT(c[2]) + ri * u[2]) : FT(c[2]), dim >= 3 ? (FT(c[3]) + ri * u[3]) : FT(c[3]))
        return ShapeQuery{FT}(d_in, n, q)
    end
    q = SVector{3, FT}(FT(c[1]) + ro * u[1], dim >= 2 ? (FT(c[2]) + ro * u[2]) : FT(c[2]), dim >= 3 ? (FT(c[3]) + ro * u[3]) : FT(c[3]))
    return ShapeQuery{FT}(d_out, u, q)
end

@inline function shape_query(s::ParaboloidShape, x::Real, y::Real, z::Real, ndim::Integer = 3)
    FT = promote_type(_shape_ft(s), _coord_float_type(x, y, z))
    dim = clamp(Int(ndim), 1, 3)
    sd = FT(signed_distance(s, x, y, z, dim))
    n = _project_active_normal(SVector{3, FT}(surface_normal(s, x, y, z, dim)), dim)
    p = SVector{3, FT}(FT(x), dim >= 2 ? FT(y) : FT(s.nose[2]), dim >= 3 ? FT(z) : FT(s.nose[3]))
    return ShapeQuery{FT}(sd, n, p - sd * n)
end

@inline function _fd_active_normal(
        shape::AbstractGeoShape, pt::SVector{3, FT}, dim::Int, eps::FT, c_fb::SVector{3, FT},
    )::SVector{3, FT} where {FT <: AbstractFloat}
    inv2e = inv(FT(2) * eps)
    gx = (
        FT(signed_distance(shape, pt[1] + eps, pt[2], pt[3], dim)) -
            FT(signed_distance(shape, pt[1] - eps, pt[2], pt[3], dim))
    ) * inv2e
    gy = dim >= 2 ? (
            FT(signed_distance(shape, pt[1], pt[2] + eps, pt[3], dim)) -
            FT(signed_distance(shape, pt[1], pt[2] - eps, pt[3], dim))
        ) * inv2e : zero(FT)
    gz = dim >= 3 ? (
            FT(signed_distance(shape, pt[1], pt[2], pt[3] + eps, dim)) -
            FT(signed_distance(shape, pt[1], pt[2], pt[3] - eps, dim))
        ) * inv2e : zero(FT)
    n2 = gx * gx + gy * gy + gz * gz
    if n2 > FT(1.0e-24)
        inv_n = inv(sqrt(n2))
        return SVector{3, FT}(gx * inv_n, gy * inv_n, gz * inv_n)
    end
    rx = pt[1] - c_fb[1]
    ry = dim >= 2 ? (pt[2] - c_fb[2]) : zero(FT)
    rz = dim >= 3 ? (pt[3] - c_fb[3]) : zero(FT)
    r2 = rx * rx + ry * ry + rz * rz
    if r2 > FT(1.0e-24)
        inv_r = inv(sqrt(r2))
        return SVector{3, FT}(rx * inv_r, ry * inv_r, rz * inv_r)
    end
    return SVector{3, FT}(one(FT), zero(FT), zero(FT))
end

@inline function shape_query(shape::AbstractGeoShape, x::Real, y::Real, z::Real, ndim::Integer = 3)
    FT = promote_type(_shape_ft(shape), _coord_float_type(x, y, z))
    dim = clamp(Int(ndim), 1, 3)
    bb = bounding_box(shape)
    c_fb = if bb === nothing
        zero(SVector{3, FT})
    else
        lo, hi = bb
        SVector{3, FT}(
            isfinite(lo[1]) && isfinite(hi[1]) ? FT(0.5) * (FT(lo[1]) + FT(hi[1])) : zero(FT),
            isfinite(lo[2]) && isfinite(hi[2]) ? FT(0.5) * (FT(lo[2]) + FT(hi[2])) : zero(FT),
            isfinite(lo[3]) && isfinite(hi[3]) ? FT(0.5) * (FT(lo[3]) + FT(hi[3])) : zero(FT),
        )
    end
    r_bound = FT(bounding_radius(shape, c_fb, dim))
    scale = max(one(FT), r_bound)
    eps = (FT === Float32 ? FT(1.0e-4) : FT(1.0e-5)) * scale
    pad = (FT === Float32 ? FT(1.0e-5) : FT(1.0e-6)) * scale

    p = SVector{3, FT}(FT(x), FT(y), FT(z))
    sd = FT(signed_distance(shape, p[1], p[2], p[3], dim))
    nrm = _fd_active_normal(shape, p, dim, eps, c_fb)
    closest = p - sd * nrm

    if sd < zero(FT)
        probe = closest + pad * nrm
        if signed_distance(shape, probe[1], probe[2], probe[3], dim) < 0
            # One-shot projection landed inside an overlapping component: march outward
            # along the SDF gradient until reaching the exposed boundary.
            prev = p
            cur = probe
            sd_cur = FT(signed_distance(shape, cur[1], cur[2], cur[3], dim))
            for _ in 1:32
                sd_cur >= zero(FT) && break
                prev = cur
                n_step = _fd_active_normal(shape, cur, dim, eps, c_fb)
                step_len = max(-sd_cur, pad) + pad
                cur = cur + step_len * n_step
                sd_cur = FT(signed_distance(shape, cur[1], cur[2], cur[3], dim))
            end

            if sd_cur >= zero(FT)
                lo_pt = prev
                hi_pt = cur
                for _ in 1:16
                    mid = FT(0.5) * (lo_pt + hi_pt)
                    if signed_distance(shape, mid[1], mid[2], mid[3], dim) < 0
                        lo_pt = mid
                    else
                        hi_pt = mid
                    end
                end
                closest = FT(0.5) * (lo_pt + hi_pt)
                nrm = _fd_active_normal(shape, closest, dim, eps, c_fb)
                d_out = hi_pt - prev
                dot_dir = nrm[1] * d_out[1] + (dim >= 2 ? nrm[2] * d_out[2] : zero(FT)) +
                    (dim >= 3 ? nrm[3] * d_out[3] : zero(FT))
                dir2 = d_out[1]^2 + (dim >= 2 ? d_out[2]^2 : zero(FT)) +
                    (dim >= 3 ? d_out[3]^2 : zero(FT))
                if dot_dir <= zero(FT) && dir2 > zero(FT)
                    inv_dir = inv(sqrt(dir2))
                    nrm = SVector{3, FT}(
                        d_out[1] * inv_dir,
                        dim >= 2 ? d_out[2] * inv_dir : zero(FT),
                        dim >= 3 ? d_out[3] * inv_dir : zero(FT),
                    )
                end
                dl1 = p[1] - closest[1]
                dl2 = dim >= 2 ? (p[2] - closest[2]) : zero(FT)
                dl3 = dim >= 3 ? (p[3] - closest[3]) : zero(FT)
                sd = -sqrt(dl1 * dl1 + dl2 * dl2 + dl3 * dl3)
            end
        end
    end

    if dim < 3
        closest = SVector{3, FT}(closest[1], dim >= 2 ? closest[2] : p[2], p[3])
    end
    return ShapeQuery{FT}(sd, nrm, closest)
end
