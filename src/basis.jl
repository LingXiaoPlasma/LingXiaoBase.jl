# ==============================================================================
# Nodal Gauss-Lobatto-Legendre (GLL) Basis, 2:1 AMR Mortars & Tensor Indexing
# ==============================================================================
# Pure-Julia, zero-allocation, type-stable implementation requiring no external
# quadrature or polynomial packages.

"""
    GLLBasis{P, FT <: AbstractFloat, M <: SMatrix{P, P, FT}}

Immutable, `isbits` nodal Gauss-Lobatto-Legendre (GLL) spectral-element basis with
`P >= 1` nodes per spatial dimension (polynomial degree `p = P - 1`).

Fields:
- `ξ::SVector{P, FT}`: reference GLL nodes on `[-1, 1]`
- `w::SVector{P, FT}`: GLL quadrature weights (`sum(w) == 2`)
- `w_inv::SVector{P, FT}`: reciprocal quadrature weights `1 ./ w`
- `D::M`: strong differentiation matrix `D[i, j] = ℓ'_j(ξ_i)`
- `D_weak::M`: weak differentiation matrix `-W⁻¹ Dᵀ W`
- `M_int::M`: exact nodal antiderivative matrix `M_int[α, β] = ∫_{-1}^{ξ_α} ℓ_β(s) ds`
- `modal_hi::SVector{P, FT}`: GLL-orthonormalized highest-degree Legendre mode `L_{P-1}(ξ)`
"""
struct GLLBasis{P, FT <: AbstractFloat, M <: SMatrix{P, P, FT}}
    ξ::SVector{P, FT}
    w::SVector{P, FT}
    w_inv::SVector{P, FT}
    D::M
    D_weak::M
    M_int::M
    modal_hi::SVector{P, FT}
end

"""
    GLLBasis4{FT}

Concrete alias for the four-node (`P = 4`, polynomial degree `p = 3`) nodal GLL basis in type `FT`.
"""
const GLLBasis4{FT} = GLLBasis{4, FT, SMatrix{4, 4, FT, 16}}

"""
    GLLMortar{P, FT <: AbstractFloat, M <: SMatrix{P, P, FT}}

Immutable, `isbits` 2:1 adaptive mesh refinement (AMR) mortar operator bundle for a
`P`-node GLL basis in floating-point type `FT`.

Fields:
- `P_left::M`, `P_right::M`: `P × P` Lagrange prolongation matrices mapping `[-1, 1]` onto
  `[-1, 0]` and `[0, 1]`
- `R_left::M`, `R_right::M`: `P × P` exact conservative `L²` restriction matrices
  satisfying `R_left * P_left + R_right * P_right = I`
"""
struct GLLMortar{P, FT <: AbstractFloat, M <: SMatrix{P, P, FT}}
    P_left::M
    P_right::M
    R_left::M
    R_right::M
end

@inline function _eval_legendre_and_prev(N::Int, x::Float64)
    p0 = 1.0
    p1 = x
    for k in 2:N
        pk = ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
        p0, p1 = p1, pk
    end
    return p0, p1
end

@inline function _gll_nodes_weights_static(::Val{P}) where {P}
    P >= 1 || throw(ArgumentError("GLL nodes require P >= 1, got P = $P"))
    ξ = MVector{P, Float64}(undef)
    w = MVector{P, Float64}(undef)
    if P == 1
        @inbounds ξ[1] = 0.0
        @inbounds w[1] = 2.0
        return SVector(ξ), SVector(w)
    end
    N = P - 1
    w_end = 2.0 / (P * N)
    @inbounds begin
        ξ[1] = -1.0
        ξ[P] = 1.0
        w[1] = w_end
        w[P] = w_end
    end
    half = P >>> 1
    @inbounds for i in 2:half
        x = -cos(pi * (i - 1) / N)
        for _ in 1:25
            p0, p1 = _eval_legendre_and_prev(N, x)
            q = N * (p0 - x * p1)
            omx2 = 1.0 - x * x
            dx = (omx2 * q) / (2.0 * x * q - N * (N + 1) * omx2 * p1)
            x -= dx
            abs(dx) <= 1.0e-15 && break
        end
        _, pN = _eval_legendre_and_prev(N, x)
        wi = 2.0 / (P * N * pN * pN)
        ξ[i] = x
        ξ[P + 1 - i] = -x
        w[i] = wi
        w[P + 1 - i] = wi
    end
    if isodd(P)
        mid = half + 1
        @inbounds ξ[mid] = 0.0
        _, pN = _eval_legendre_and_prev(N, 0.0)
        @inbounds w[mid] = 2.0 / (P * N * pN * pN)
    end
    return SVector(ξ), SVector(w)
end

"""
    gll_nodes_weights(::Val{P}, ::Type{FT}=Float64) -> (SVector{P, FT}, SVector{P, FT})
    gll_nodes_weights(P::Integer, ::Type{FT}=Float64) -> (Vector{FT}, Vector{FT})

Compute the `P`-point Gauss-Lobatto-Legendre (GLL) quadrature nodes `ξ ∈ [-1, 1]` and
weights `w` (`sum(w) == 2`) in floating-point type `FT`. The `Val{P}` method performs
zero heap allocations.
"""
@inline function gll_nodes_weights(::Val{P}, ::Type{FT} = Float64) where {P, FT <: AbstractFloat}
    ξ, w = _gll_nodes_weights_static(Val(P))
    return SVector{P, FT}(ξ), SVector{P, FT}(w)
end

function gll_nodes_weights(P_in::Integer, ::Type{FT} = Float64) where {FT <: AbstractFloat}
    P = Int(P_in)
    P >= 1 || throw(ArgumentError("GLL nodes require P >= 1, got P = $P"))
    ξ = Vector{FT}(undef, P)
    w = Vector{FT}(undef, P)
    if P == 1
        @inbounds ξ[1] = zero(FT)
        @inbounds w[1] = FT(2)
        return ξ, w
    end
    N = P - 1
    w_end = FT(2.0 / (P * N))
    @inbounds begin
        ξ[1] = -one(FT)
        ξ[P] = one(FT)
        w[1] = w_end
        w[P] = w_end
    end
    half = P >>> 1
    @inbounds for i in 2:half
        x = -cos(pi * (i - 1) / N)
        for _ in 1:25
            p0, p1 = _eval_legendre_and_prev(N, x)
            q = N * (p0 - x * p1)
            omx2 = 1.0 - x * x
            dx = (omx2 * q) / (2.0 * x * q - N * (N + 1) * omx2 * p1)
            x -= dx
            abs(dx) <= 1.0e-15 && break
        end
        _, pN = _eval_legendre_and_prev(N, x)
        wi = FT(2.0 / (P * N * pN * pN))
        xf = FT(x)
        ξ[i] = xf
        ξ[P + 1 - i] = -xf
        w[i] = wi
        w[P + 1 - i] = wi
    end
    if isodd(P)
        mid = half + 1
        @inbounds ξ[mid] = zero(FT)
        _, pN = _eval_legendre_and_prev(N, 0.0)
        @inbounds w[mid] = FT(2.0 / (P * N * pN * pN))
    end
    return ξ, w
end

@inline function _lagrange_eval_static(ξ_src::SVector{P, Float64}, ξ_dst::SVector{P, Float64}) where {P}
    M = MMatrix{P, P, Float64}(undef)
    if P == 1
        @inbounds M[1, 1] = 1.0
        return SMatrix(M)
    end
    bw = MVector{P, Float64}(undef)
    @inbounds for j in 1:P
        prod_w = 1.0
        xj = ξ_src[j]
        for k in 1:P
            k == j && continue
            prod_w *= (xj - ξ_src[k])
        end
        bw[j] = 1.0 / prod_w
    end
    @inbounds for i in 1:P
        x = ξ_dst[i]
        exact = 0
        for j in 1:P
            if abs(x - ξ_src[j]) < 1.0e-14
                exact = j
                break
            end
        end
        if exact > 0
            for j in 1:P
                M[i, j] = (j == exact) ? 1.0 : 0.0
            end
        else
            s = 0.0
            for j in 1:P
                t = bw[j] / (x - ξ_src[j])
                M[i, j] = t
                s += t
            end
            inv_s = 1.0 / s
            for j in 1:P
                M[i, j] *= inv_s
            end
        end
    end
    return SMatrix(M)
end

@inline function _spd_inv_static(G::SMatrix{P, P, Float64}) where {P}
    L = MMatrix{P, P, Float64}(undef)
    @inbounds for j in 1:P
        for i in 1:(j - 1)
            L[i, j] = 0.0
        end
        s = G[j, j]
        for k in 1:(j - 1)
            s -= L[j, k]^2
        end
        Ljj = sqrt(s)
        L[j, j] = Ljj
        inv_Ljj = 1.0 / Ljj
        for i in (j + 1):P
            s2 = G[i, j]
            for k in 1:(j - 1)
                s2 -= L[i, k] * L[j, k]
            end
            L[i, j] = s2 * inv_Ljj
        end
    end
    Linv = MMatrix{P, P, Float64}(undef)
    @inbounds for j in 1:P
        for i in 1:(j - 1)
            Linv[i, j] = 0.0
        end
        Linv[j, j] = 1.0 / L[j, j]
        for i in (j + 1):P
            s = 0.0
            for k in j:(i - 1)
                s -= L[i, k] * Linv[k, j]
            end
            Linv[i, j] = s / L[i, i]
        end
    end
    Ginv = MMatrix{P, P, Float64}(undef)
    @inbounds for j in 1:P, i in 1:P
        s = 0.0
        k0 = max(i, j)
        for k in k0:P
            s += Linv[k, i] * Linv[k, j]
        end
        Ginv[i, j] = s
    end
    return SMatrix(Ginv)
end

@inline function _build_gll_basis(::Val{P}, ::Type{FT}) where {P, FT <: AbstractFloat}
    P >= 1 || throw(ArgumentError("GLLBasis requires P >= 1 nodes, got P = $P"))
    MType = SMatrix{P, P, FT, P * P}
    if P == 1
        return GLLBasis{1, FT, MType}(
            SVector{1, FT}(zero(FT)),
            SVector{1, FT}(FT(2)),
            SVector{1, FT}(FT(0.5)),
            MType(zero(FT)),
            MType(zero(FT)),
            MType(one(FT)),
            SVector{1, FT}(FT(inv(sqrt(2.0)))),
        )
    end

    ξ, w = _gll_nodes_weights_static(Val(P))
    N = P - 1

    L = MMatrix{P, P + 1, Float64}(undef)
    @inbounds for i in 1:P
        x = ξ[i]
        L[i, 1] = 1.0
        L[i, 2] = x
        for k in 2:P
            L[i, k + 1] = ((2 * k - 1) * x * L[i, k] - (k - 1) * L[i, k - 1]) / k
        end
    end

    D = MMatrix{P, P, Float64}(undef)
    @inbounds for j in 1:P, i in 1:P
        if i == j
            D[i, j] = 0.0
        else
            D[i, j] = L[i, P] / (L[j, P] * (ξ[i] - ξ[j]))
        end
    end
    @inbounds begin
        D[1, 1] = -0.25 * P * N
        D[P, P] = 0.25 * P * N
    end

    Dw = MMatrix{P, P, Float64}(undef)
    @inbounds for m in 1:P, n in 1:P
        Dw[n, m] = -(w[m] / w[n]) * D[m, n]
    end

    Mint = MMatrix{P, P, Float64}(undef)
    @inbounds for β in 1:P
        wβ = w[β]
        for α in 1:P
            s = 0.5 * (ξ[α] + 1.0)
            for k in 1:(P - 2)
                s += 0.5 * L[β, k + 1] * (L[α, k + 2] - L[α, k])
            end
            k_hi = P - 1
            s += (k_hi / (2.0 * (2 * k_hi + 1))) * L[β, k_hi + 1] * (L[α, k_hi + 2] - L[α, k_hi])
            Mint[α, β] = wβ * s
        end
    end

    mhi = MVector{P, Float64}(undef)
    nrm2 = 0.0
    @inbounds for i in 1:P
        vi = L[i, P]
        mhi[i] = vi
        nrm2 += w[i] * vi * vi
    end
    inv_nrm = 1.0 / sqrt(nrm2)
    @inbounds for i in 1:P
        mhi[i] *= inv_nrm
    end

    return GLLBasis{P, FT, MType}(
        SVector{P, FT}(ξ),
        SVector{P, FT}(w),
        SVector{P, FT}(inv.(w)),
        MType(D),
        MType(Dw),
        MType(Mint),
        SVector{P, FT}(mhi),
    )
end

@inline function _build_gll_mortar(::Val{P}, ::Type{FT}) where {P, FT <: AbstractFloat}
    P >= 1 || throw(ArgumentError("GLLMortar requires P >= 1 nodes, got P = $P"))
    MType = SMatrix{P, P, FT, P * P}
    if P == 1
        return GLLMortar{1, FT, MType}(
            MType(one(FT)),
            MType(one(FT)),
            MType(FT(0.5)),
            MType(FT(0.5)),
        )
    end

    ξ, w = _gll_nodes_weights_static(Val(P))
    ξL = 0.5 .* (ξ .- 1.0)
    ξR = 0.5 .* (ξ .+ 1.0)
    PL = _lagrange_eval_static(ξ, ξL)
    PR = _lagrange_eval_static(ξ, ξR)

    G = MMatrix{P, P, Float64}(undef)
    @inbounds for j in 1:P, i in 1:P
        s = 0.0
        for k in 1:P
            s += w[k] * (PL[k, i] * PL[k, j] + PR[k, i] * PR[k, j])
        end
        G[i, j] = 0.5 * s
    end
    G_inv = _spd_inv_static(SMatrix(G))

    RL = MMatrix{P, P, Float64}(undef)
    RR = MMatrix{P, P, Float64}(undef)
    @inbounds for j in 1:P, i in 1:P
        sL = 0.0
        sR = 0.0
        wj = w[j]
        for k in 1:P
            gik = G_inv[i, k]
            sL += gik * PL[j, k]
            sR += gik * PR[j, k]
        end
        RL[i, j] = 0.5 * wj * sL
        RR[i, j] = 0.5 * wj * sR
    end

    return GLLMortar{P, FT, MType}(
        MType(PL),
        MType(PR),
        MType(RL),
        MType(RR),
    )
end

const _GLL_CACHE_F64 = (
    _build_gll_basis(Val(1), Float64),
    _build_gll_basis(Val(2), Float64),
    _build_gll_basis(Val(3), Float64),
    _build_gll_basis(Val(4), Float64),
    _build_gll_basis(Val(5), Float64),
    _build_gll_basis(Val(6), Float64),
    _build_gll_basis(Val(7), Float64),
    _build_gll_basis(Val(8), Float64),
)

const _GLL_CACHE_F32 = (
    _build_gll_basis(Val(1), Float32),
    _build_gll_basis(Val(2), Float32),
    _build_gll_basis(Val(3), Float32),
    _build_gll_basis(Val(4), Float32),
    _build_gll_basis(Val(5), Float32),
    _build_gll_basis(Val(6), Float32),
    _build_gll_basis(Val(7), Float32),
    _build_gll_basis(Val(8), Float32),
)

const _GLL_MORTAR_CACHE_F64 = (
    _build_gll_mortar(Val(1), Float64),
    _build_gll_mortar(Val(2), Float64),
    _build_gll_mortar(Val(3), Float64),
    _build_gll_mortar(Val(4), Float64),
    _build_gll_mortar(Val(5), Float64),
    _build_gll_mortar(Val(6), Float64),
    _build_gll_mortar(Val(7), Float64),
    _build_gll_mortar(Val(8), Float64),
)

const _GLL_MORTAR_CACHE_F32 = (
    _build_gll_mortar(Val(1), Float32),
    _build_gll_mortar(Val(2), Float32),
    _build_gll_mortar(Val(3), Float32),
    _build_gll_mortar(Val(4), Float32),
    _build_gll_mortar(Val(5), Float32),
    _build_gll_mortar(Val(6), Float32),
    _build_gll_mortar(Val(7), Float32),
    _build_gll_mortar(Val(8), Float32),
)

"""
    gll_basis(::Val{P}, ::Type{FT}=Float64) where {P, FT<:AbstractFloat}
    gll_basis(P::Integer, ::Type{FT}=Float64) where {FT<:AbstractFloat}

Return a `P`-node (`P >= 1`, polynomial degree `P - 1`) `GLLBasis{P, FT}` in floating-point
type `FT`. For `P ∈ 1:8` and `FT ∈ (Float64, Float32)`, returns the cached `isbits` basis
with zero heap allocation.
"""
@inline function gll_basis(::Val{P}, ::Type{FT} = Float64) where {P, FT <: AbstractFloat}
    P >= 1 || throw(ArgumentError("GLLBasis requires P >= 1 nodes, got P = $P"))
    if FT === Float64 && 1 <= P <= 8
        return @inbounds _GLL_CACHE_F64[P]
    elseif FT === Float32 && 1 <= P <= 8
        return @inbounds _GLL_CACHE_F32[P]
    end
    return _build_gll_basis(Val(P), FT)
end

Base.@constprop :aggressive @inline gll_basis(
    P::Integer, ::Type{FT} = Float64
) where {FT <: AbstractFloat} = gll_basis(Val(Int(P)), FT)

"""
    gll_basis_nodes(P::Integer, ::Type{FT}=Float64)

Explicitly construct a `GLLBasis` with `P >= 1` GLL nodes per dimension.
"""
Base.@constprop :aggressive @inline gll_basis_nodes(
    P::Integer, ::Type{FT} = Float64
) where {FT <: AbstractFloat} = gll_basis(Val(Int(P)), FT)

"""
    gll_basis_degree(degree::Integer, ::Type{FT}=Float64)

Construct a `GLLBasis` of polynomial `degree >= 0` (`degree + 1` GLL nodes per dimension).
"""
Base.@constprop :aggressive @inline function gll_basis_degree(
        degree::Integer, ::Type{FT} = Float64
    ) where {FT <: AbstractFloat}
    degree >= 0 || throw(ArgumentError("Polynomial degree must be >= 0, got $degree"))
    return gll_basis(Val(Int(degree) + 1), FT)
end

"""
    gll_basis4(::Type{FT}=Float32) where {FT<:AbstractFloat}

Return the four-node (`P = 4`, degree `3`) GLL basis in type `FT`.
"""
@inline gll_basis4(::Type{FT} = Float32) where {FT <: AbstractFloat} = gll_basis(Val(4), FT)

"""
    gll_mortar(::Val{P}, ::Type{FT}=Float64) where {P, FT<:AbstractFloat}
    gll_mortar(P::Integer, ::Type{FT}=Float64) where {FT<:AbstractFloat}
    gll_mortar(basis::GLLBasis{P, FT}) where {P, FT<:AbstractFloat}

Return the 2:1 AMR mortar prolongation/restriction operators (`GLLMortar{P, FT}`) for a
`P`-node GLL basis in floating-point type `FT`. For `P ∈ 1:8` and `FT ∈ (Float64, Float32)`,
returns the cached `isbits` mortar with zero heap allocation.
"""
@inline function gll_mortar(::Val{P}, ::Type{FT} = Float64) where {P, FT <: AbstractFloat}
    P >= 1 || throw(ArgumentError("GLLMortar requires P >= 1 nodes, got P = $P"))
    if FT === Float64 && 1 <= P <= 8
        return @inbounds _GLL_MORTAR_CACHE_F64[P]
    elseif FT === Float32 && 1 <= P <= 8
        return @inbounds _GLL_MORTAR_CACHE_F32[P]
    end
    return _build_gll_mortar(Val(P), FT)
end

Base.@constprop :aggressive @inline gll_mortar(
    P::Integer, ::Type{FT} = Float64
) where {FT <: AbstractFloat} = gll_mortar(Val(Int(P)), FT)

@inline gll_mortar(::GLLBasis{P, FT}) where {P, FT <: AbstractFloat} = gll_mortar(Val(P), FT)

"""
    node_index_1d(ax::Integer) -> Int

1D linear GLL node index within a spatial element.
"""
@inline node_index_1d(ax::Integer) = Int(ax)

"""
    node_index_2d(ax::Integer, ay::Integer, P::Integer) -> Int

2D column-major linear GLL node index `ax + P * (ay - 1)` within a spatial element.
"""
@inline node_index_2d(ax::Integer, ay::Integer, P::Integer) = Int(ax) + Int(P) * (Int(ay) - 1)

"""
    node_index_3d(ax::Integer, ay::Integer, az::Integer, P::Integer) -> Int

3D column-major linear GLL node index `ax + P * ((ay - 1) + P * (az - 1))` within a spatial element.
"""
@inline node_index_3d(ax::Integer, ay::Integer, az::Integer, P::Integer) =
    Int(ax) + Int(P) * ((Int(ay) - 1) + Int(P) * (Int(az) - 1))

"""
    cell_node_coord(x_lo, dx, ξ_a)
    cell_node_coord(plo, dx, idx::Integer, ξ_a)

Map reference coordinate `ξ_a ∈ [-1, 1]` to physical position inside a cell of width `dx`
starting at `x_lo`, or inside 0-based cell index `idx` on a domain starting at `plo`.
Preserves the floating-point precision of its inputs (`Float32` stays `Float32`).
"""
@inline cell_node_coord(x_lo::FT, dx::FT, ξ_a::FT) where {FT <: AbstractFloat} =
    muladd(FT(0.5) * dx, ξ_a + one(FT), x_lo)

@inline function cell_node_coord(x_lo::Real, dx::Real, ξ_a::Real)
    FT = float(promote_type(typeof(x_lo), typeof(dx), typeof(ξ_a)))
    return cell_node_coord(FT(x_lo), FT(dx), FT(ξ_a))
end

@inline function cell_node_coord(plo::Real, dx::Real, idx::Integer, ξ_a::Real)
    FT = float(promote_type(typeof(plo), typeof(dx), typeof(ξ_a)))
    return muladd(FT(dx), FT(idx) + FT(0.5) * (FT(ξ_a) + one(FT)), FT(plo))
end

"""
    spatial_node_weights(basis::GLLBasis{P, FT}, ::Val{ND}; normalize::Bool = false) -> SVector{..., FT}

Return the tensor-product GLL quadrature weights for all `P^ND` spatial nodes in an `ND`D
element. By default weights sum to `2^ND`; pass `normalize = true` for cell-average weights
summing to `1`.
"""
@generated function spatial_node_weights(
        basis::GLLBasis{P, FT}, ::Val{ND}; normalize::Bool = false
    ) where {P, FT, ND}
    (1 <= ND <= 3) || throw(ArgumentError("Spatial dimension ND must be 1, 2, or 3, got $ND"))
    nn = P^ND
    exprs = Expr[]
    if ND == 1
        for ax in 1:P
            push!(exprs, :(w[$ax]))
        end
    elseif ND == 2
        for ay in 1:P, ax in 1:P
            push!(exprs, :(w[$ax] * w[$ay]))
        end
    else
        for az in 1:P, ay in 1:P, ax in 1:P
            push!(exprs, :(w[$ax] * w[$ay] * w[$az]))
        end
    end
    return quote
        w = normalize ? (basis.w .* FT(0.5)) : basis.w
        return SVector{$nn, FT}($(Expr(:tuple, exprs...)))
    end
end
