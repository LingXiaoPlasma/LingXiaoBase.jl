# ==============================================================================
# Unified Plasma Unit & Normalization Systems
# ==============================================================================

# Exact CODATA 2018 scalar constants (matching PlasmaPopulations.jl) so
# LingXiaoBase stays free of heavy dependencies.
const _MP_SI = 1.67262192369e-27
const _ME_SI = 9.1093837015e-31
const _E_SI = 1.602176634e-19
const _KB_SI = 1.380649e-23
const _C_SI = 299792458.0
const _MU0_SI = 1.25663706212e-6
const _RE_SI = 6.371e6

"""
    AbstractUnitSystem

Alias for [`AbstractPlasmaUnits`](@ref), retained for solver compatibility.
"""
const AbstractUnitSystem = AbstractPlasmaUnits

"""
    NormalizedUnits()

Dimensionless unit system where every quantity is already in code units.
Passing a `Unitful.Quantity` to `to_code` raises an `ArgumentError`.
"""
struct NormalizedUnits <: AbstractPlasmaUnits end

# ------------------------------------------------------------------------------
# HybridUnits (Alfvénic / ion-inertial normalization for hybrid-Vlasov solvers)
# ------------------------------------------------------------------------------

"""
    HybridUnits(; B0=1e-9, n0=5e6, m_i=_MP_SI, q_i=_E_SI, mu0=_MU0_SI, T=Float64)

Alfvénic + ion-inertial normalization container (`vA = 1`, `Omega_ci = 1`, `di = 1`).
"""
struct HybridUnits{T <: AbstractFloat} <: AbstractPlasmaUnits
    B0::T
    n0::T
    m_i::T
    q_i::T
    vA::T
    Omega_ci::T
    di::T
    E0::T
    J0::T
    P0::T
end

function HybridUnits(;
        B0::Real = 1.0e-9,
        n0::Real = 5.0e6,
        m_i::Real = _MP_SI,
        q_i::Real = _E_SI,
        mu0::Real = _MU0_SI,
        T::Type{<:AbstractFloat} = Float64,
    )
    B0_64 = Float64(B0)
    n0_64 = Float64(n0)
    mi_64 = Float64(m_i)
    qi_64 = Float64(q_i)
    mu0_64 = Float64(mu0)
    vA = B0_64 / sqrt(mu0_64 * n0_64 * mi_64)
    Omega_ci = qi_64 * B0_64 / mi_64
    di = vA / Omega_ci
    E0 = vA * B0_64
    J0 = B0_64 / (mu0_64 * di)
    P0 = (B0_64 * B0_64) / mu0_64
    return HybridUnits{T}(
        T(B0_64), T(n0_64), T(mi_64), T(qi_64),
        T(vA), T(Omega_ci), T(di), T(E0), T(J0), T(P0),
    )
end

"""
    to_normalized_velocity(u_si, units::HybridUnits)

Convert an SI velocity `u_si` (m/s) to Alfvén-normalized code units (`u_si / units.vA`).
"""
@inline to_normalized_velocity(u_si, units::HybridUnits) = u_si / units.vA

"""
    to_si_velocity(u_norm, units::HybridUnits)

Convert a normalized velocity `u_norm` from `HybridUnits` back to SI (m/s).
"""
@inline to_si_velocity(u_norm, units::HybridUnits) = u_norm * units.vA

"""
    to_normalized_length(x_si, units::HybridUnits)

Convert an SI length `x_si` (m) to ion-inertial-length code units (`x_si / units.di`).
"""
@inline to_normalized_length(x_si, units::HybridUnits) = x_si / units.di

"""
    to_si_length(x_norm, units::HybridUnits)

Convert a normalized length `x_norm` from `HybridUnits` back to SI (m).
"""
@inline to_si_length(x_norm, units::HybridUnits) = x_norm * units.di

"""
    to_normalized_time(t_si, units::HybridUnits)

Convert an SI time `t_si` (s) to inverse ion-gyrofrequency code units (`t_si * units.Omega_ci`).
"""
@inline to_normalized_time(t_si, units::HybridUnits) = t_si * units.Omega_ci

"""
    to_si_time(t_norm, units::HybridUnits)

Convert a normalized time `t_norm` from `HybridUnits` back to SI (s).
"""
@inline to_si_time(t_norm, units::HybridUnits) = t_norm / units.Omega_ci

"""
    to_normalized_B(B_si, units::HybridUnits)

Convert an SI magnetic field `B_si` (T) to `HybridUnits` code units (`B_si / units.B0`).
"""
@inline to_normalized_B(B_si, units::HybridUnits) = B_si / units.B0

"""
    to_si_B(B_norm, units::HybridUnits)

Convert a normalized magnetic field `B_norm` from `HybridUnits` back to SI (T).
"""
@inline to_si_B(B_norm, units::HybridUnits) = B_norm * units.B0

"""
    to_normalized_E(E_si, units::HybridUnits)

Convert an SI electric field `E_si` (V/m) to `HybridUnits` code units (`E_si / units.E0`).
"""
@inline to_normalized_E(E_si, units::HybridUnits) = E_si / units.E0

"""
    to_si_E(E_norm, units::HybridUnits)

Convert a normalized electric field `E_norm` from `HybridUnits` back to SI (V/m).
"""
@inline to_si_E(E_norm, units::HybridUnits) = E_norm * units.E0

"""
    to_normalized_density(n_si, units::HybridUnits)

Convert an SI number density `n_si` (m^-3) to `HybridUnits` code units (`n_si / units.n0`).
"""
@inline to_normalized_density(n_si, units::HybridUnits) = n_si / units.n0

"""
    to_si_density(n_norm, units::HybridUnits)

Convert a normalized number density `n_norm` from `HybridUnits` back to SI (m^-3).
"""
@inline to_si_density(n_norm, units::HybridUnits) = n_norm * units.n0

# ------------------------------------------------------------------------------
# HermiteUnits (electron-inertial normalization for Hermite-DG)
# ------------------------------------------------------------------------------

"""
    HermiteUnits(; B0=1e-9, n0=5e6, m_e=_ME_SI, m_i=_MP_SI, q_e=_E_SI, c=_C_SI, mu0=_MU0_SI,
                   wpe_wce=nothing, mass_ratio=nothing)

Electron-inertial normalization (`d_e = 1`, `ω_pe = 1`, `c = 1`, `m_e = 1`,
`Ω = ω_pe / ω_ce = wpe_wce`) for AW-Hermite DG Vlasov-Maxwell solvers (`LingXiaoHermite.jl`).
When `wpe_wce` is provided, `B0` is derived consistently from `n0` and `wpe_wce`.
When `mass_ratio` is provided, `m_i = mass_ratio * m_e`.
"""
struct HermiteUnits <: AbstractPlasmaUnits
    L0::Float64
    T0::Float64
    U0::Float64
    n0::Float64
    m_e::Float64
    m_i::Float64
    q_e::Float64
    rho0::Float64
    P0::Float64
    B0::Float64
    E0::Float64
    J0::Float64
    wpe_wce::Float64
    mass_ratio::Float64
end

function HermiteUnits(;
        B0::Real = 1.0e-9,
        n0::Real = 5.0e6,
        m_e::Real = _ME_SI,
        m_i::Real = _MP_SI,
        q_e::Real = _E_SI,
        c::Real = _C_SI,
        mu0::Real = _MU0_SI,
        wpe_wce::Union{Nothing, Real} = nothing,
        mass_ratio::Union{Nothing, Real} = nothing,
    )
    n0_f = Float64(n0)
    me_f = Float64(m_e)
    mi_f = mass_ratio === nothing ? Float64(m_i) : Float64(mass_ratio) * me_f
    qe_f = abs(Float64(q_e))
    c_f = Float64(c)
    mu0_f = Float64(mu0)
    (n0_f > 0 && me_f > 0 && mi_f > 0 && qe_f > 0 && c_f > 0 && mu0_f > 0) ||
        throw(ArgumentError("HermiteUnits: physical reference parameters must be positive"))
    omega_pe = qe_f * c_f * sqrt(mu0_f * n0_f / me_f)
    if wpe_wce === nothing
        B0_f = Float64(B0)
        B0_f > 0 || throw(ArgumentError("HermiteUnits: B0 must be positive"))
        omega_ce = qe_f * B0_f / me_f
        om = omega_pe / omega_ce
    else
        om = Float64(wpe_wce)
        om > 0 || throw(ArgumentError("HermiteUnits: wpe_wce must be positive"))
        B0_f = sqrt(mu0_f * n0_f * me_f) * c_f / om
    end
    L0 = c_f / omega_pe
    T0 = inv(omega_pe)
    U0 = c_f
    rho0 = n0_f * me_f
    P0 = rho0 * c_f * c_f
    E0 = c_f * B0_f
    J0 = qe_f * n0_f * c_f
    return HermiteUnits(
        L0, T0, U0, n0_f, me_f, mi_f, qe_f,
        rho0, P0, B0_f, E0, J0, om, mi_f / me_f,
    )
end

# ------------------------------------------------------------------------------
# MhdUnits & PlanetaryMhdUnits (BATSRUS / FLX normalization: mu0 = 1)
# ------------------------------------------------------------------------------

"""
    MhdUnits(; L0=_RE_SI, rho0=1e6*_MP_SI, U0=1e5)

Physical MHD unit system following BATS-R-US / FLX normalization (`mu0 = 1` in code units).
Accepts either SI `Real` scalars or `Unitful.Quantity` inputs (when `Unitful` is loaded).
"""
struct MhdUnits <: AbstractPlasmaUnits
    L0::Float64
    U0::Float64
    T0::Float64
    rho0::Float64
    n0::Float64
    P0::Float64
    B0::Float64
    E0::Float64
    J0::Float64
    c_no::Float64
end

# Hooks extended by LingXiaoBaseUnitfulExt
@noinline function _throw_strip_error(x, kind::Symbol)
    throw(ArgumentError("Expected Real or Unitful.Quantity for $kind (load Unitful to pass quantities), got $(typeof(x))"))
end

@inline _strip_si_loose(x::Real, ::Symbol)::Float64 = Float64(x)
@inline _strip_si_loose(::Type{T}, x::Real, ::Symbol) where {T <: AbstractFloat} = T(x)
@inline _strip_si_loose(x, kind::Symbol)::Float64 = _throw_strip_error(x, kind)
@inline _strip_si_loose(::Type{T}, x, kind::Symbol) where {T <: AbstractFloat} = T(_throw_strip_error(x, kind))

function MhdUnits(;
        L0 = _RE_SI,
        rho0 = 1.0e6 * _MP_SI,
        U0 = 1.0e5,
    )
    l0 = _strip_si_loose(L0, :length)
    r0 = _strip_si_loose(rho0, :density)
    u0 = _strip_si_loose(U0, :velocity)
    (l0 > 0 && r0 > 0 && u0 > 0) || throw(ArgumentError("MhdUnits: L0, rho0, U0 must be positive"))
    t0 = l0 / u0
    p0 = r0 * u0 * u0
    b0 = sqrt(_MU0_SI * p0)
    e0 = u0 * b0
    j0 = b0 / (_MU0_SI * l0)
    n0 = r0 / _MP_SI
    c_no = _C_SI / u0
    return MhdUnits(l0, u0, t0, r0, n0, p0, b0, e0, j0, c_no)
end

"""
    PlanetaryMhdUnits(; R_planet=_RE_SI, n_ref=1e6, U_ref=1e5)

Convenience [`MhdUnits`](@ref) constructor for planetary magnetosphere simulations.
"""
function PlanetaryMhdUnits(;
        R_planet = _RE_SI,
        n_ref = 1.0e6,
        U_ref = 1.0e5,
    )
    l0 = _strip_si_loose(R_planet, :length)
    n0 = _strip_si_loose(n_ref, :number_density)
    u0 = _strip_si_loose(U_ref, :velocity)
    return MhdUnits(; L0 = l0, rho0 = n0 * _MP_SI, U0 = u0)
end

# ------------------------------------------------------------------------------
# PhysicalUnits / PICUnits / PlanetaryUnits (FLEKS CGS-Gaussian, c = 1)
# ------------------------------------------------------------------------------

"""
    PhysicalUnits(; L, c=nothing, scaling=1.0)
    PhysicalUnits(u::MhdUnits)

FLEKS normalized CGS-Gaussian unit system (`c = 1` and proton `q/m = 1` in code units).
The keyword form requires `Unitful` quantities for dimensional inputs (`L`, and `c` when
provided). The [`MhdUnits`](@ref) form shares the length unit `u.L0` and uses the physical
speed of light, giving the PIC unit system matching an MHD solver on the same grid.
"""
struct PhysicalUnits <: AbstractPlasmaUnits
    L0::Float64
    U0::Float64
    T0::Float64
    M0::Float64
    rho0::Float64
    n0::Float64
    B0::Float64
    E0::Float64
    P0::Float64
    J0::Float64
    scaling::Float64
end

"""
    PICUnits

Alias for [`PhysicalUnits`](@ref), retained for PIC solver compatibility.
"""
const PICUnits = PhysicalUnits

function _strip_si_strict(x, kind::Symbol)::Float64
    throw(ArgumentError("expected a $kind quantity with units (e.g. via Unitful), got $(repr(x))"))
end

function PhysicalUnits(; L, c = nothing, scaling::Real = 1.0)
    L0 = _strip_si_strict(L, :length)
    U0 = c === nothing ? _C_SI : _strip_si_strict(c, :velocity)
    return _physical_units_si(L0, U0, Float64(scaling))
end

PhysicalUnits(u::MhdUnits) = _physical_units_si(u.L0, _C_SI, 1.0)

function _physical_units_si(L0::Float64, U0::Float64, S::Float64)::PhysicalUnits
    (L0 > 0 && U0 > 0) || throw(ArgumentError("PhysicalUnits: L and c must be positive"))
    S > 0 || throw(ArgumentError("PhysicalUnits: scaling must be positive"))
    T0 = L0 / U0
    mp_e_ratio = _MP_SI / _E_SI * S
    M0 = 1.0e7 * L0 * mp_e_ratio * mp_e_ratio
    rho0 = M0 / L0^3
    n0 = rho0 / _MP_SI
    B0 = sqrt(1.0e-7 * rho0) * U0
    E0 = U0 * B0
    P0 = rho0 * U0 * U0
    Lcgs = 100.0 * L0
    Ucgs = 100.0 * U0
    Mcgs = 1000.0 * M0
    Qcgs = sqrt(Mcgs * Lcgs) * Ucgs
    Jcgs = Qcgs * Ucgs / Lcgs^3
    J0 = Jcgs / (1.0e-5 * Ucgs)
    return PhysicalUnits(L0, U0, T0, M0, rho0, n0, B0, E0, P0, J0, S)
end

"""
    PlanetaryUnits(R_planet; c=nothing, scaling=1.0)

Convenience [`PhysicalUnits`](@ref) whose code length unit is `R_planet`.
"""
PlanetaryUnits(R_planet; c = nothing, scaling::Real = 1.0) =
    PhysicalUnits(; L = R_planet, c = c, scaling = scaling)

"""
    code_speed_of_light(u::AbstractPlasmaUnits)

Return the dimensionless speed of light in the code units of `u`.
"""
code_speed_of_light(::AbstractPlasmaUnits) = 1.0
code_speed_of_light(u::MhdUnits) = u.c_no
code_speed_of_light(u::HybridUnits{T}) where {T} = T(_C_SI / Float64(u.vA))

# ------------------------------------------------------------------------------
# Quantity kinds & conversion scales
# ------------------------------------------------------------------------------

"""
    QUANTITY_KINDS

Tuple of canonical physical quantity symbols supported by [`unit_scale`](@ref),
[`convert_units`](@ref), [`to_code`](@ref), and [`to_physical`](@ref).
"""
const QUANTITY_KINDS = (
    :length, :time, :velocity, :number_density, :mass_density, :magnetic_field,
    :electric_field, :pressure, :current_density, :temperature, :energy, :frequency,
    :rate_coefficient, :cross_section, :source_rate, :mass, :charge, :resistivity,
    :hyper_resistivity, :dimensionless,
)

@noinline _throw_unknown_kind(kind::Symbol) =
    throw(ArgumentError("unknown quantity kind :$kind; supported kinds: $(QUANTITY_KINDS)"))

@noinline _throw_unknown_kind_for(sys::AbstractString, kind::Symbol) =
    throw(ArgumentError("Unknown quantity kind for $sys: :$kind"))

@noinline _throw_physical_bare_error(kind::Symbol, x) =
    throw(ArgumentError("PhysicalUnits requires Unitful units for $kind inputs; got bare number $x"))

@noinline _throw_norm_to_physical_error(kind::Symbol) =
    throw(ArgumentError("NormalizedUnits has no physical scale; cannot convert $kind back to physical units"))

Base.@constprop :aggressive @inline function _canonical_kind(kind::Symbol)::Symbol
    kind === :density && return :mass_density
    kind === :magnetic && return :magnetic_field
    kind === :B && return :magnetic_field
    kind === :electric && return :electric_field
    kind === :E && return :electric_field
    kind === :current && return :current_density
    return kind
end

Base.@constprop :aggressive @inline function _si2no(us::PhysicalUnits, kind::Symbol)::Float64
    k = _canonical_kind(kind)
    k === :length && return 1.0 / us.L0
    k === :time && return 1.0 / us.T0
    k === :velocity && return 1.0 / us.U0
    k === :number_density && return 1.0 / us.n0
    k === :mass_density && return 1.0 / us.rho0
    k === :magnetic_field && return 1.0 / us.B0
    k === :electric_field && return 1.0 / us.E0
    k === :pressure && return 1.0 / us.P0
    k === :current_density && return 1.0 / us.J0
    k === :temperature && return _KB_SI / (_MP_SI * us.U0^2)
    k === :energy && return 1.0 / (_MP_SI * us.U0^2)
    k === :frequency && return us.T0
    k === :rate_coefficient && return us.n0 * us.T0
    k === :cross_section && return us.n0 * us.L0
    k === :source_rate && return us.T0 / us.n0
    k === :mass && return 1.0 / _MP_SI
    k === :charge && return 1.0 / _E_SI
    k === :resistivity && return us.J0 / us.E0
    k === :hyper_resistivity && return us.J0 / (us.E0 * us.L0^2)
    k === :dimensionless && return 1.0
    _throw_unknown_kind(kind)
end

Base.@constprop :aggressive @inline function _unit_scale(u::MhdUnits, kind::Symbol)::Float64
    k = _canonical_kind(kind)
    k === :length && return u.L0
    k === :velocity && return u.U0
    k === :time && return u.T0
    k === :mass_density && return u.rho0
    k === :number_density && return u.n0
    k === :pressure && return u.P0
    k === :magnetic_field && return u.B0
    k === :electric_field && return u.E0
    k === :current_density && return u.J0
    k === :temperature && return (_MP_SI * u.U0^2) / _KB_SI
    k === :energy && return _MP_SI * u.U0^2
    k === :frequency && return inv(u.T0)
    k === :rate_coefficient && return inv(u.n0 * u.T0)
    k === :cross_section && return inv(u.n0 * u.L0)
    k === :source_rate && return u.n0 / u.T0
    k === :mass && return _MP_SI
    k === :charge && return _E_SI
    k === :resistivity && return u.E0 / u.J0
    k === :hyper_resistivity && return (u.E0 * u.L0^2) / u.J0
    k === :dimensionless && return 1.0
    _throw_unknown_kind_for("MhdUnits", kind)
end

Base.@constprop :aggressive @inline function _unit_scale(u::HybridUnits, kind::Symbol)
    k = _canonical_kind(kind)
    k === :length && return u.di
    k === :velocity && return u.vA
    k === :time && return inv(u.Omega_ci)
    k === :frequency && return u.Omega_ci
    k === :number_density && return u.n0
    k === :mass_density && return u.n0 * u.m_i
    k === :magnetic_field && return u.B0
    k === :electric_field && return u.E0
    k === :current_density && return u.J0
    k === :pressure && return u.P0
    k === :temperature && return (u.m_i * u.vA^2) / _KB_SI
    k === :energy && return u.m_i * u.vA^2
    k === :rate_coefficient && return u.Omega_ci / u.n0
    k === :cross_section && return inv(u.n0 * u.di)
    k === :source_rate && return u.n0 * u.Omega_ci
    k === :mass && return u.m_i
    k === :charge && return u.q_i
    k === :resistivity && return u.E0 / u.J0
    k === :hyper_resistivity && return (u.E0 * u.di^2) / u.J0
    k === :dimensionless && return one(u.B0)
    _throw_unknown_kind_for("HybridUnits", kind)
end

Base.@constprop :aggressive @inline function _unit_scale(u::HermiteUnits, kind::Symbol)::Float64
    k = _canonical_kind(kind)
    k === :length && return u.L0
    k === :velocity && return u.U0
    k === :time && return u.T0
    k === :frequency && return inv(u.T0)
    k === :number_density && return u.n0
    k === :mass_density && return u.rho0
    k === :pressure && return u.P0
    k === :magnetic_field && return u.B0
    k === :electric_field && return u.E0
    k === :current_density && return u.J0
    k === :temperature && return (u.m_e * u.U0^2) / _KB_SI
    k === :energy && return u.m_e * u.U0^2
    k === :rate_coefficient && return inv(u.n0 * u.T0)
    k === :cross_section && return inv(u.n0 * u.L0)
    k === :source_rate && return u.n0 / u.T0
    k === :mass && return u.m_e
    k === :charge && return u.q_e
    k === :resistivity && return u.E0 / u.J0
    k === :hyper_resistivity && return (u.E0 * u.L0^2) / u.J0
    k === :dimensionless && return 1.0
    _throw_unknown_kind_for("HermiteUnits", kind)
end

"""
    unit_scale(u::AbstractPlasmaUnits, kind::Symbol) -> Float64

Return the physical SI scale corresponding to one code unit of quantity `kind` under `u`.
Throws `ArgumentError` for [`NormalizedUnits`](@ref).
"""
Base.@constprop :aggressive @inline function unit_scale(u::PhysicalUnits, kind::Symbol)::Float64
    return inv(_si2no(u, kind))
end

Base.@constprop :aggressive @inline function unit_scale(u::Union{MhdUnits, HybridUnits, HermiteUnits}, kind::Symbol)::Float64
    return Float64(_unit_scale(u, kind))
end

@inline function unit_scale(::NormalizedUnits, kind::Symbol)::Float64
    throw(ArgumentError("NormalizedUnits has no physical scale for :$kind"))
end

"""
    convert_units(val::Real, from::AbstractPlasmaUnits, to::AbstractPlasmaUnits, kind::Symbol) -> Float64

Convert scalar `val` of quantity `kind` from unit system `from` directly into unit system `to`.
"""
@inline function convert_units(
        val::Real,
        from::AbstractPlasmaUnits,
        to::AbstractPlasmaUnits,
        kind::Symbol,
    )::Float64
    from === to && return Float64(val)
    return Float64(val) * (unit_scale(from, kind) / unit_scale(to, kind))
end

"""
    IonSpecies{FT<:AbstractFloat} <: AbstractPlasmaSpecies

Minimal species metadata shared across solvers (`name`, `mass`, `charge`, and
`density_fraction`).
"""
struct IonSpecies{FT <: AbstractFloat} <: AbstractPlasmaSpecies
    name::String
    mass::FT
    charge::FT
    density_fraction::FT
end

function IonSpecies(;
        name::AbstractString = "H+",
        mass::Real = 1.0,
        charge::Real = 1.0,
        density_fraction::Real = 1.0,
    )
    FT = promote_type(typeof(float(mass)), typeof(float(charge)), typeof(float(density_fraction)))
    return IonSpecies{FT}(String(name), FT(mass), FT(charge), FT(density_fraction))
end

"""
    si2no_factors(us::PhysicalUnits)

Return a `NamedTuple` of SI-to-code conversion multipliers (`Si2NoL`, `Si2NoV`,
`Si2NoRho`, `Si2NoB`, `Si2NoE`, `Si2NoP`, `Si2NoJ`, `Si2NoT`, `Si2NoN`) for `us`.
"""
function si2no_factors(us::PhysicalUnits)
    return (
        Si2NoL = _si2no(us, :length), Si2NoV = _si2no(us, :velocity),
        Si2NoRho = _si2no(us, :mass_density), Si2NoB = _si2no(us, :magnetic_field),
        Si2NoE = _si2no(us, :electric_field), Si2NoP = _si2no(us, :pressure),
        Si2NoJ = _si2no(us, :current_density), Si2NoT = _si2no(us, :time),
        Si2NoN = _si2no(us, :number_density),
    )
end

Base.show(io::IO, us::PhysicalUnits) = print(
    io,
    "PhysicalUnits(L0=", us.L0, " m, U0=", us.U0, " m/s, n0=", us.n0, " m^-3, B0=", us.B0,
    " T, scaling=", us.scaling, ")"
)

"""
    to_code(u::AbstractPlasmaUnits, kind::Symbol, x)
    to_code(u::AbstractPlasmaUnits, val, kind::Symbol)

Convert a physical scalar/quantity/tuple/vector `x` into normalized code units.
"""
function to_code end

Base.@constprop :aggressive @inline function to_code(u::AbstractPlasmaUnits, kind::Symbol, x::Tuple)
    return ntuple(i -> @inbounds(to_code(u, kind, x[i])), Val(length(x)))
end
Base.@constprop :aggressive @inline function to_code(u::AbstractPlasmaUnits, kind::Symbol, x::StaticVector{N}) where {N}
    return SVector{N}(ntuple(i -> @inbounds(to_code(u, kind, x[i])), Val(N)))
end
to_code(u::AbstractPlasmaUnits, kind::Symbol, x::AbstractVector) = Tuple(to_code(u, kind, v) for v in x)
@inline to_code(::AbstractPlasmaUnits, ::Symbol, ::Nothing) = nothing

Base.@constprop :aggressive @inline function to_code(us::PhysicalUnits, kind::Symbol, x::Real)::Float64
    k = _canonical_kind(kind)
    k === :dimensionless && return Float64(x)
    k in QUANTITY_KINDS || _throw_unknown_kind(kind)
    iszero(x) && return 0.0
    _throw_physical_bare_error(kind, x)
end

Base.@constprop :aggressive @inline function to_code(::NormalizedUnits, kind::Symbol, x::Real)::Float64
    k = _canonical_kind(kind)
    k === :dimensionless || k in QUANTITY_KINDS || _throw_unknown_kind(kind)
    return Float64(x)
end

Base.@constprop :aggressive @inline to_code(nu::NormalizedUnits, val::Real, kind::Symbol)::Float64 = to_code(nu, kind, val)
Base.@constprop :aggressive @inline to_code(u::MhdUnits, val::Real, kind::Symbol)::Float64 = Float64(val) / _unit_scale(u, kind)
Base.@constprop :aggressive @inline to_code(u::MhdUnits, kind::Symbol, val::Real)::Float64 = Float64(val) / _unit_scale(u, kind)
Base.@constprop :aggressive @inline to_code(u::HybridUnits{T}, val::Real, kind::Symbol) where {T} = T(val) / _unit_scale(u, kind)
Base.@constprop :aggressive @inline to_code(u::HybridUnits{T}, kind::Symbol, val::Real) where {T} = T(val) / _unit_scale(u, kind)
Base.@constprop :aggressive @inline to_code(u::HermiteUnits, val::Real, kind::Symbol)::Float64 = Float64(val) / _unit_scale(u, kind)
Base.@constprop :aggressive @inline to_code(u::HermiteUnits, kind::Symbol, val::Real)::Float64 = Float64(val) / _unit_scale(u, kind)

"""
    to_physical(u::AbstractPlasmaUnits, kind::Symbol, x[, unit])
    to_physical(u::AbstractPlasmaUnits, val::Real, kind::Symbol)

Convert a normalized code-unit value back to physical/SI units.
For `PhysicalUnits`, returns a `Unitful.Quantity` (requires `Unitful` loaded).
"""
function to_physical end

function _to_physical_unitful(args...)
    error("Unitful must be loaded (`using Unitful`) to convert PhysicalUnits code values to physical quantities.")
end

Base.@constprop :aggressive @inline to_physical(us::PhysicalUnits, kind::Symbol, x::Real) = _to_physical_unitful(us, kind, x)
Base.@constprop :aggressive @inline to_physical(us::PhysicalUnits, kind::Symbol, x::Real, unit) = _to_physical_unitful(us, kind, x, unit)

@inline to_physical(::NormalizedUnits, kind::Symbol, x::Real) = _throw_norm_to_physical_error(kind)
@inline to_physical(::NormalizedUnits, kind::Symbol, x::Real, unit) = _throw_norm_to_physical_error(kind)

@inline to_physical(nu::NormalizedUnits, val::Real, kind::Symbol) = to_physical(nu, kind, val)
Base.@constprop :aggressive @inline to_physical(u::MhdUnits, val::Real, kind::Symbol)::Float64 = Float64(val) * _unit_scale(u, kind)
Base.@constprop :aggressive @inline to_physical(u::MhdUnits, kind::Symbol, val::Real)::Float64 = Float64(val) * _unit_scale(u, kind)
Base.@constprop :aggressive @inline to_physical(u::HybridUnits{T}, val::Real, kind::Symbol) where {T} = T(val) * _unit_scale(u, kind)
Base.@constprop :aggressive @inline to_physical(u::HybridUnits{T}, kind::Symbol, val::Real) where {T} = T(val) * _unit_scale(u, kind)
Base.@constprop :aggressive @inline to_physical(u::HermiteUnits, val::Real, kind::Symbol)::Float64 = Float64(val) * _unit_scale(u, kind)
Base.@constprop :aggressive @inline to_physical(u::HermiteUnits, kind::Symbol, val::Real)::Float64 = Float64(val) * _unit_scale(u, kind)
