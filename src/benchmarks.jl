# ==============================================================================
# Canonical Cross-Model Benchmark Specs, Model Tiers, Unit Translators & Geometry
# ==============================================================================

"""
    AbstractModelTier

Abstract supertype for plasma PDE hierarchy descriptors used to express
theory-appropriate expectations across fluid, hybrid, and full-kinetic solvers.
"""
abstract type AbstractModelTier end

"""Single-fluid ideal (or resistive) compressible MHD without Hall or kinetic effects."""
struct IdealMHDTier <: AbstractModelTier end

"""Hall MHD (with optional separate electron pressure or multi-ion species)."""
struct HallMHDTier <: AbstractModelTier end

"""Anisotropic pressure MHD (CGL / double-adiabatic)."""
struct AnisoMHDTier <: AbstractModelTier end

"""Two-fluid 5-moment isotropic Maxwell solver."""
struct MultiFluid5MTier <: AbstractModelTier end

"""Two-fluid 6-moment gyrotropic anisotropic Maxwell solver."""
struct MultiFluid6MTier <: AbstractModelTier end

"""Two-fluid 10-moment full pressure-tensor Maxwell solver."""
struct MultiFluid10MTier <: AbstractModelTier end

"""Kinetic ions coupled to massless fluid electrons (Hall Ohm's law)."""
struct HybridKineticTier <: AbstractModelTier end

"""Full-kinetic ions and electrons coupled to Maxwell's equations."""
struct FullKineticTier <: AbstractModelTier end

"""Embedded multi-solver coupled configuration."""
struct CoupledTier <: AbstractModelTier end

"""
    ModelCapabilities

Boolean capability flags describing which physical effects a model tier resolves.
"""
Base.@kwdef struct ModelCapabilities
    has_hall::Bool = false
    has_charge_separation::Bool = false
    has_ion_kinetics::Bool = false
    has_electron_kinetics::Bool = false
    has_pressure_anisotropy::Bool = false
    has_displacement_current::Bool = false
    is_compressible::Bool = true
end

"""
    model_capabilities(tier::AbstractModelTier) -> ModelCapabilities

Return the physical capability flags associated with `tier`.
"""
model_capabilities(::IdealMHDTier) = ModelCapabilities()
model_capabilities(::HallMHDTier) = ModelCapabilities(; has_hall = true)
model_capabilities(::AnisoMHDTier) = ModelCapabilities(; has_pressure_anisotropy = true)
model_capabilities(::MultiFluid5MTier) = ModelCapabilities(;
    has_hall = true, has_charge_separation = true, has_displacement_current = true,
)
model_capabilities(::MultiFluid6MTier) = ModelCapabilities(;
    has_hall = true, has_charge_separation = true,
    has_pressure_anisotropy = true, has_displacement_current = true,
)
model_capabilities(::MultiFluid10MTier) = ModelCapabilities(;
    has_hall = true, has_charge_separation = true,
    has_pressure_anisotropy = true, has_displacement_current = true,
)
model_capabilities(::HybridKineticTier) = ModelCapabilities(;
    has_hall = true, has_ion_kinetics = true, has_pressure_anisotropy = true,
)
model_capabilities(::FullKineticTier) = ModelCapabilities(;
    has_hall = true, has_charge_separation = true,
    has_ion_kinetics = true, has_electron_kinetics = true,
    has_pressure_anisotropy = true, has_displacement_current = true,
)
model_capabilities(::CoupledTier) = ModelCapabilities(;
    has_hall = true, has_ion_kinetics = true, has_pressure_anisotropy = true,
)

const _TIER_MAP = Dict{Symbol, AbstractModelTier}(
    :IdealMHDTier => IdealMHDTier(),
    :HallMHDTier => HallMHDTier(),
    :AnisoMHDTier => AnisoMHDTier(),
    :MultiFluid5MTier => MultiFluid5MTier(),
    :MultiFluid6MTier => MultiFluid6MTier(),
    :MultiFluid10MTier => MultiFluid10MTier(),
    :HybridKineticTier => HybridKineticTier(),
    :FullKineticTier => FullKineticTier(),
    :CoupledTier => CoupledTier(),
)

"""
    tier_from_symbol(s::Symbol) -> AbstractModelTier

Convert a tier symbol (e.g. `:HallMHDTier`) to its singleton `AbstractModelTier`.
"""
function tier_from_symbol(s::Symbol)::AbstractModelTier
    haskey(_TIER_MAP, s) || throw(ArgumentError("Unknown model tier :$s; valid tiers: $(collect(keys(_TIER_MAP)))"))
    return _TIER_MAP[s]
end

"""
    tier_symbol(tier::AbstractModelTier) -> Symbol

Return the canonical `Symbol` name for `tier`.
"""
tier_symbol(::IdealMHDTier) = :IdealMHDTier
tier_symbol(::HallMHDTier) = :HallMHDTier
tier_symbol(::AnisoMHDTier) = :AnisoMHDTier
tier_symbol(::MultiFluid5MTier) = :MultiFluid5MTier
tier_symbol(::MultiFluid6MTier) = :MultiFluid6MTier
tier_symbol(::MultiFluid10MTier) = :MultiFluid10MTier
tier_symbol(::HybridKineticTier) = :HybridKineticTier
tier_symbol(::FullKineticTier) = :FullKineticTier
tier_symbol(::CoupledTier) = :CoupledTier

# ------------------------------------------------------------------------------
# Canonical Phase 1 Benchmark Specifications (in d_i, Omega_ci^-1, v_A, B0, n0)
# ------------------------------------------------------------------------------

"""
    AbstractBenchmarkSpec <: AbstractPlasmaProblem

Abstract supertype for canonical cross-model benchmark problem specifications
parameterized in Alfvénic / ion-inertial units (`d_i = 1`, `Omega_ci = 1`,
`v_A = 1`, `B0 = 1`, `n0 = 1`).
"""
abstract type AbstractBenchmarkSpec <: AbstractPlasmaProblem end

function _validate_profile(profile::Symbol)
    profile in (:smoke, :physics) ||
        throw(ArgumentError("profile must be :smoke or :physics, got :$profile"))
    return profile
end

"""
    CircularAlfvenSpec(; profile=:physics, ...)

1D3V circularly polarized Alfvén wave in the MHD limit (`k * d_i = 0.1`).
"""
struct CircularAlfvenSpec <: AbstractBenchmarkSpec
    profile::Symbol
    k_di::Float64
    amp::Float64
    beta_i::Float64
    beta_e::Float64
    handedness::Int
    gamma::Float64
    mi_me::Float64
    va_over_c::Float64
    t_end_wci::Float64
end

function CircularAlfvenSpec(;
        profile::Symbol = :physics,
        k_di::Real = 0.1,
        amp::Real = 0.05,
        beta_i::Real = 0.5,
        beta_e::Real = 0.5,
        handedness::Integer = 1,
        gamma::Real = 5.0 / 3.0,
        mi_me::Real = 25.0,
        va_over_c::Real = 0.06,
        t_end_wci::Union{Nothing, Real} = nothing,
    )
    prof = _validate_profile(profile)
    tend = t_end_wci === nothing ? (prof === :smoke ? 20.0 : 2π / Float64(k_di)) : Float64(t_end_wci)
    return CircularAlfvenSpec(
        prof, Float64(k_di), Float64(amp), Float64(beta_i), Float64(beta_e),
        Int(handedness) >= 0 ? 1 : -1, Float64(gamma), Float64(mi_me), Float64(va_over_c), tend,
    )
end

"""
    WhistlerWaveSpec(; profile=:physics, ...)

1D3V parallel dispersive electromagnetic wave (`k * d_i = 1.0`, right- or left-handed).
"""
struct WhistlerWaveSpec <: AbstractBenchmarkSpec
    profile::Symbol
    k_di::Float64
    amp::Float64
    handedness::Int
    beta_i::Float64
    beta_e::Float64
    gamma::Float64
    mi_me::Float64
    va_over_c::Float64
    t_end_wci::Float64
end

function WhistlerWaveSpec(;
        profile::Symbol = :physics,
        k_di::Real = 1.0,
        amp::Real = 0.02,
        handedness::Integer = 1,
        beta_i::Real = 0.25,
        beta_e::Real = 0.25,
        gamma::Real = 5.0 / 3.0,
        mi_me::Real = 25.0,
        va_over_c::Real = 0.06,
        t_end_wci::Union{Nothing, Real} = nothing,
    )
    prof = _validate_profile(profile)
    tend = t_end_wci === nothing ? (prof === :smoke ? 4.0 : 12.0) : Float64(t_end_wci)
    return WhistlerWaveSpec(
        prof, Float64(k_di), Float64(amp), Int(handedness) >= 0 ? 1 : -1,
        Float64(beta_i), Float64(beta_e), Float64(gamma), Float64(mi_me), Float64(va_over_c), tend,
    )
end

"""
    IawLandauSpec(; profile=:physics, ...)

1D unmagnetized standing ion-acoustic wave (`k * d_i = 2π/16`, `Te/Ti = 3`).
"""
struct IawLandauSpec <: AbstractBenchmarkSpec
    profile::Symbol
    k_di::Float64
    amp::Float64
    Te_over_Ti::Float64
    beta_i::Float64
    electron_gamma::Float64
    standing::Bool
    mi_me::Float64
    va_over_c::Float64
    t_end_wci::Float64
end

function IawLandauSpec(;
        profile::Symbol = :physics,
        k_di::Real = 2π / 16.0,
        amp::Real = 0.02,
        Te_over_Ti::Real = 3.0,
        beta_i::Real = 2.0 / 3.0,
        electron_gamma::Real = 1.0,
        standing::Bool = true,
        mi_me::Real = 25.0,
        va_over_c::Real = 0.06,
        t_end_wci::Union{Nothing, Real} = nothing,
    )
    prof = _validate_profile(profile)
    tend = t_end_wci === nothing ? (prof === :smoke ? 8.0 : 25.0) : Float64(t_end_wci)
    return IawLandauSpec(
        prof, Float64(k_di), Float64(amp), Float64(Te_over_Ti), Float64(beta_i),
        Float64(electron_gamma), standing, Float64(mi_me), Float64(va_over_c), tend,
    )
end

"""
    PcaiSpec(; profile=:physics, ...)

1D3V Proton Cyclotron Anisotropy Instability (`beta_par_i = 1.0`, `T_perp / T_par = 3.0`).
"""
struct PcaiSpec <: AbstractBenchmarkSpec
    profile::Symbol
    k_di::Float64
    amp::Float64
    beta_par_i::Float64
    anisotropy::Float64
    beta_e::Float64
    electron_gamma::Float64
    mi_me::Float64
    va_over_c::Float64
    t_end_wci::Float64
end

function PcaiSpec(;
        profile::Symbol = :physics,
        k_di::Real = 2π / 10.5,
        amp::Real = 0.01,
        beta_par_i::Real = 1.0,
        anisotropy::Real = 3.0,
        beta_e::Real = 0.1,
        electron_gamma::Real = 5.0 / 3.0,
        mi_me::Real = 25.0,
        va_over_c::Real = 0.06,
        t_end_wci::Union{Nothing, Real} = nothing,
    )
    prof = _validate_profile(profile)
    tend = t_end_wci === nothing ? (prof === :smoke ? 15.0 : 45.0) : Float64(t_end_wci)
    return PcaiSpec(
        prof, Float64(k_di), Float64(amp), Float64(beta_par_i), Float64(anisotropy),
        Float64(beta_e), Float64(electron_gamma), Float64(mi_me), Float64(va_over_c), tend,
    )
end

"""
    BrioWuShockSpec(; profile=:physics, ...)

1D3V Brio–Wu magnetized shock tube (`L = 100 d_i` macro regime by default).
"""
struct BrioWuShockSpec <: AbstractBenchmarkSpec
    profile::Symbol
    L_di::Float64
    x0_frac::Float64
    rho_L::Float64
    p_L::Float64
    By_L::Float64
    rho_R::Float64
    p_R::Float64
    By_R::Float64
    Bx::Float64
    gamma::Float64
    Te_frac::Float64
    t_end_frac::Float64
    mi_me::Float64
    va_over_c::Float64
end

function BrioWuShockSpec(;
        profile::Symbol = :physics,
        L_di::Real = 100.0,
        x0_frac::Real = 0.5,
        rho_L::Real = 1.0,
        p_L::Real = 1.0,
        By_L::Real = 1.0,
        rho_R::Real = 0.125,
        p_R::Real = 0.1,
        By_R::Real = -1.0,
        Bx::Real = 0.75,
        gamma::Real = 2.0,
        Te_frac::Real = 0.5,
        t_end_frac::Union{Nothing, Real} = nothing,
        mi_me::Real = 25.0,
        va_over_c::Real = 0.06,
    )
    prof = _validate_profile(profile)
    tfrac = t_end_frac === nothing ? (prof === :smoke ? 0.04 : 0.10) : Float64(t_end_frac)
    return BrioWuShockSpec(
        prof, Float64(L_di), Float64(x0_frac),
        Float64(rho_L), Float64(p_L), Float64(By_L),
        Float64(rho_R), Float64(p_R), Float64(By_R),
        Float64(Bx), Float64(gamma), Float64(Te_frac), tfrac,
        Float64(mi_me), Float64(va_over_c),
    )
end

"""
    GemReconnectionSpec(; profile=:physics, ...)

2D3V GEM Challenge Harris current-sheet magnetic reconnection (`25.6 x 12.8 d_i`).
"""
struct GemReconnectionSpec <: AbstractBenchmarkSpec
    profile::Symbol
    Lx_di::Float64
    Ly_di::Float64
    lambda_di::Float64
    B0::Float64
    n0::Float64
    nb::Float64
    Ti_over_Te::Float64
    psi0::Float64
    gamma::Float64
    mi_me::Float64
    va_over_c::Float64
    t_end_wci::Float64
end

function GemReconnectionSpec(;
        profile::Symbol = :physics,
        Lx_di::Real = 25.6,
        Ly_di::Real = 12.8,
        lambda_di::Real = 0.5,
        B0::Real = 1.0,
        n0::Real = 1.0,
        nb::Real = 0.2,
        Ti_over_Te::Real = 5.0,
        psi0::Real = 0.1,
        gamma::Real = 5.0 / 3.0,
        mi_me::Real = 25.0,
        va_over_c::Real = 0.06,
        t_end_wci::Union{Nothing, Real} = nothing,
    )
    prof = _validate_profile(profile)
    tend = t_end_wci === nothing ? (prof === :smoke ? 4.0 : 25.0) : Float64(t_end_wci)
    return GemReconnectionSpec(
        prof, Float64(Lx_di), Float64(Ly_di), Float64(lambda_di),
        Float64(B0), Float64(n0), Float64(nb), Float64(Ti_over_Te),
        Float64(psi0), Float64(gamma), Float64(mi_me), Float64(va_over_c), tend,
    )
end

"""
    ScaledMagnetosphere2DSpec(; profile=:physics, ...)

Canonical 2D3V scaled global planetary magnetosphere (`[-36, 44] x [-32, 32] d_i`).
"""
struct ScaledMagnetosphere2DSpec <: AbstractBenchmarkSpec
    profile::Symbol
    imf_sign::Float64
    va_over_c::Float64
    mi_me::Float64
    beta_i::Float64
    beta_e::Float64
    u_sw::Float64
    R_mp_di::Float64
    R_body_di::Float64
    R_collar_di::Float64
    m_dip::Float64
    r_shield_1::Float64
    r_shield_2::Float64
    tanh_width::Float64
    x_lo_di::Float64
    x_hi_di::Float64
    y_half_di::Float64
    rho_body_frac::Float64
    t_body_frac::Float64
    t_end_wci::Float64
end

function ScaledMagnetosphere2DSpec(;
        profile::Symbol = :physics,
        imf_sign::Real = -1.0,
        va_over_c::Real = 0.06,
        mi_me::Real = 25.0,
        beta_i::Real = 0.25,
        beta_e::Real = 0.75,
        u_sw::Real = 3.5,
        R_mp_di::Real = 10.0,
        R_body_di::Union{Nothing, Real} = nothing,
        R_collar_di::Union{Nothing, Real} = nothing,
        m_dip::Union{Nothing, Real} = nothing,
        r_shield_1::Union{Nothing, Real} = nothing,
        r_shield_2::Union{Nothing, Real} = nothing,
        tanh_width::Union{Nothing, Real} = nothing,
        x_lo_di::Union{Nothing, Real} = nothing,
        x_hi_di::Union{Nothing, Real} = nothing,
        y_half_di::Union{Nothing, Real} = nothing,
        rho_body_frac::Real = 0.35,
        t_body_frac::Real = 0.5,
        t_end_wci::Union{Nothing, Real} = nothing,
    )
    prof = _validate_profile(profile)
    rmp = Float64(R_mp_di)
    scale = rmp / 10.0
    tend = t_end_wci === nothing ? (prof === :smoke ? 1.44 : 11.52) : Float64(t_end_wci)
    return ScaledMagnetosphere2DSpec(
        prof,
        Float64(imf_sign),
        Float64(va_over_c),
        Float64(mi_me),
        Float64(beta_i),
        Float64(beta_e),
        Float64(u_sw),
        rmp,
        R_body_di === nothing ? 3.2 * scale : Float64(R_body_di),
        R_collar_di === nothing ? 5.6 * scale : Float64(R_collar_di),
        m_dip === nothing ? 400.0 * scale * scale : Float64(m_dip),
        r_shield_1 === nothing ? 6.5 * scale : Float64(r_shield_1),
        r_shield_2 === nothing ? 17.5 * scale : Float64(r_shield_2),
        tanh_width === nothing ? 1.5 * scale : Float64(tanh_width),
        x_lo_di === nothing ? -36.0 * scale : Float64(x_lo_di),
        x_hi_di === nothing ? 44.0 * scale : Float64(x_hi_di),
        y_half_di === nothing ? 32.0 * scale : Float64(y_half_di),
        Float64(rho_body_frac),
        Float64(t_body_frac),
        tend,
    )
end

"""
    spec_case_id(spec::AbstractBenchmarkSpec) -> Symbol

Return the canonical `Symbol` identifier for `spec`.
"""
spec_case_id(::CircularAlfvenSpec) = :alfven_mhd_1d
spec_case_id(::WhistlerWaveSpec) = :whistler_dispersive_1d
spec_case_id(::IawLandauSpec) = :iaw_landau_1d
spec_case_id(::PcaiSpec) = :pcai_1d
spec_case_id(::BrioWuShockSpec) = :brio_wu_1d
spec_case_id(::GemReconnectionSpec) = :gem_reconnection_2d
spec_case_id(::ScaledMagnetosphere2DSpec) = :magnetosphere_2d

# ------------------------------------------------------------------------------
# Canonical Phase 2 Benchmark Specifications
# ------------------------------------------------------------------------------

"""
    OrszagTang2DSpec(; profile=:physics, ...)

2D3V compressible / Hall / kinetic Orszag–Tang vortex turbulence benchmark
in canonical ion-inertial / Alfvén units (`L_di = 10`, matching Koshkarov et al.
2020 Sec. 8.4 `L = 50 d_e` at `mi/me = 25`).
"""
struct OrszagTang2DSpec <: AbstractBenchmarkSpec
    profile::Symbol
    L_di::Float64
    B_guide::Float64
    dB::Float64
    du::Float64
    beta_i::Float64
    beta_e::Float64
    gamma::Float64
    mi_me::Float64
    va_over_c::Float64
    t_end_wci::Float64
end

function OrszagTang2DSpec(;
        profile::Symbol = :physics,
        L_di::Real = 10.0,
        B_guide::Real = 1.0,
        dB::Real = 0.2,
        du::Real = 0.2,
        beta_i::Real = 0.25,
        beta_e::Real = 0.25,
        gamma::Real = 5.0 / 3.0,
        mi_me::Real = 25.0,
        va_over_c::Real = 0.1,
        t_end_wci::Union{Nothing, Real} = nothing,
    )
    prof = _validate_profile(profile)
    tend = t_end_wci === nothing ? (prof === :smoke ? 2.5 : 10.0) : Float64(t_end_wci)
    return OrszagTang2DSpec(
        prof, Float64(L_di), Float64(B_guide), Float64(dB), Float64(du),
        Float64(beta_i), Float64(beta_e), Float64(gamma), Float64(mi_me),
        Float64(va_over_c), tend,
    )
end

"""
    LandauDamping1DSpec(; profile=:physics, ...)

1D1V unmagnetized electrostatic Langmuir wave Landau damping benchmark in electron
plasma units (`lambda_D = 1`, `omega_pe = 1`, `v_th_e = 1`, `n0 = 1`).
"""
struct LandauDamping1DSpec <: AbstractBenchmarkSpec
    profile::Symbol
    k_ld::Float64
    amp::Float64
    vth_over_c::Float64
    mi_me::Float64
    t_end_wpe::Float64
end

function LandauDamping1DSpec(;
        profile::Symbol = :physics,
        k_ld::Real = 0.5,
        amp::Real = 0.05,
        vth_over_c::Real = 0.05,
        mi_me::Real = 1836.0,
        t_end_wpe::Union{Nothing, Real} = nothing,
    )
    prof = _validate_profile(profile)
    tend = t_end_wpe === nothing ? (prof === :smoke ? 8.0 : 14.0) : Float64(t_end_wpe)
    return LandauDamping1DSpec(
        prof, Float64(k_ld), Float64(amp), Float64(vth_over_c), Float64(mi_me), tend,
    )
end

"""
    TwoStream1DSpec(; profile=:physics, ...)

1D1V symmetric counter-streaming electron beam (two-stream) instability in
electron plasma units (`omega_pe = 1`, `n0 = 1`, beams at `±v0` with thermal spread `vth`).
"""
struct TwoStream1DSpec <: AbstractBenchmarkSpec
    profile::Symbol
    k_norm::Float64
    v0::Float64
    vth::Float64
    amp::Float64
    v0_over_c::Float64
    mi_me::Float64
    t_end_wpe::Float64
end

function TwoStream1DSpec(;
        profile::Symbol = :physics,
        k_norm::Real = 0.5,
        v0::Real = 1.3,
        vth::Real = 0.35,
        amp::Real = 0.05,
        v0_over_c::Real = 0.1,
        mi_me::Real = 1836.0,
        t_end_wpe::Union{Nothing, Real} = nothing,
    )
    prof = _validate_profile(profile)
    tend = t_end_wpe === nothing ? (prof === :smoke ? 10.0 : 15.0) : Float64(t_end_wpe)
    return TwoStream1DSpec(
        prof, Float64(k_norm), Float64(v0), Float64(vth), Float64(amp),
        Float64(v0_over_c), Float64(mi_me), tend,
    )
end

"""
    LunarWake2DSpec(; profile=:physics, ...)

2D supersonic solar wind flow past an unmagnetized absorbing obstacle (lunar wake)
in canonical Alfvén / ion-inertial units (`d_i = 1`, `v_A = 1`, `n0 = 1`).
"""
struct LunarWake2DSpec <: AbstractBenchmarkSpec
    profile::Symbol
    x_lo_di::Float64
    x_hi_di::Float64
    y_half_di::Float64
    x_body_di::Float64
    y_body_di::Float64
    R_body_di::Float64
    u_sw::Float64
    B_imf_x::Float64
    B_imf_y::Float64
    B_imf_z::Float64
    beta_i::Float64
    beta_e::Float64
    gamma::Float64
    mi_me::Float64
    va_over_c::Float64
    rho_body_frac::Float64
    t_end_wci::Float64
end

function LunarWake2DSpec(;
        profile::Symbol = :physics,
        x_lo_di::Real = -4.0,
        x_hi_di::Real = 8.0,
        y_half_di::Real = 4.0,
        x_body_di::Real = 0.0,
        y_body_di::Real = 0.0,
        R_body_di::Real = 1.0,
        u_sw::Real = 3.0,
        B_imf_x::Real = 0.0,
        B_imf_y::Real = 1.0,
        B_imf_z::Real = 0.0,
        beta_i::Real = 0.5,
        beta_e::Real = 0.5,
        gamma::Real = 5.0 / 3.0,
        mi_me::Real = 25.0,
        va_over_c::Real = 0.06,
        rho_body_frac::Real = 0.05,
        t_end_wci::Union{Nothing, Real} = nothing,
    )
    prof = _validate_profile(profile)
    tend = t_end_wci === nothing ? (prof === :smoke ? 1.5 : 4.0) : Float64(t_end_wci)
    return LunarWake2DSpec(
        prof, Float64(x_lo_di), Float64(x_hi_di), Float64(y_half_di),
        Float64(x_body_di), Float64(y_body_di), Float64(R_body_di),
        Float64(u_sw), Float64(B_imf_x), Float64(B_imf_y), Float64(B_imf_z),
        Float64(beta_i), Float64(beta_e), Float64(gamma),
        Float64(mi_me), Float64(va_over_c), Float64(rho_body_frac), tend,
    )
end

spec_case_id(::OrszagTang2DSpec) = :orszag_tang_2d
spec_case_id(::LandauDamping1DSpec) = :landau_damping_1d
spec_case_id(::TwoStream1DSpec) = :two_stream_1d
spec_case_id(::LunarWake2DSpec) = :lunar_wake_2d

"""
    ForceFreeReconnectionSpec(; profile=:physics, ...)

2D3V force-free current-sheet magnetic reconnection benchmark (Le et al. 2016 /
FLEKS `ForceFreeIC`) in canonical ion-inertial / Alfvén units (`d_i = 1`, `B0 = 1`,
`n0 = 1`). Total equilibrium magnetic pressure `Bx^2 + Bz^2 = B0^2 + Bg^2` is
uniform so plasma density and pressure are strictly uniform.
"""
struct ForceFreeReconnectionSpec <: AbstractBenchmarkSpec
    profile::Symbol
    Lx_di::Float64
    Ly_di::Float64
    lambda_di::Float64
    B0::Float64
    Bg::Float64
    n0::Float64
    beta_i::Float64
    beta_e::Float64
    perturb::Float64
    gamma::Float64
    electron_gamma::Float64
    mi_me::Float64
    va_over_c::Float64
    t_end_wci::Float64
end

function ForceFreeReconnectionSpec(;
        profile::Symbol = :physics,
        Lx_di::Real = 20.0,
        Ly_di::Real = 10.0,
        lambda_di::Real = 1.0,
        B0::Real = 1.0,
        Bg::Real = 0.3,
        n0::Real = 1.0,
        beta_i::Real = 0.50,
        beta_e::Real = 0.10,
        perturb::Real = 0.05,
        gamma::Real = 5.0 / 3.0,
        electron_gamma::Real = 1.0,
        mi_me::Real = 25.0,
        va_over_c::Real = 0.06,
        t_end_wci::Union{Nothing, Real} = nothing,
    )
    prof = _validate_profile(profile)
    tend = t_end_wci === nothing ? (prof === :smoke ? 4.0 : 30.0) : Float64(t_end_wci)
    return ForceFreeReconnectionSpec(
        prof, Float64(Lx_di), Float64(Ly_di), Float64(lambda_di),
        Float64(B0), Float64(Bg), Float64(n0),
        Float64(beta_i), Float64(beta_e), Float64(perturb),
        Float64(gamma), Float64(electron_gamma),
        Float64(mi_me), Float64(va_over_c), tend,
    )
end

spec_case_id(::ForceFreeReconnectionSpec) = :forcefree_reconnection_2d

"""
    benchmark_spec(case_id::Symbol; profile::Symbol = :physics, kwargs...) -> AbstractBenchmarkSpec

Construct a canonical benchmark specification by `case_id`.
"""
function benchmark_spec(case_id::Symbol; profile::Symbol = :physics, kwargs...)
    case_id === :alfven_mhd_1d && return CircularAlfvenSpec(; profile = profile, kwargs...)
    case_id === :whistler_dispersive_1d && return WhistlerWaveSpec(; profile = profile, kwargs...)
    case_id === :iaw_landau_1d && return IawLandauSpec(; profile = profile, kwargs...)
    case_id === :pcai_1d && return PcaiSpec(; profile = profile, kwargs...)
    case_id === :brio_wu_1d && return BrioWuShockSpec(; profile = profile, kwargs...)
    case_id === :gem_reconnection_2d && return GemReconnectionSpec(; profile = profile, kwargs...)
    case_id === :forcefree_reconnection_2d && return ForceFreeReconnectionSpec(; profile = profile, kwargs...)
    case_id === :magnetosphere_2d && return ScaledMagnetosphere2DSpec(; profile = profile, kwargs...)
    case_id === :orszag_tang_2d && return OrszagTang2DSpec(; profile = profile, kwargs...)
    case_id === :landau_damping_1d && return LandauDamping1DSpec(; profile = profile, kwargs...)
    case_id === :two_stream_1d && return TwoStream1DSpec(; profile = profile, kwargs...)
    case_id === :lunar_wake_2d && return LunarWake2DSpec(; profile = profile, kwargs...)
    throw(ArgumentError("Unknown benchmark case_id :$case_id"))
end

"""
    spec_to_dict(spec::AbstractBenchmarkSpec) -> Dict{String, Any}

Serialize all fields of `spec` into a string-keyed dictionary suitable for TOML.
"""
function spec_to_dict(spec::T) where {T <: AbstractBenchmarkSpec}
    d = Dict{String, Any}("case_id" => String(spec_case_id(spec)))
    for fn in fieldnames(T)
        v = getfield(spec, fn)
        d[String(fn)] = v isa Symbol ? String(v) : v
    end
    return d
end

"""
    spec_from_dict(case_id::Symbol, d::AbstractDict) -> AbstractBenchmarkSpec

Reconstruct a canonical `AbstractBenchmarkSpec` from a dictionary of overrides.
"""
function spec_from_dict(case_id::Symbol, d::AbstractDict)
    prof = haskey(d, "profile") ? Symbol(d["profile"]) : :physics
    base = benchmark_spec(case_id; profile = prof)
    T = typeof(base)
    kw = Pair{Symbol, Any}[]
    for fn in fieldnames(T)
        fn === :profile && continue
        k = String(fn)
        if haskey(d, k)
            push!(kw, fn => d[k])
        end
    end
    return benchmark_spec(case_id; profile = prof, kw...)
end

# ------------------------------------------------------------------------------
# Exact Deterministic Unit Translators Across Solver Conventions
# ------------------------------------------------------------------------------

"""
    solver_scales(convention::Symbol; mi_me=25.0, va_over_c=0.06, u_scale=1.0) -> NamedTuple

Return exact deterministic code-unit scale factors corresponding to one canonical
ion-inertial/Alfvén unit (`d_i = 1`, `Omega_ci^-1 = 1`, `v_A = 1`, `B0 = 1`, `n0 = 1`).

Supported `convention` values:
- `:fluid_mhd`, `:fluid_twofluid`, `:hybrid_vlasov`: native `(d_i, Omega_ci^-1, v_A, B0, n0)`
- `:lbm`: lattice Alfvén scaling (`U = B = u_scale`, `P = u_scale^2`, `T = 1 / u_scale`, `L = 1`)
- `:pic_gaussian`: CGS-Gaussian `c = 1`, `q_i/m_i = 1` (`n = 1/(4π)`, `B = va_over_c`, `E = va_over_c^2`)
- `:hermite`: electron skin-depth `(d_e, omega_pe^-1, c)` (`L = sqrt(mi_me)`, `T = sqrt(mi_me)/va_over_c`)
"""
function solver_scales(
        convention::Symbol;
        mi_me::Real = 25.0,
        va_over_c::Real = 0.06,
        u_scale::Real = 1.0,
    )
    mu = Float64(mi_me)
    vac = Float64(va_over_c)
    us = Float64(u_scale)
    (mu > 0 && vac > 0 && us > 0) ||
        throw(ArgumentError("mi_me, va_over_c, and u_scale must be positive"))
    sqrt_mu = sqrt(mu)
    wpe_wce = 1.0 / (sqrt_mu * vac)

    if convention in (:fluid_mhd, :fluid_twofluid, :hybrid_vlasov)
        return (
            convention = convention,
            L = 1.0,
            T = 1.0,
            U = 1.0,
            n = 1.0,
            m_i = 1.0,
            m_e = 1.0 / mu,
            q_i = 1.0,
            q_e = -1.0,
            B = 1.0,
            E = 1.0,
            P = 1.0,
            c_code = 1.0 / vac,
            mu0_code = 1.0,
            eps0_code = vac * vac,
            wpe_wce = wpe_wce,
            omega_ci_code = 1.0,
            di_code = 1.0,
            de_code = 1.0 / sqrt_mu,
            hall_di = 1.0,
        )
    elseif convention === :lbm
        return (
            convention = :lbm,
            L = 1.0,
            T = 1.0 / us,
            U = us,
            n = 1.0,
            m_i = 1.0,
            m_e = 1.0 / mu,
            q_i = 1.0,
            q_e = -1.0,
            B = us,
            E = us * us,
            P = us * us,
            c_code = us / vac,
            mu0_code = 1.0,
            eps0_code = (vac / us)^2,
            wpe_wce = wpe_wce,
            omega_ci_code = us,
            di_code = 1.0,
            de_code = 1.0 / sqrt_mu,
            hall_di = 1.0,
        )
    elseif convention === :pic_gaussian
        four_pi = 4.0 * π
        return (
            convention = :pic_gaussian,
            L = 1.0,
            T = 1.0 / vac,
            U = vac,
            n = 1.0 / four_pi,
            m_i = 1.0,
            m_e = 1.0 / mu,
            q_i = 1.0,
            q_e = -1.0,
            B = vac,
            E = vac * vac,
            P = (vac * vac) / four_pi,
            c_code = 1.0,
            mu0_code = four_pi,
            eps0_code = 1.0 / four_pi,
            wpe_wce = wpe_wce,
            omega_ci_code = vac,
            di_code = 1.0,
            de_code = 1.0 / sqrt_mu,
            hall_di = 1.0,
        )
    elseif convention === :hermite
        omega_ci_pe = vac / sqrt_mu
        return (
            convention = :hermite,
            L = sqrt_mu,
            T = 1.0 / omega_ci_pe,
            U = vac,
            n = 1.0,
            m_i = mu,
            m_e = 1.0,
            q_i = 1.0,
            q_e = -1.0,
            B = 1.0,
            E = vac,
            P = mu * vac * vac,
            c_code = 1.0,
            mu0_code = wpe_wce * wpe_wce,
            eps0_code = 1.0 / (wpe_wce * wpe_wce),
            wpe_wce = wpe_wce,
            omega_ci_code = omega_ci_pe,
            di_code = sqrt_mu,
            de_code = 1.0,
            hall_di = sqrt_mu,
        )
    else
        throw(ArgumentError("Unknown solver scale convention :$convention"))
    end
end

"""
    thermal_speed_code(scales, beta_s::Real; species::Symbol = :ion) -> Float64

Return the thermal speed `v_th = sqrt(T_s / m_s)` in the solver's native code units
for a species with plasma beta `beta_s = 2 mu0 n0 T_s / B0^2`.
"""
function thermal_speed_code(scales, beta_s::Real; species::Symbol = :ion)::Float64
    bs = Float64(beta_s)
    bs >= 0.0 || throw(ArgumentError("beta_s must be non-negative, got $bs"))
    if species === :ion
        return scales.U * sqrt(0.5 * bs)
    elseif species === :electron
        mass_ratio = scales.m_i / scales.m_e
        return scales.U * sqrt(0.5 * bs * mass_ratio)
    else
        throw(ArgumentError("species must be :ion or :electron, got :$species"))
    end
end

# ------------------------------------------------------------------------------
# Shared Pure Geometry & Equilibrium Helpers
# ------------------------------------------------------------------------------

"""
    shielded_line_dipole_delta_B(x, y, m_dip, B_imf_vec, r1, r2) -> NTuple{3, Float64}

Compute the divergence-free initial magnetic perturbation
`δB(t=0) = ∇×((g(r) - 1) A_z ẑ) + B_imf` using a C² quintic shielding polynomial
on `[r1, r2]`, so `B_tot(0) = B0_dipole + δB(0)` equals the unshielded 2D line dipole
plus `B_imf` for `r <= r1` and equals `B_imf` identically for `r >= r2`.
"""
function shielded_line_dipole_delta_B(
        x::Real,
        y::Real,
        m_dip::Real,
        B_imf_vec::NTuple{3, Float64},
        r1::Real,
        r2::Real,
    )::NTuple{3, Float64}
    xf = Float64(x)
    yf = Float64(y)
    r = hypot(xf, yf)
    if r <= Float64(r1) || r < 1.0e-12
        return B_imf_vec
    end
    md = Float64(m_dip)
    r2_inv = 1.0 / (r * r)
    r4_inv = r2_inv * r2_inv
    Az = md * xf * r2_inv
    b0x = -2.0 * md * xf * yf * r4_inv
    b0y = md * (xf * xf - yf * yf) * r4_inv
    r1f = Float64(r1)
    r2f = Float64(r2)
    if r >= r2f
        w = -1.0
        dg_dr = 0.0
    else
        s = (r - r1f) / (r2f - r1f)
        g = 1.0 - s^3 * (10.0 - 15.0 * s + 6.0 * s^2)
        w = g - 1.0
        dg_dr = -30.0 * s^2 * (1.0 - s)^2 / (r2f - r1f)
    end
    coeff = Az * dg_dr / r
    return (
        B_imf_vec[1] + w * b0x + coeff * yf,
        B_imf_vec[2] + w * b0y - coeff * xf,
        B_imf_vec[3],
    )
end

"""
    magnetosphere_sw_taper(x, y, R_mp, tanh_width) -> Float64

Smooth radial solar-wind flow ramp `0.5 * (1 + tanh((r - R_mp) / tanh_width))`.
"""
@inline function magnetosphere_sw_taper(
        x::Real, y::Real, R_mp::Real, tanh_width::Real,
    )::Float64
    r = hypot(Float64(x), Float64(y))
    return 0.5 * (1.0 + tanh((r - Float64(R_mp)) / Float64(tanh_width)))
end

"""
    harris_sheet_equilibrium(x, y, spec::GemReconnectionSpec) -> NamedTuple

Evaluate the 2D GEM Challenge Harris sheet + modal flux perturbation at `(x, y)` in
canonical `(d_i, B0, n0)` units. Note `y` is centered at `0` on `[-Ly/2, Ly/2]`.
Returns `(; Bx, By, Bz, n, Jz, Ti, Te, pi, pe)`.
"""
function harris_sheet_equilibrium(x::Real, y::Real, spec::GemReconnectionSpec)
    xf = Float64(x)
    yf = Float64(y)
    lam = spec.lambda_di
    kx = 2π / spec.Lx_di
    ky = π / spec.Ly_di

    u = yf / lam
    th = tanh(u)
    sech2 = abs(u) > 40.0 ? 0.0 : inv(cosh(u)^2)

    dBx = -spec.psi0 * ky * cos(kx * xf) * sin(ky * yf)
    dBy = spec.psi0 * kx * sin(kx * xf) * cos(ky * yf)
    Bx = spec.B0 * th + dBx
    By = dBy

    n = spec.nb + spec.n0 * sech2
    # Total equilibrium pressure balance: n_0 * (Ti + Te) = B0^2 / 2
    T_tot = 0.5 * spec.B0 * spec.B0 / spec.n0
    Te = T_tot / (1.0 + spec.Ti_over_Te)
    Ti = spec.Ti_over_Te * Te
    Jz = -(spec.B0 / lam) * sech2
    return (
        Bx = Bx,
        By = By,
        Bz = 0.0,
        n = n,
        Jz = Jz,
        Ti = Ti,
        Te = Te,
        pi = n * Ti,
        pe = n * Te,
    )
end

"""
    force_free_equilibrium(x, y, spec::ForceFreeReconnectionSpec) -> NamedTuple

Evaluate the 2D force-free current-sheet reconnection equilibrium (Le et al. 2016 /
FLEKS `ForceFreeIC`) + divergence-free magnetic perturbation at `(x, y)` in canonical
`(d_i, B0, n0, mu0=1)` units, with `y` centered at `0` on `[-Ly/2, Ly/2]`.
Returns `(; Bx, By, Bz, Bz0, n, Jx, Jz, Ti, Te, pi, pe)`.
"""
function force_free_equilibrium(x::Real, y::Real, spec::ForceFreeReconnectionSpec)
    xf = Float64(x)
    yf = Float64(y)
    lam = spec.lambda_di
    u = yf / lam
    th = tanh(u)
    sech = abs(u) > 40.0 ? 0.0 : inv(cosh(u))
    sech2 = sech * sech

    dBx = -spec.perturb * spec.B0 * (0.5 * spec.Lx_di / spec.Ly_di) *
        cos(2π * xf / spec.Lx_di) * sin(π * yf / spec.Ly_di)
    dBy = spec.perturb * spec.B0 *
        sin(2π * xf / spec.Lx_di) * cos(π * yf / spec.Ly_di)
    Bx = spec.B0 * th + dBx
    By = dBy
    Bz0 = sqrt(spec.Bg * spec.Bg + spec.B0 * spec.B0 * sech2)
    Bz = Bz0

    Jx = Bz0 > 0.0 ? -(spec.B0 * spec.B0 / (lam * Bz0)) * sech2 * th : 0.0
    Jz = -(spec.B0 / lam) * sech2
    n = spec.n0
    pi_val = 0.5 * spec.beta_i * spec.B0 * spec.B0
    pe_val = 0.5 * spec.beta_e * spec.B0 * spec.B0
    Ti = pi_val / n
    Te = pe_val / n
    return (
        Bx = Bx,
        By = By,
        Bz = Bz,
        Bz0 = Bz0,
        n = n,
        Jx = Jx,
        Jz = Jz,
        Ti = Ti,
        Te = Te,
        pi = pi_val,
        pe = pe_val,
    )
end

"""
    orszag_tang_ic(x, y, spec::OrszagTang2DSpec) -> NamedTuple

Evaluate the standardized 2D3V Orszag–Tang vortex initial state at `(x, y)` in
canonical `(d_i, B0, n0)` units. Returns `(; n, ux, uy, uz, Bx, By, Bz, Jz, pi, pe, p)`.
"""
function orszag_tang_ic(x::Real, y::Real, spec::OrszagTang2DSpec)
    xf = Float64(x)
    yf = Float64(y)
    k = 2π / spec.L_di
    ux = -spec.du * sin(k * yf)
    uy = spec.du * sin(k * xf)
    bx = -spec.dB * sin(k * yf)
    by = spec.dB * sin(2.0 * k * xf)
    jz = k * spec.dB * (2.0 * cos(2.0 * k * xf) + cos(k * yf))
    pi_val = 0.5 * spec.beta_i
    pe_val = 0.5 * spec.beta_e
    return (
        n = 1.0,
        ux = ux,
        uy = uy,
        uz = 0.0,
        Bx = bx,
        By = by,
        Bz = spec.B_guide,
        Jz = jz,
        pi = pi_val,
        pe = pe_val,
        p = pi_val + pe_val,
    )
end

"""
    lunar_wake_ic(x, y, spec::LunarWake2DSpec) -> NamedTuple

Evaluate the initial plasma and magnetic field state for the 2D unmagnetized
absorbing lunar wake benchmark at `(x, y)` in canonical `(d_i, B0, n0)` units.
Returns `(; in_body, n, ux, uy, uz, Bx, By, Bz, pi, pe, p)`.
"""
function lunar_wake_ic(x::Real, y::Real, spec::LunarWake2DSpec)
    r = hypot(Float64(x) - spec.x_body_di, Float64(y) - spec.y_body_di)
    in_body = r <= spec.R_body_di
    n = in_body ? spec.rho_body_frac : 1.0
    ux = in_body ? 0.0 : spec.u_sw
    pi_val = n * 0.5 * spec.beta_i
    pe_val = n * 0.5 * spec.beta_e
    return (
        in_body = in_body,
        n = n,
        ux = ux,
        uy = 0.0,
        uz = 0.0,
        Bx = spec.B_imf_x,
        By = spec.B_imf_y,
        Bz = spec.B_imf_z,
        pi = pi_val,
        pe = pe_val,
        p = pi_val + pe_val,
    )
end
