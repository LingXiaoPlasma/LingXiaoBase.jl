"""
    Bit

Canonical cell/node status bitmask constants and inline zero-allocation predicates shared across
AMReX-backed solvers (`Int32` status words: bit indices `iLevBny_..iPicBuffer_`) and
pure-Julia lattice/DG masks (`UInt32` bit flags: `SOLID..VACUUM`).
"""
module Bit

# AMReX Fluid/PIC cell & node bit positions (0..9 shared, 16..17 coupling)
const iLevBny_ = Int32(0)
const iDomainBny_ = Int32(1)
const iLevEdge_ = Int32(2)
const iDomainEdge_ = Int32(3)
const iNew_ = Int32(4)
const iOwner_ = Int32(5)
const iRefined_ = Int32(6)
const iRefinedNeighbour_ = Int32(7)
const iBody_ = Int32(8)
const iBodyInterior_ = Int32(9)
const iPicActive_ = Int32(16)
const iPicBuffer_ = Int32(17)
const iKineticActive_ = iPicActive_
const iKineticBuffer_ = iPicBuffer_
const iDynNewCell_ = Int32(30)

# UInt32 mask flags (0..9 + 16..17)
const NONE = UInt32(0)
const SOLID = UInt32(1) << 0
const BOUNDARY = UInt32(1) << 1
const GHOST = UInt32(1) << 2
const REFINED = UInt32(1) << 3
const INFLOW = UInt32(1) << 4
const OUTFLOW = UInt32(1) << 5
const ABSORBING = UInt32(1) << 6
const REFLECTING = UInt32(1) << 7
const CONDUCTING = UInt32(1) << 8
const SYMMETRY = UInt32(1) << 9
const GAS_SOURCE = UInt32(1) << 16
const VACUUM = UInt32(1) << 17

const _LEAF_MASK = (Int32(1) << iLevBny_) | (Int32(1) << iRefined_)
const _TRUE_LEAF_MASK = _LEAF_MASK | (Int32(1) << iBody_)

# Generic bitwise operations (disjoint on Signed bit positions and Unsigned bitmasks)
@inline has_bit(mask::Unsigned, flag::Unsigned)::Bool = (mask & flag) != zero(mask)
@inline set_bit(mask::T, flag::Unsigned) where {T <: Unsigned} = mask | T(flag)
@inline clear_bit(mask::T, flag::Unsigned) where {T <: Unsigned} = mask & ~T(flag)

@inline check_bit(status::Signed, bit::Integer)::Bool = (status & (one(status) << bit)) != zero(status)
@inline set_bit(status::T, bit::Integer) where {T <: Signed} = status | (one(T) << bit)
@inline remove_bit(status::T, bit::Integer) where {T <: Signed} = status & ~(one(T) << bit)

# AMReX Signed predicates & mutators
@inline is_lev_boundary(s::Signed)::Bool = check_bit(s, iLevBny_)
@inline is_domain_boundary(s::Signed)::Bool = check_bit(s, iDomainBny_)
@inline is_lev_edge(s::Signed)::Bool = check_bit(s, iLevEdge_)
@inline is_domain_edge(s::Signed)::Bool = check_bit(s, iDomainEdge_)
@inline is_new(s::Signed)::Bool = check_bit(s, iNew_)
@inline is_owner(s::Signed)::Bool = check_bit(s, iOwner_)
@inline is_refined(s::Signed)::Bool = check_bit(s, iRefined_)
@inline is_refined_neighbour(s::Signed)::Bool = check_bit(s, iRefinedNeighbour_)
@inline is_body(s::Signed)::Bool = check_bit(s, iBody_)
@inline is_body_interior(s::Signed)::Bool = check_bit(s, iBodyInterior_)
@inline is_pic_active(s::Signed)::Bool = check_bit(s, iPicActive_)
@inline is_pic_buffer(s::Signed)::Bool = check_bit(s, iPicBuffer_)
@inline is_kinetic_active(s::Signed)::Bool = check_bit(s, iKineticActive_)
@inline is_kinetic_buffer(s::Signed)::Bool = check_bit(s, iKineticBuffer_)
@inline is_dyn_new_cell(s::Signed)::Bool = check_bit(s, iDynNewCell_)

@inline is_leaf(s::T) where {T <: Signed} = (s & T(_LEAF_MASK)) == zero(T)
@inline is_true_leaf(s::T) where {T <: Signed} = (s & T(_TRUE_LEAF_MASK)) == zero(T)

@inline set_lev_boundary(s::T) where {T <: Signed} = set_bit(s, iLevBny_)
@inline set_domain_boundary(s::T) where {T <: Signed} = set_bit(s, iDomainBny_)
@inline set_lev_edge(s::T) where {T <: Signed} = set_bit(s, iLevEdge_)
@inline set_domain_edge(s::T) where {T <: Signed} = set_bit(s, iDomainEdge_)
@inline set_new(s::T) where {T <: Signed} = set_bit(s, iNew_)
@inline remove_new(s::T) where {T <: Signed} = remove_bit(s, iNew_)
@inline set_owner(s::T) where {T <: Signed} = set_bit(s, iOwner_)
@inline remove_owner(s::T) where {T <: Signed} = remove_bit(s, iOwner_)
@inline set_refined(s::T) where {T <: Signed} = set_bit(s, iRefined_)
@inline set_refined_neighbour(s::T) where {T <: Signed} = set_bit(s, iRefinedNeighbour_)
@inline set_body(s::T) where {T <: Signed} = set_bit(s, iBody_)
@inline set_body_interior(s::T) where {T <: Signed} = set_bit(s, iBodyInterior_)
@inline set_pic_active(s::T) where {T <: Signed} = set_bit(s, iPicActive_)
@inline remove_pic_active(s::T) where {T <: Signed} = remove_bit(s, iPicActive_)
@inline set_pic_buffer(s::T) where {T <: Signed} = set_bit(s, iPicBuffer_)
@inline remove_pic_buffer(s::T) where {T <: Signed} = remove_bit(s, iPicBuffer_)
@inline set_kinetic_active(s::T) where {T <: Signed} = set_bit(s, iKineticActive_)
@inline remove_kinetic_active(s::T) where {T <: Signed} = remove_bit(s, iKineticActive_)
@inline set_kinetic_buffer(s::T) where {T <: Signed} = set_bit(s, iKineticBuffer_)
@inline remove_kinetic_buffer(s::T) where {T <: Signed} = remove_bit(s, iKineticBuffer_)

# Unsigned bitmask predicates
@inline is_solid(m::Unsigned)::Bool = has_bit(m, SOLID)
@inline is_fluid(m::Unsigned)::Bool = !has_bit(m, SOLID)
@inline is_boundary(m::Unsigned)::Bool = has_bit(m, BOUNDARY)
@inline is_ghost(m::Unsigned)::Bool = has_bit(m, GHOST)
@inline is_refined(m::Unsigned)::Bool = has_bit(m, REFINED)
@inline is_leaf(m::Unsigned)::Bool = !has_bit(m, REFINED)
@inline is_true_leaf(m::T) where {T <: Unsigned} = (m & T(REFINED | GHOST)) == zero(T)
@inline is_gas_source(m::Unsigned)::Bool = has_bit(m, GAS_SOURCE)
@inline is_vacuum(m::Unsigned)::Bool = has_bit(m, VACUUM)

export iLevBny_, iDomainBny_, iLevEdge_, iDomainEdge_, iNew_,
    iOwner_, iRefined_, iRefinedNeighbour_, iBody_, iBodyInterior_,
    iPicActive_, iPicBuffer_, iKineticActive_, iKineticBuffer_, iDynNewCell_,
    NONE, SOLID, BOUNDARY, GHOST, REFINED,
    INFLOW, OUTFLOW, ABSORBING, REFLECTING, CONDUCTING, SYMMETRY,
    GAS_SOURCE, VACUUM,
    has_bit, set_bit, clear_bit, remove_bit, check_bit,
    is_lev_boundary, is_domain_boundary, is_lev_edge, is_domain_edge,
    is_new, is_owner, is_refined, is_refined_neighbour,
    is_body, is_body_interior, is_pic_active, is_pic_buffer,
    is_kinetic_active, is_kinetic_buffer, is_dyn_new_cell,
    is_leaf, is_true_leaf,
    set_lev_boundary, set_domain_boundary, set_lev_edge, set_domain_edge,
    set_new, remove_new, set_owner, remove_owner,
    set_refined, set_refined_neighbour, set_body, set_body_interior,
    set_pic_active, remove_pic_active, set_pic_buffer, remove_pic_buffer,
    set_kinetic_active, remove_kinetic_active, set_kinetic_buffer, remove_kinetic_buffer,
    is_solid, is_fluid, is_boundary, is_ghost, is_gas_source, is_vacuum

end # module Bit
