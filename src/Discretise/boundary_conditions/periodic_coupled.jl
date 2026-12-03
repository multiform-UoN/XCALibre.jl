# Periodic conditions of the PDE-layer operators, with the parent-face coefficients and the row
# writer (`_periodic_row!`) of periodic.jl. In a MonolithicSystem `rowptr` is a BlockRowptr, so the
# same functors write into the block of the field they act on.

# volume integral of d(phi)/dx_K: outward face flux of the parent cell, linear interpolation
@inline function (bc::AbstractPeriodic)(
    term::Operator{F,P,S,<:Union{ScalarGrad{T,K},VectorDiv{T,K}}},
    colval, rowptr, nzval, cellID, zcellID, cells, faces, fID, i, component, time
) where {F,P,S,T,K}
    fP, cP, cC = _periodic_pair(bc, faces, cellID, fID, i)
    w, wn = _periodic_weights(bc, cells, faces, fP, cP, cC)
    ap = term.sign*term.flux[fP]*faces.area[fP]*faces.normal[fP][K]
    _periodic_row!(bc, nzval, rowptr, colval, cellID, fP, cP, cC, ap*w, ap*wn)
end

# vector from the parent cell centre to the translated centre of the cell across
@inline _periodic_delta(bc, cells, cP, cC) =
    (cells.centre[cC] - bc.value.transform.distance) - cells.centre[cP]

@inline function (bc::AbstractPeriodic)(
    term::Operator{F,P,S,GradDiv{T,I_ROW,J_COL}},
    colval, rowptr, nzval, cellID, zcellID, cells, faces, fID, i, component, time
) where {F,P,S,T,I_ROW,J_COL}
    fP, cP, cC = _periodic_pair(bc, faces, cellID, fID, i)
    d = _periodic_delta(bc, cells, cP, cC)
    ap = term.sign*term.flux[fP]*d[J_COL]*faces.area[fP]*faces.normal[fP][I_ROW]/(d⋅d)
    _periodic_row!(bc, nzval, rowptr, colval, cellID, fP, cP, cC, -ap, ap)
end

# Linearised nonlinear operators: coefficients act on f(phi) ≈ J phi + c, with J and c of the cell
# each coefficient belongs to. The inner operator runs on a matrix that discards writes; its
# coefficient of the cell across follows from the sum of the row, zero for diffusion and the face
# flux for convection.
struct _NoMatrix{F} <: AbstractVector{F} end
Base.size(::_NoMatrix) = (0,)
@inline Base.getindex(::_NoMatrix{F}, i::Integer) where {F} = zero(F)
@inline Base.setindex!(A::_NoMatrix, v, i::Integer) = A

@inline _periodic_row_sum(term::Operator{F,P,S,<:Laplacian}, fP) where {F,P,S} = zero(term.sign*term.flux[fP])
@inline _periodic_row_sum(term::Operator{F,P,S,<:Divergence}, fP) where {F,P,S} = term.sign*term.flux[fP]

@inline function (bc::AbstractPeriodic)(
    term::AffineOperator, colval, rowptr, nzval::AbstractArray{F},
    cellID, zcellID, cells, faces, fID, i, component, time
) where {F}
    fP, cP, cC = _periodic_pair(bc, faces, cellID, fID, i)
    ap, _ = bc(_affine_inner_operator(term), colval, rowptr, _NoMatrix{F}(), cellID, zcellID, cells,
        faces, fID, i, component, time)
    parent = bc isa PeriodicParent
    across = parent ? cC : cP
    flux = _periodic_row_sum(term.op, fP)
    an = F(parent ? flux : -flux) - ap
    nzval[spindex(rowptr, colval, cellID, across)] += an*term.jacobian[across]
    ap*term.jacobian[cellID], -(ap*term.offset[cellID] + an*term.offset[across])
end
