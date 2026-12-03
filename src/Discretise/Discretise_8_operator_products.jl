# Assembly of operator products (`outer * inner`, ModelFramework_0_types.jl).
#
# Each factor is an equation of its own, assembled by discretise! and apply_boundary_conditions!
# (the inner one with the conditions of φ, the outer one with those of the intermediate field).
# The product A_outer V⁻¹ A_inner and its source A_outer V⁻¹ b_inner + b_outer are then added to
# the rows of the equation, whose pattern was widened when it was built. A work item is a row and
# writes only that row, so the kernel needs no atomics.

# the cell and boundary kernels see a product as a term that adds nothing
struct ProductPlaceholder end
_kernel_term(::OperatorProduct, m) = ProductPlaceholder()
_typed_term(::OperatorProduct) = ProductPlaceholder()
_operator_type(::OperatorProduct) = nothing
has_face_source(::Type{ProductPlaceholder}) = false
has_face_source(::Type{<:OperatorProduct}) = false # factors sync their own gradients
@inline scheme!(::ProductPlaceholder, nzval, cells, faces, nID, ns, cIndex, nIndex, fID, prev, runtime) =
    (false, false)
@inline scheme_source!(::ProductPlaceholder, cells, cID, cIndex, prev, runtime, rho_prev) = (false, false)
@inline (bc::AbstractBoundary)(::ProductPlaceholder, colval, rowptr, nzval, cellID, zcellID, cells,
    faces, fID, i, component, time) = (false, false)

_has_products(terms) = any(t -> t isa OperatorProduct, terms)
_check_no_products(terms, what) = _has_products(terms) && throw(ArgumentError(
    "operator products are not available for $what; assemble the equation (discretise!) instead"))

_factor_equation(op, BCs) = begin
    phi = op.phi
    zero_source = Src(ConstantScalar(zero(_get_float(phi.mesh))), 1)
    ModelEquation(ScalarModel(), Model{1,1}((op,), (zero_source,)), ScalarEquation(phi, BCs),
        nothing, nothing, nothing)
end

# factor equations, built once for the conditions of φ and assembled at every call
function assemble_factors!(t::OperatorProduct, BCs, config, time)
    c = t.cache
    if isnothing(c.inner) || c.BCs !== BCs
        c.inner = _factor_equation(t.inner, _inner_bcs(BCs, t.BCs))
        c.outer = _factor_equation(t.outer, _outer_bcs(t.BCs))
        c.BCs = BCs
    end
    for f in (c.inner, c.outer)
        discretise!(f, get_phi(f), config; time)
        apply_boundary_conditions!(f, config; time)
    end
    return c.inner, c.outer
end

"""
    add_product!(t::OperatorProduct, BCs, A, b, rowptr, config; time=nothing)

Add the matrix and source of the product `t` acting on a field with conditions `BCs` to `A` and `b`;
`rowptr` addresses the rows (a `BlockRowptr` for a block of a monolithic matrix).
"""
function add_product!(t::OperatorProduct, BCs, A, b, rowptr, config; time=nothing)
    inner, outer = assemble_factors!(t, BCs, config, time)
    combine_product!(_term_phi(t).mesh, t, inner, outer, A, b, rowptr, config)
    add_clamped!(t, BCs, A, b, rowptr, config)
end

# the product of the assembled factors into the rows of A and b; distributed meshes extend this, as an
# owned row needs factor rows two layers out, beyond the ghost cells
function combine_product!(mesh, t, inner, outer, A, b, rowptr, config)
    (; backend, workgroup) = config.hardware
    Ai, Ao = _A(inner), _A(outer)
    cells = mesh.cells
    kernel! = _sized(_add_product!, backend, workgroup, length(cells))
    kernel!(rowptr, _colval(A), _nzval(A), b, cells,
        _rowptr(Ao), _colval(Ao), _nzval(Ao), _b(outer), _rowptr(Ai), _colval(Ai), _nzval(Ai), _b(inner))
    KernelAbstractions.synchronize(backend)
    return nothing
end

@kernel function _add_product!(rowptr, colval, nzval::AbstractArray{F}, b, cells,
    o_rowptr, o_colval, o_nzval, o_b, i_rowptr, i_colval, i_nzval, i_b) where {F}
    cID = @index(Global)

    @inbounds begin
        b_sum = zero(F)
        for k in o_rowptr[cID]:(o_rowptr[cID + 1] - 1)
            m = o_colval[k]
            a = o_nzval[k]/cells.volume[m]
            b_sum += a*i_b[m]
            for l in i_rowptr[m]:(i_rowptr[m + 1] - 1)
                _add_nz!(nzval, spindex(rowptr, colval, cID, i_colval[l]), a*i_nzval[l])
            end
        end
        b[_block_row(rowptr, cID)] += b_sum + o_b[cID]
    end
end

# products of a scalar equation, after its cell kernel
scalar_products_supported(mesh) = true
add_products!(terms, eqn, config, time) = foreach(terms) do t
    t isa OperatorProduct || return
    scalar_products_supported(get_phi(eqn).mesh) || throw(ArgumentError(
        "operator products on a distributed mesh: solve the equation as a MonolithicSystem"))
    A = _A(eqn)
    add_product!(t, get_bcs(eqn), A, _b(eqn), BlockRowptr(_rowptr(A), 1, 1, 1), config; time)
end

# NEW SECTION: clamped walls

export Clamped

"""
    Clamped(patch, slope=0)

Condition of the intermediate field of an operator product, `(outer * Laplacian) → BCs`, at a wall
where φ has two conditions and the intermediate field none: the value of φ, from φ's own `Dirichlet` on
the patch, and its outward normal derivative ∂ₙφ = `slope`. A clamped plate is
`Dirichlet(:wall, 0)` for φ and `Clamped(:wall)` for the intermediate field (φ = ∂ₙφ = 0).

The inner Laplacian ∇·(c∇φ) takes ∂ₙφ = `slope` at the wall. The intermediate field takes the wall value
c (∂²φ/∂n²) = 2c (φ_P - φ_wall + δ slope)/δ², from φ in the wall cell P (δ the distance from the cell
centre to the face), which adds to the diagonal of P's row. Second order on the clamped plate. It assumes
φ_wall constant along the patch and, for a nonzero slope, the inner coefficient c constant at the wall.
"""
struct Clamped{I,V,R<:UnitRange} <: AbstractBoundary
    ID::I
    value::V # ∂ₙφ at the wall
    IDs_range::R
end
Adapt.@adapt_structure Clamped
Clamped(name::Symbol) = Clamped(name, 0)

# the inner factor takes the slope of φ at clamped walls, the outer one a zero wall value there
_clamped(wBCs, ID) = (for bc in wBCs; bc isa Clamped && bc.ID == ID && return bc; end; nothing)
_inner_bcs(BCs, wBCs) = any(bc -> bc isa Clamped, wBCs) ? map(BCs) do bc
        cl = _clamped(wBCs, bc.ID)
        isnothing(cl) ? bc : Neumann(bc.ID, cl.value, bc.IDs_range)
    end : BCs
_outer_bcs(wBCs) = any(bc -> bc isa Clamped, wBCs) ?
    map(bc -> bc isa Clamped ? Dirichlet(bc.ID, zero(bc.value), bc.IDs_range) : bc, wBCs) : wBCs

function _wall_value(BCs, cl)
    for bc in BCs
        bc.ID == cl.ID || continue
        bc isa Dirichlet && bc.value isa Number && return bc.value
        break
    end
    throw(ArgumentError("Clamped on patch $(cl.ID): φ needs a Dirichlet condition with a number there"))
end

# the wall curvature at clamped walls: per wall face, the outer factor's coefficient of a unit wall value
# of the intermediate field (a Dirichlet of value one) times 2c/δ² couples P to itself
function add_clamped!(t, BCs, A, b, rowptr, config)
    clamped = [bc for bc in t.BCs if bc isa Clamped]
    isempty(clamped) && return nothing
    t.inner isa Operator && t.inner.type isa Laplacian || throw(ArgumentError(
        "Clamped: the inner factor of the product must be a Laplacian"))
    mesh = _term_phi(t).mesh
    (; cells, faces, boundary_cells, boundary_cell_faces_range, boundary_cell_faces) = mesh
    isempty(boundary_cells) && return nothing
    (; backend, workgroup) = config.hardware
    F = eltype(_nzval(A))
    outer, inner = _typed_term(t.outer), _typed_term(t.inner)
    for cl in clamped
        unit = Dirichlet(cl.ID, one(F), cl.IDs_range)
        kernel! = _sized(_add_clamped!, backend, workgroup, length(boundary_cells))
        kernel!(rowptr, _colval(A), _nzval(A), b, outer, inner, unit, F(_wall_value(BCs, cl)), F(cl.value),
            cells, faces, boundary_cells, boundary_cell_faces_range, boundary_cell_faces)
        KernelAbstractions.synchronize(backend)
    end
    return nothing
end

# one work item per boundary cell, over its faces on the patch: each row is written once
@kernel function _add_clamped!(rowptr, colval, nzval::AbstractArray{F}, b, outer, inner, unit, wall, slope,
    cells, faces, boundary_cells, boundary_cell_faces_range, boundary_cell_faces) where {F}
    j = @index(Global)

    @inbounds begin
        cID = boundary_cells[j]
        (; start, stop) = unit.IDs_range
        a_sum, b_sum = zero(F), zero(F)
        for k in boundary_cell_faces_range[j]
            fID = boundary_cell_faces[k]
            start <= fID <= stop || continue
            _, c = unit(outer, colval, rowptr, nzval, cID, 0, cells, faces, fID, fID - start + 1, nothing, nothing)
            delta = faces.delta[fID]
            a = c*inner.sign*inner.flux[fID]*2/delta^2
            a_sum += a
            b_sum += a*(delta*slope - wall)
        end
        if a_sum != zero(F)
            _add_nz!(nzval, spindex(rowptr, colval, cID, cID), -a_sum)
            b[_block_row(rowptr, cID)] += b_sum
        end
    end
end
