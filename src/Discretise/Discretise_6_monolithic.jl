export monolithic_discretise!, monolithic_apply_bcs!, old_levels

# Assembly of a MonolithicSystem: every equation, field and cell in one CSR matrix.
#
# Each operator carries the field it acts on, which selects the column block, so cross-field terms
# such as Laplacian(a12, C2) in the equation of C1 need no special operator.
#
# The unknowns of a cell are stored together, field i of cell c in row (c - 1)*n_vars + i. Owned cells
# come first on a distributed mesh, so owned rows are the leading rows, as PETSc needs.
#
# One kernel launch per term, source and boundary term, using the same scheme!, scheme_source!,
# scheme_face_source! and boundary functors as discretise!. A work item is a cell and writes only its
# own row, so launches need no atomics and the result does not depend on the thread count.

# nzval index lookup inside block (i, j), so that boundary conditions address it by cell ids
struct BlockRowptr{R}
    rowptr::R
    n_vars::Int
    i::Int
    j::Int
end
Adapt.@adapt_structure BlockRowptr

@inline _block_row(r::BlockRowptr, cID) = (cID - 1)*r.n_vars + r.i
@inline ModelFramework.spindex(r::BlockRowptr, colval, row, col) =
    spindex(r.rowptr, colval, _block_row(r, row), (col - 1)*r.n_vars + r.j)

# The matrix write keeps its bounds check inside @inbounds kernels: an entry missing from the
# sparsity pattern has index 0 and must fail instead of corrupting memory.
@inline _add_nz!(nzval::AbstractArray{F}, index, v) where {F} = (nzval[index] += F(v); nothing)

_operator_type(term::Operator) = term.type
_operator_type(term) = _operator_type(term.op)

# Fields and Time coefficients (densities) at the start of a step, which outer and Newton iterations
# must not change: `density[i][t]` belongs to term t of equation i
_copy_level(f::ScalarField) = ScalarField(copy(f.values), f.mesh)
_copy_level(f) = f
old_levels(sys) = (fields=map(_copy_level, sys.phi_list), density=map(sys.equations) do eqn
    [_operator_type(t) isa Time ? _copy_level(_get_flux(t)) : nothing for t in eqn.model.terms]
end)

"""
    monolithic_discretise!(sys, A, b, config; time=nothing, previous=old_levels(sys))

Assemble the cell and interior-face contributions of `sys` into `A` and `b`. The Time terms read their
old level from `previous`; CrankNicolson also needs `time`.
"""
function monolithic_discretise!(
    sys::MonolithicSystem, A, b::AbstractVector, config; time=nothing, previous=old_levels(sys))
    (; equations, phi_list, n_vars, n_cells, field_to_idx) = sys
    (; hardware, runtime) = config
    (; backend, workgroup) = hardware
    mesh = phi_list[1].mesh
    (; cells, faces, cell_faces, cell_neighbours, cell_nsign) = mesh
    nzval, rowptr, colval = _nzval(A), _rowptr(A), _colval(A)
    m = (; face_gDiff=mesh.face_gDiff)

    fill!(nzval, zero(eltype(nzval)))
    fill!(b, zero(eltype(b)))

    for (i, eqn) in enumerate(equations)
        for (t, term) in enumerate(eqn.model.terms)
            term isa OperatorProduct && continue # added with the boundary terms, which it needs
            phi = _term_phi(term)
            j = field_to_idx[objectid(phi.values)]
            rho_prev = something(previous.density[i][t], ConstantScalar(one(eltype(phi.values))))
            prev = _operator_type(term) isa Time ?
                time_level!(term, previous.fields[j], rho_prev, time, config) : phi

            _sync_gradients!((term,), mesh, config)
            kernel! = _sized(_monolithic_term!, backend, workgroup, n_cells)
            kernel!(_kernel_term(term, m), cells, faces, cell_faces, cell_neighbours, cell_nsign,
                BlockRowptr(rowptr, n_vars, i, j), colval, nzval, b, _kernel_field(prev), runtime,
                _kernel_field(rho_prev))
        end

        for src in eqn.model.sources
            kernel! = _sized(_monolithic_source!, backend, workgroup, n_cells)
            kernel!(b, _kernel_field(src.field), src.sign, cells, n_vars, i)
        end
    end
    KernelAbstractions.synchronize(backend)
    return nothing
end

@kernel function _monolithic_term!(
    term::TERM, cells, faces, cell_faces, cell_neighbours, cell_nsign, rowptr, colval,
    nzval::AbstractArray{F}, b, prev, runtime, rho_prev) where {TERM,F}
    cID = @index(Global)

    @inbounds begin
        cIndex = spindex(rowptr, colval, cID, cID)
        ac_sum = zero(F)
        b_sum = zero(F)
        for fi in cells.faces_range[cID]
            fID = cell_faces[fi]
            ns = cell_nsign[fi]
            nID = cell_neighbours[fi]
            nIndex = spindex(rowptr, colval, cID, nID)

            ac, an = scheme!(term, nzval, cells, faces, nID, ns, cIndex, nIndex, fID, prev, runtime)
            ac_sum += F(ac)
            # += so that two terms targeting the same block accumulate
            _add_nz!(nzval, nIndex, an)
            if has_face_source(TERM)
                b_sum += F(scheme_face_source!(term, cells, faces, cID, nID, ns, fID))
            end
        end

        ac, b_c = scheme_source!(term, cells, cID, cIndex, prev, runtime, rho_prev)
        _add_nz!(nzval, cIndex, ac_sum + F(ac))
        b[_block_row(rowptr, cID)] += b_sum + F(b_c)
    end
end

@kernel function _monolithic_source!(b::AbstractArray{F}, field, sign, cells, n_vars, i) where {F}
    cID = @index(Global)
    @inbounds b[(cID - 1)*n_vars + i] += F(sign*field[cID]*cells.volume[cID])
end

"""
    monolithic_apply_bcs!(sys, A, b, bcs_list, config; time=0.0)

Add the boundary contributions. A term uses the conditions of the field it acts on,
`bcs_list[j]`, and contributes to block (i, j).
"""
function monolithic_apply_bcs!(
    sys::MonolithicSystem, A, b::AbstractVector, bcs_list, config; time=0.0)
    (; equations, phi_list, n_vars, field_to_idx) = sys
    (; backend, workgroup) = config.hardware
    length(bcs_list) == length(equations) ||
        throw(ArgumentError("Expected one BC collection per scalar monolithic equation."))
    mesh = phi_list[1].mesh
    (; faces, cells, boundary_cellsID, boundary_cells, boundary_cell_faces_range,
        boundary_cell_faces) = mesh
    nzval, rowptr, colval = _nzval(A), _rowptr(A), _colval(A)
    ndrange = length(boundary_cells)
    ndrange == 0 && return nothing

    bcs_tuples = map(BCs -> BCs isa Tuple ? BCs : Tuple(BCs), bcs_list)
    for BCs in bcs_tuples, BC in BCs
        update_user_boundary!(BC, faces, cells, BC.IDs_range, time, config)
    end

    for (i, eqn) in enumerate(equations), term in eqn.model.terms
        j = field_to_idx[objectid(_term_phi(term).values)]
        if term isa OperatorProduct
            add_product!(term, bcs_tuples[j], A, b, BlockRowptr(rowptr, n_vars, i, j), config; time)
            continue
        end
        # one work item per boundary cell, as in apply_boundary_conditions!
        kernel! = _sized(_monolithic_bcs!, backend, workgroup, ndrange)
        kernel!(_typed_term(term), bcs_tuples[j], faces, cells, boundary_cellsID, boundary_cells,
            boundary_cell_faces_range, boundary_cell_faces, BlockRowptr(rowptr, n_vars, i, j), colval,
            nzval, b, time)
    end
    KernelAbstractions.synchronize(backend)
    return nothing
end

@kernel function _monolithic_bcs!(
    term, BCs, faces, cells, boundary_cellsID, boundary_cells, boundary_cell_faces_range,
    boundary_cell_faces, rowptr, colval, nzval, b, time)
    j = @index(Global)

    @inbounds begin
        cellID = boundary_cells[j]
        zcellID = spindex(rowptr, colval, cellID, cellID)
        for k in boundary_cell_faces_range[j]
            AP, BP = _monolithic_bc(BCs, term, colval, rowptr, nzval, cellID, zcellID, cells, faces,
                boundary_cell_faces[k], time)
            _add_nz!(nzval, zcellID, AP)
            b[_block_row(rowptr, cellID)] += BP
        end
    end
end

# coefficients of the first condition whose patch holds face fID (zero if none does)
@inline _monolithic_bc(::Tuple{}, term, colval, rowptr, nzval::AbstractArray{F}, cellID, zcellID,
    cells, faces, fID, time) where {F} = (zero(F), zero(F))

@inline function _monolithic_bc(BCs::Tuple, term, colval, rowptr, nzval::AbstractArray{F}, cellID,
    zcellID, cells, faces, fID, time) where {F}
    BC = first(BCs)
    (; start, stop) = BC.IDs_range
    if start <= fID <= stop
        AP, BP = BC(term, colval, rowptr, nzval, cellID, zcellID, cells, faces, fID, fID - start + 1,
            nothing, time)
        return F(AP), F(BP)
    end
    _monolithic_bc(Base.tail(BCs), term, colval, rowptr, nzval, cellID, zcellID, cells, faces, fID,
        time)
end
