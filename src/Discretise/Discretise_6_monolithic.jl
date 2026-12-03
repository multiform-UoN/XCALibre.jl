export monolithic_discretise!, monolithic_apply_bcs!

# ---------------------------------------------------------------------------
# monolithic_discretise!
#
# Assembles interior-face contributions of a MonolithicSystem into a block-CSR
# matrix.  Boundary conditions are applied separately via monolithic_apply_bcs!.
#
# Design: each operator term carries the field it acts on.  The column
# block is determined by that field.  Cross-field terms (e.g.
# Laplacian(a12, C2) inside equation C1) are automatically routed to the
# off-diagonal block (i,j) — no special CoupledSi operator is needed.
#
# One kernel launch per term and per source, with the same scheme!, scheme_source! and
# scheme_face_source! as discretise!. A work item is a cell and writes only its own row, so
# launches need no atomics and the result does not depend on the thread count. The matrix and
# right-hand side arrays must live on `config.hardware.backend`.
# ---------------------------------------------------------------------------
function monolithic_discretise!(sys::MonolithicSystem, A_mono, b_mono::AbstractVector, config)
    (; equations, phi_list, n_cells, field_to_idx) = sys
    (; hardware, runtime) = config
    (; backend, workgroup) = hardware
    mesh = phi_list[1].mesh
    (; cells, faces, cell_faces, cell_neighbours, cell_nsign) = mesh
    nzval, rowptr, colval = _nzval(A_mono), _rowptr(A_mono), _colval(A_mono)
    m = (; face_gDiff=mesh.face_gDiff)

    fill!(nzval, zero(eltype(nzval)))
    fill!(b_mono, zero(eltype(b_mono)))

    for (i, model_eqn) in enumerate(equations)
        row_off = (i - 1) * n_cells

        for term in model_eqn.model.terms
            _check_monolithic_term(term)
            # Route to the correct column block via the operator's own phi.
            # Uses objectid(phi.values) as a stable mutable-array-based key.
            phi_j = _term_phi(term)
            col_off = (field_to_idx[objectid(phi_j.values)] - 1) * n_cells
            # prev for this term = the field's current values (for time/explicit schemes)
            prev = phi_j.values
            rho_prev = _get_flux(term)
            isnothing(rho_prev) && (rho_prev = ConstantScalar(one(eltype(prev))))

            _sync_gradients!((term,), mesh, config)
            kernel! = _sized(_monolithic_term!, backend, workgroup, n_cells)
            kernel!(_kernel_term(term, m), cells, faces, cell_faces, cell_neighbours, cell_nsign,
                rowptr, colval, nzval, b_mono, row_off, col_off, prev, runtime,
                _kernel_field(rho_prev))
        end

        # Explicit source terms (RHS only)
        for src in model_eqn.model.sources
            kernel! = _sized(_monolithic_source!, backend, workgroup, n_cells)
            kernel!(b_mono, _kernel_field(src.field), src.sign, cells, row_off)
        end
    end
    KernelAbstractions.synchronize(backend)
    return nothing
end

# Crank-Nicolson keeps old time levels that only `discretise!(...; time)` advances
_monolithic_type(term::Operator) = term.type
_monolithic_type(term) = _monolithic_type(term.op)
_check_monolithic_term(term) = _monolithic_type(term) isa Time{CrankNicolson} && throw(ArgumentError(
    "CrankNicolson is not supported in a MonolithicSystem; use Time{Euler}"))

# The matrix write keeps its bounds check inside @inbounds kernels: an entry missing from the
# sparsity pattern has index 0 and must fail instead of corrupting memory.
@inline _add_nz!(nzval::AbstractArray{F}, index, v) where {F} = (nzval[index] += F(v); nothing)

@kernel function _monolithic_term!(
    term::TERM, cells, faces, cell_faces, cell_neighbours, cell_nsign, rowptr, colval,
    nzval::AbstractArray{F}, b, row_off, col_off, prev, runtime, rho_prev) where {TERM,F}
    cID = @index(Global)

    @inbounds begin
        row = row_off + cID
        cIndex = spindex(rowptr, colval, row, col_off + cID)
        ac_sum = zero(F)
        b_sum = zero(F)
        for fi in cells.faces_range[cID]
            fID = cell_faces[fi]
            ns = cell_nsign[fi]
            nID = cell_neighbours[fi]
            nIndex = spindex(rowptr, colval, row, col_off + nID)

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
        b[row] += b_sum + F(b_c)
    end
end

@kernel function _monolithic_source!(b::AbstractArray{F}, field, sign, cells, row_off) where {F}
    cID = @index(Global)
    @inbounds b[row_off + cID] += F(sign*field[cID]*cells.volume[cID])
end

# ---------------------------------------------------------------------------
# monolithic_apply_bcs!
#
# Applies boundary conditions to the monolithic block-CSR matrix.
#
# For each equation i and each term in that equation (targeting column block j):
# - BCs_j = bcs_list[j] (the BCs of the field phi_j that this term acts on)
# - BC contributions are routed to block (i, j): diagonal and RHS
#
# This is physically correct: each Laplacian(a_ij, phi_j) uses phi_j's own BCs,
# not the equation's self-field BCs.  Cross-field BC contributions go to the
# off-diagonal block (i, j) at the diagonal position within that block.
# ---------------------------------------------------------------------------
# 4-arg (+ optional time): BCs are read from sub-equations (set at construction time).
# time::Real annotation disambiguates from the 5-arg backward-compat form below.
function monolithic_apply_bcs!(
    sys::MonolithicSystem,
    A_mono,
    b_mono::AbstractVector,
    config,
    time::Real=0.0
)
    bcs_by_eqn = [get_bcs(sys.equations[j]) for j in 1:length(sys.equations)]
    _monolithic_apply_bcs_impl!(sys, A_mono, b_mono, bcs_by_eqn, config, time)
end

# 5/6-arg form: use explicitly supplied BCs. This is required by Newton, where
# the correction equation must use homogeneous BCs even though the nonlinear
# state equation stores the original BCs.
function monolithic_apply_bcs!(
    sys::MonolithicSystem,
    A_mono,
    b_mono::AbstractVector,
    bcs_list,
    config,
    time::Real=0.0
)
    length(bcs_list) == length(sys.equations) ||
        throw(ArgumentError("Expected one BC collection per scalar monolithic equation."))
    _monolithic_apply_bcs_impl!(sys, A_mono, b_mono, bcs_list, config, time)
end

function _monolithic_apply_bcs_impl!(
    sys::MonolithicSystem, A_mono, b_mono::AbstractVector, bcs_by_eqn, config, time=0.0
)
    (; equations, phi_list, n_cells, field_to_idx) = sys
    (; backend, workgroup) = config.hardware
    mesh = phi_list[1].mesh
    (; faces, cells, boundary_cellsID, boundary_cells, boundary_cell_faces_range,
        boundary_cell_faces) = mesh
    nzval, rowptr, colval = _nzval(A_mono), _rowptr(A_mono), _colval(A_mono)
    ndrange = length(boundary_cells)
    ndrange == 0 && return nothing

    bcs_tuples = map(BCs -> BCs isa Tuple ? BCs : Tuple(BCs), bcs_by_eqn)
    for BCs in bcs_tuples, BC in BCs
        _check_monolithic_bc(BC)
        update_user_boundary!(BC, faces, cells, BC.IDs_range, time, config)
    end

    for (i, model_eqn) in enumerate(equations)
        row_off = (i - 1) * n_cells

        for term in model_eqn.model.terms
            j = field_to_idx[objectid(_term_phi(term).values)]
            col_off = (j - 1) * n_cells

            # one work item per boundary cell, as in apply_boundary_conditions!
            kernel! = _sized(_monolithic_bcs!, backend, workgroup, ndrange)
            kernel!(_typed_term(term), bcs_tuples[j], faces, cells, boundary_cellsID, boundary_cells,
                boundary_cell_faces_range, boundary_cell_faces, rowptr, colval, nzval, b_mono,
                row_off, col_off, time)
        end
    end
    KernelAbstractions.synchronize(backend)
    return nothing
end

# periodic conditions write neighbour entries at scalar (not block) row and column indices
_check_monolithic_bc(BC) = BC isa AbstractPeriodic && throw(ArgumentError(
    "$(nameof(typeof(BC))) is not supported in a MonolithicSystem; build the mesh with " *
    "construct_periodic_topology"))

@kernel function _monolithic_bcs!(
    term, BCs, faces, cells, boundary_cellsID, boundary_cells, boundary_cell_faces_range,
    boundary_cell_faces, rowptr, colval, nzval, b, row_off, col_off, time)
    j = @index(Global)

    @inbounds begin
        cellID = boundary_cells[j]
        row = row_off + cellID
        # diagonal of block (i, j)
        zcellID = spindex(rowptr, colval, row, col_off + cellID)
        for k in boundary_cell_faces_range[j]
            fID = boundary_cell_faces[k]
            # cellID is LOCAL (1..n_cells) — needed by Extrapolated to access phi.values[cellID]
            AP, BP = _monolithic_bc(
                BCs, term, colval, rowptr, nzval, cellID, zcellID, cells, faces, fID, time)
            _add_nz!(nzval, zcellID, AP)
            b[row] += BP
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
