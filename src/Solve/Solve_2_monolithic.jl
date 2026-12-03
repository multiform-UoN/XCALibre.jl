export solve_monolithic!, newton_solve!, monolithic_residual!, set_fields!, update_fields!
export apply_monolithic_reference!, MonolithicBlockJacobi, MonolithicSchur, SchurSplit, BlockJacobi
export get_sparse_matrix

function get_sparse_matrix(A_csr)
    csr = hasproperty(A_csr, :parent) ? A_csr.parent : A_csr
    I_row = Vector{Int64}(undef, length(csr.nzval))
    for r in 1:(length(csr.rowptr)-1)
        for i in csr.rowptr[r]:(csr.rowptr[r+1]-1)
            I_row[i] = r
        end
    end
    return sparse(I_row, csr.colval, csr.nzval, size(csr)...)
end

# `preconditioner` (keyword of the monolithic solvers) overrides the field setup, e.g. BlockJacobi()
function _monolithic_solver_setup(config, use_preconditioner, preconditioner=nothing)
    setup = _monolithic_field_setup(config, use_preconditioner, preconditioner)
    # AMG works on one field at a time: precondition each diagonal block with it
    setup.preconditioner isa AMG || return setup
    return (solver=setup.solver, preconditioner=BlockJacobi(setup.preconditioner))
end

function _monolithic_field_setup(config, use_preconditioner, preconditioner)
    config.solvers === nothing && return (solver=Gmres(), preconditioner=preconditioner)
    setup = first(config.solvers)
    setup === nothing && return (solver=Gmres(), preconditioner=preconditioner)
    preconditioner === nothing && use_preconditioner && (preconditioner = setup.preconditioner)
    return (solver=setup.solver, preconditioner=preconditioner)
end

# `previous` is the preconditioner of the last outer/Newton iteration: block preconditioners
# refactorise into its LU objects, keeping the symbolic analysis of the unchanged sparsity
function _monolithic_preconditioner(preconditioner_type, A_op, mesh, config, sys=nothing,
                                    previous=nothing)
    preconditioner_type === nothing && return (M=I, ldiv=false, storage=nothing)
    preconditioner_type isa Union{SchurSplit,BlockJacobi} &&
        return _block_preconditioner(preconditioner_type, A_op, mesh, config, sys, previous)

    P = Preconditioner{typeof(preconditioner_type)}(A_op)
    update_preconditioner!(P, mesh, config)
    return (M=P.P, ldiv=is_ldiv(P), storage=P)
end

function _monolithic_step_stats(ws, iter, res, true_residual, relative_true_residual)
    residuals = ws.stats.residuals
    first_residual = isempty(residuals) ? oftype(res, NaN) : first(residuals)
    return (
        outer_iteration=iter,
        solved=ws.stats.solved,
        gmres_iterations=Krylov.iteration_count(ws),
        first_residual=first_residual,
        final_residual=res,
        true_residual=true_residual,
        relative_true_residual=relative_true_residual,
    )
end

function _safe_inv_scale(v, floor_value)
    return v > floor_value ? inv(v) : one(v)
end

function _equilibrate_csr!(A_csr::SparseMatricesCSR.SparseMatrixCSR, b)
    TF = eltype(A_csr.nzval)
    col_scale = zeros(TF, A_csr.n)
    floor_value = eps(TF)

    @inbounds for row in 1:A_csr.m
        row_norm = zero(TF)
        for nzi in A_csr.rowptr[row]:(A_csr.rowptr[row + 1] - 1)
            row_norm += abs(A_csr.nzval[nzi])
        end
        scale = _safe_inv_scale(row_norm, floor_value)
        b[row] *= scale
        for nzi in A_csr.rowptr[row]:(A_csr.rowptr[row + 1] - 1)
            A_csr.nzval[nzi] *= scale
            col_scale[A_csr.colval[nzi]] += abs(A_csr.nzval[nzi])
        end
    end

    @. col_scale = ifelse(col_scale > floor_value, inv(col_scale), one(TF))
    @inbounds for row in 1:A_csr.m
        for nzi in A_csr.rowptr[row]:(A_csr.rowptr[row + 1] - 1)
            A_csr.nzval[nzi] *= col_scale[A_csr.colval[nzi]]
        end
    end

    return col_scale
end

function _csr_residual_norm(A_csr::SparseMatricesCSR.SparseMatrixCSR, x, b, nzval=A_csr.nzval)
    accum = zero(eltype(x))
    @inbounds for row in 1:A_csr.m
        ax = zero(eltype(x))
        for nzi in A_csr.rowptr[row]:(A_csr.rowptr[row + 1] - 1)
            ax += nzval[nzi] * x[A_csr.colval[nzi]]
        end
        r = ax - b[row]
        accum += r * r
    end
    return sqrt(accum)
end

# Block (i, j) is structurally nonzero when equation i has a term acting on field j. Diagonal
# blocks are always kept: reference rows and Dirichlet rows of an equation with no self term
# (e.g. continuity) write there.
function _monolithic_block_pattern(sys::MonolithicSystem)
    (; equations, n_vars, field_to_idx) = sys
    active = falses(n_vars, n_vars)
    for i in 1:n_vars
        active[i, i] = true
        for term in equations[i].model.terms
            active[i, field_to_idx[objectid(_term_phi(term).values)]] = true
        end
    end
    return active
end

function _build_monolithic_sparsity(n_vars, n_cells, mesh, TF, active=trues(n_vars, n_vars))
    I_idx = Int[]
    J_idx = Int[]
    for i in 1:n_vars, j in 1:n_vars
        active[i, j] || continue
        row_off = (i - 1) * n_cells
        col_off = (j - 1) * n_cells
        for cID in 1:n_cells
            push!(I_idx, row_off + cID)
            push!(J_idx, col_off + cID)
            cell = mesh.cells[cID]
            for fi in cell.faces_range
                nb = mesh.cell_neighbours[fi]
                push!(I_idx, row_off + cID)
                push!(J_idx, col_off + nb)
            end
        end
    end

    N = n_vars * n_cells
    A_sparse = sparse(I_idx, J_idx, zeros(TF, length(I_idx)), N, N)
    return SparseMatrixCSR(A_sparse)
end

"""
    BlockJacobi(block=nothing)

Selects `MonolithicBlockJacobi` with `block` as the solver of each field block: `nothing` for a
sparse LU or `AMG(...)` for one multigrid V-cycle,
which needs far less memory on large meshes. Passing `preconditioner=AMG(...)` to the monolithic
solvers is `BlockJacobi(AMG(...))`.
"""
struct BlockJacobi{B}
    block::B
    BlockJacobi(block=nothing) = (b = _check_block_solver(block); new{typeof(b)}(b))
end

_check_block_solver(::Nothing) = nothing
_check_block_solver(a::AMG) = (_check_amg_solver(a, Bicgstab()); a)
_check_block_solver(b) = throw(ArgumentError(
    "a monolithic block solver is nothing (sparse LU) or AMG(...), not $(typeof(b))"))

# GMRES and BiCGStab need a fixed linear preconditioner. The scaled coarse correction depends on
# the right-hand side, so it is switched off; an Iterative coarse solve is refused.
function _linear_amg(a::AMG)
    _check_amg_solver(a, Bicgstab())
    a.native.scale_correction || return a
    (; coarse, fuse) = a.native
    native = NativeAMG(; coarse, scale_correction=false, fuse)
    linear = AMG(a.coarsening; smoother=a.smoother, sweeps=a.sweeps, coarsest=a.coarsest,
        refresh=a.refresh, native)
    return _with_storage(linear, _amg_storage(a))
end

# one V-cycle of AMG on a diagonal block, applied with `\`; built on the CPU
struct AMGBlock{W,S,M}
    workspace::W
    solver::S
    A::M
end
LinearAlgebra.issuccess(::AMGBlock) = true
Base.:\(F::AMGBlock, x::AbstractVector) =
    amg_apply_preconditioner!(similar(x), F.workspace.hierarchy, F.solver, x)

const _BLOCK_CONFIG = (hardware=(backend=CPU(), workgroup=1024),)

# `previous` keeps the aggregates, and the coarse levels for `refresh` updates (see AMG), while the
# sparsity pattern is unchanged: a Schur complement may drop entries that cancel
_block_solver(::Nothing, B, previous=nothing) = _lu(B, previous)
function _block_solver(amg::AMG, B, previous=nothing)
    solver = _linear_amg(amg)
    isdiag(B) && return _lu(B, nothing)
    A = _wrap_sparse(B)
    reuse = previous isa AMGBlock && previous.solver == solver &&
        _rowptr(previous.A) == _rowptr(A) && _colval(previous.A) == _colval(A)
    ws = reuse ? previous.workspace : _workspace(solver, zeros(eltype(B), size(B, 1)),
        _index_type(A); solver=Bicgstab())
    try
        update!(ws, A, solver, _BLOCK_CONFIG)
    catch e
        # blocks that cannot be coarsened (ArgumentError) or have a singular coarse operator
        e isa Union{ArgumentError,SingularException} || rethrow()
        @warn "AMG setup failed on a monolithic block; using a sparse LU" exception=e maxlog=1
        return _lu(B, nothing)
    end
    return AMGBlock(ws, solver, A)
end

"""
    MonolithicBlockJacobi(A_csr, n_vars, n_cells; block=nothing)

Field-split (block-Jacobi) preconditioner of a monolithic matrix: an exact sparse LU of each
diagonal block (i, i), or an AMG V-cycle with `block=AMG(...)`, applied with `ldiv!`. A block whose
LU fails, or with a zero on its diagonal under AMG, such as the zero pressure block
of a saddle-point system, uses the inverse of its diagonal (identity where that is zero), so for
Stokes-type systems this is a velocity-only preconditioner: use `MonolithicSchur` there. CPU only.

Select it with `preconditioner=BlockJacobi()` or `BlockJacobi(AMG())` in `solve_monolithic!` or
`newton_solve!`.
"""
struct MonolithicBlockJacobi{R,F}
    ranges::R
    factors::F
end

# numeric refactorisation into the previous LU (same pattern: UMFPACK keeps the symbolic
# analysis); a fresh LU when there is none or the pattern changed
_lu(B, previous) = lu(B; check=false)
function _lu(B, previous::SparseArrays.UMFPACK.UmfpackLU)
    size(previous) == size(B) || return lu(B; check=false)
    try
        return lu!(previous, B; check=false)
    catch
        return lu(B; check=false)
    end
end

function _block_factor(B, previous=nothing, block=nothing)
    d = Vector(diag(B))
    if block === nothing || !any(iszero, d)
        F = _block_solver(block, B, previous)
        issuccess(F) && return F
    end
    return Diagonal(map(x -> iszero(x) ? one(x) : x, d))
end

function MonolithicBlockJacobi(A_csr::SparseMatricesCSR.SparseMatrixCSR, n_vars, n_cells;
                               block=nothing, previous=nothing)
    A = get_sparse_matrix(A_csr)
    ranges = [((i - 1) * n_cells + 1):(i * n_cells) for i in 1:n_vars]
    old = previous isa MonolithicBlockJacobi && previous.ranges == ranges ?
        previous.factors : ntuple(_ -> nothing, n_vars)
    factors = Tuple(_block_factor(A[r, r], old[i], block) for (i, r) in enumerate(ranges))
    return MonolithicBlockJacobi(ranges, factors)
end

function LinearAlgebra.ldiv!(y::AbstractVector, P::MonolithicBlockJacobi, x::AbstractVector)
    for (r, F) in zip(P.ranges, P.factors)
        y[r] .= F \ x[r]
    end
    return y
end

"""
    SchurSplit(fields...; approximation=:auto, viscosity=nothing, primary=nothing, schur=nothing)

Selects `MonolithicSchur` with `fields` (scalar fields of the system, or their block indices) as
the constraint fields, e.g. `SchurSplit(p; viscosity=nu)` for Stokes. Without fields
they are picked automatically (see `MonolithicSchur`). `approximation`
sets S: `:mass` (C + V/μ), `:diag` (SIMPLE), `:rowsum` (SIMPLEC) or `:auto`. `viscosity` (number,
`ConstantScalar`, `ScalarField` or vector of cell values) is needed by `:mass` and by `:auto` to
choose it; without it `:auto` is `:diag`.

`primary` and `schur` are the solvers of the primary block and of S: `nothing` for a sparse LU or
`AMG(...)` for one V-cycle. AMG on the primary block suits elliptic fields that are weakly coupled to
each other (Stokes velocity); strongly coupled ones, such as velocity and stress, need the LU.
"""
struct SchurSplit{F<:Tuple,V,P,S}
    fields::F
    approximation::Symbol
    viscosity::V
    primary::P
    schur::S
end
SchurSplit(fields...; approximation=:auto, viscosity=nothing, primary=nothing, schur=nothing) =
    SchurSplit(fields, approximation, viscosity, _check_block_solver(primary),
        _check_block_solver(schur))

"""
    MonolithicSchur(A_csr, n_vars, n_cells, schur_blocks)

Block upper-triangular Schur-complement preconditioner of a monolithic saddle-point system. The
unknowns are split into primary fields (velocity, stresses, displacement) and constraint fields
(`schur_blocks`, e.g. pressure), with blocks A (primary), Bᵀ (primary rows, constraint columns),
B and C (constraint rows):

    P = [A  Bᵀ]
        [0  S ]

A is factorised exactly (sparse LU of the whole primary block, including the coupling between
primary fields; an AMG V-cycle with `primary_solver=AMG(...)`) and S, an approximation of the Schur complement C - B A⁻¹ Bᵀ, is assembled and
factorised (an AMG V-cycle with `schur_solver=AMG(...)`). With an exact S, GMRES on P⁻¹ converges in two iterations, so the iteration count
measures the quality of S (`approximation`):

- `:diag`: S = C - B diag(A)⁻¹ Bᵀ (SIMPLE); `:rowsum`: absolute row sums of A (SIMPLEC).
- `:mass`: S = C ± diag(V/μ), the pressure mass matrix over the viscosity (`viscosity`, `volumes`
  of the cells), with the sign of -B A⁻¹ Bᵀ. Collocated gradient and divergence miss the
  checkerboard modes: B A⁻¹ Bᵀ ≈ M/μ on smooth modes and ≈ 0 on checkerboards, where S ≈ C. When
  C scales like h²/μ (Brezzi-Pitkäranta, Rhie-Chow V/a_P in viscous flow), C + M/μ is spectrally
  equivalent to S uniformly in h and the iteration count does not grow with refinement; with a
  weaker C it is worse than `:diag`. Rows of the constraint block without coupling (reference
  rows) get no mass. For steady (Stokes-like) primary blocks: a time or reaction term in A needs
  a Cahouet-Chabard S, not implemented.
- `:auto`: `:mass` when `viscosity` is given and the stabilisation is h²-scaled, median of
  |C_ii| μ/V_i ≥ `SCHUR_MASS_RATIO` (= 4α for ε = αh² on a Cartesian mesh), otherwise `:diag`.

A singular S (a pressure without a reference row or gauge) is shifted by 1e-10 of its largest
diagonal entry. CPU only.

Automatic selection (`SchurSplit()`): a field block is a constraint block when its
diagonal block is weaker than its coupling, mean row sum of |A_ii| < mean row sum of |A_ij|, j ≠ i
(the pressure row of Stokes: a small stabilisation against the divergence).
"""
struct MonolithicSchur{FA,FS,M,V}
    primary::Vector{Int}
    schur::Vector{Int}
    approximation::Symbol
    FA::FA
    FS::FS
    Bt::M
    xp::V
    xs::V
end

function MonolithicSchur(A_csr::SparseMatricesCSR.SparseMatrixCSR, n_vars, n_cells, schur_blocks;
                         approximation=:diag, viscosity=nothing, volumes=nothing,
                         primary_solver=nothing, schur_solver=nothing, previous=nothing)
    isempty(schur_blocks) && throw(ArgumentError("Schur preconditioner: no constraint field"))
    length(schur_blocks) < n_vars || throw(ArgumentError("Schur preconditioner: no primary field"))
    A = get_sparse_matrix(A_csr)
    block(i) = ((i - 1) * n_cells + 1):(i * n_cells)
    schur = reduce(vcat, collect(block(i)) for i in sort(collect(schur_blocks)))
    primary = reduce(vcat, collect(block(i)) for i in 1:n_vars if i ∉ schur_blocks)

    App = A[primary, primary]
    Bt = A[primary, schur]
    B = A[schur, primary]
    C = A[schur, schur]
    if approximation === :auto
        approximation = _schur_mass_applies(C, B, viscosity, volumes, length(schur_blocks)) ?
            :mass : :diag
    end
    S = if approximation === :mass
        (viscosity === nothing || volumes === nothing) && throw(ArgumentError(
            "Schur approximation :mass needs the viscosity and the cell volumes"))
        _schur_mass(C, B, App, Bt, viscosity, volumes, length(schur_blocks))
    elseif approximation === :diag
        C - B * Diagonal(map(_safe_inv_diag, diag(App))) * Bt
    elseif approximation === :rowsum
        C - B * Diagonal(map(_safe_inv_diag, vec(sum(abs, App; dims=2)))) * Bt
    else
        throw(ArgumentError("Schur approximation :$approximation (valid: :auto, :mass, :diag, :rowsum)"))
    end

    reuse = previous isa MonolithicSchur && previous.schur == schur &&
        previous.approximation === approximation
    FA = _block_solver(primary_solver, App, reuse ? previous.FA : nothing)
    issuccess(FA) || throw(ArgumentError(
        "Schur preconditioner: the primary block is singular; check the constraint fields"))
    FS = _block_solver(schur_solver, S, reuse ? previous.FS : nothing)
    if !issuccess(FS)
        shift = 1e-10 * maximum(abs, diag(S); init=one(eltype(S)))
        FS = lu(S + shift * I)
    end
    TF = eltype(A)
    return MonolithicSchur(primary, schur, approximation, FA, FS, Bt, zeros(TF, length(primary)), zeros(TF, length(schur)))
end

_safe_inv_diag(d) = iszero(d) ? one(d) : inv(d)

# median |C_ii| μ/V_i above which the pressure stabilisation counts as h²-scaled (ε ≥ h²/40)
const SCHUR_MASS_RATIO = 0.1

_cell_values(mu::Number, n) = fill(float(mu), n)
_cell_values(mu::ConstantScalar, n) = fill(float(mu.values), n)
_cell_values(mu::ScalarField, n) = Vector(mu.values)
_cell_values(mu::AbstractVector, n) = Vector(mu)

# V/μ on the constraint rows (one copy per constraint block), zero on uncoupled (reference) rows
function _schur_mass_diagonal(B, viscosity, volumes, n_blocks)
    n = length(volumes)
    m = repeat(Vector(volumes) ./ _cell_values(viscosity, n), n_blocks)
    coupled = vec(sum(abs, B; dims=2)) .> 0
    return m .* coupled
end

function _schur_mass_applies(C, B, viscosity, volumes, n_blocks)
    (viscosity === nothing || volumes === nothing) && return false
    m = _schur_mass_diagonal(B, viscosity, volumes, n_blocks)
    ratios = [abs(C[i, i]) / m[i] for i in eachindex(m) if m[i] > 0]
    isempty(ratios) && return false
    return sort!(ratios)[(length(ratios) + 1) ÷ 2] >= SCHUR_MASS_RATIO
end

function _schur_mass(C, B, App, Bt, viscosity, volumes, n_blocks)
    m = _schur_mass_diagonal(B, viscosity, volumes, n_blocks)
    # sign of -B A⁻¹ Bᵀ relative to C, from its SIMPLE estimate
    simple = -sum(diag(B * Diagonal(map(_safe_inv_diag, diag(App))) * Bt))
    return C + (simple < 0 ? -1 : 1) * Diagonal(m)
end

function LinearAlgebra.ldiv!(y::AbstractVector, P::MonolithicSchur, x::AbstractVector)
    P.xs .= P.FS \ x[P.schur]
    P.xp .= x[P.primary] .- P.Bt * P.xs
    y[P.primary] .= P.FA \ P.xp
    y[P.schur] .= P.xs
    return y
end

# blocks whose diagonal block is weaker than their coupling to other fields
function _auto_schur_blocks(A_csr, n_vars, n_cells)
    self = zeros(n_vars); coupling = zeros(n_vars)
    @inbounds for row in 1:A_csr.m
        i = (row - 1) ÷ n_cells + 1
        for nzi in A_csr.rowptr[row]:(A_csr.rowptr[row + 1] - 1)
            j = (A_csr.colval[nzi] - 1) ÷ n_cells + 1
            v = abs(A_csr.nzval[nzi])
            i == j ? (self[i] += v) : (coupling[i] += v)
        end
    end
    blocks = [i for i in 1:n_vars if self[i] < coupling[i]]
    isempty(blocks) && throw(ArgumentError(
        "Schur preconditioner: no field block is weaker than its coupling; name the constraint " *
        "fields with SchurSplit(p, ...)"))
    return blocks
end

_schur_block_index(sys, i::Integer) = i
_schur_block_index(sys, phi) = sys.field_to_idx[objectid(phi.values)]

function _block_preconditioner(kind::BlockJacobi, A_op, mesh, config, sys=nothing, previous=nothing)
    n_cells = length(mesh.cells)
    A_csr = parent(A_op)
    P = MonolithicBlockJacobi(A_csr, size(A_csr, 1) ÷ n_cells, n_cells; block=kind.block, previous)
    return (M=P, ldiv=true, storage=P)
end

function _block_preconditioner(kind::SchurSplit, A_op, mesh, config, sys=nothing, previous=nothing)
    A_csr = parent(A_op)
    n_cells = length(mesh.cells)
    n_vars = size(A_csr, 1) ÷ n_cells
    blocks = isempty(kind.fields) ? _auto_schur_blocks(A_csr, n_vars, n_cells) :
        [_schur_block_index(sys, f) for f in kind.fields]
    volumes = kind.viscosity === nothing ? nothing : [c.volume for c in mesh.cells]
    P = MonolithicSchur(A_csr, n_vars, n_cells, blocks; approximation=kind.approximation,
        viscosity=kind.viscosity, volumes, primary_solver=kind.primary, schur_solver=kind.schur,
        previous)
    return (M=P, ldiv=true, storage=P)
end

"""
    assemble_monolithic_system(sys::MonolithicSystem, bcs_list, config) -> (A_csr, b_mono)
"""
function assemble_monolithic_system(sys::MonolithicSystem, bcs_list, config)
    (; equations, phi_list, n_vars, n_cells, field_to_idx) = sys
    mesh = phi_list[1].mesh
    TF = _get_float(mesh)

    A_csr = _build_monolithic_sparsity(n_vars, n_cells, mesh, TF, _monolithic_block_pattern(sys))
    N = n_vars * n_cells
    b_mono = zeros(TF, N)

    monolithic_discretise!(sys, A_csr, b_mono, config)
    # Read BCs from the equations by default. An explicit list is significant:
    # Newton uses it to assemble homogeneous correction equations.
    if bcs_list === nothing
        monolithic_apply_bcs!(sys, A_csr, b_mono, config)
    else
        monolithic_apply_bcs!(sys, A_csr, b_mono, bcs_list, config)
    end

    return A_csr, b_mono
end

function _monolithic_reference_row(sys::MonolithicSystem, field_index::Integer, cellID::Integer)
    @assert 1 <= field_index <= sys.n_vars "Invalid monolithic field index $field_index"
    @assert 1 <= cellID <= sys.n_cells "Invalid reference cell $cellID"
    return (field_index - 1) * sys.n_cells + cellID
end

function _monolithic_reference_row(sys::MonolithicSystem, phi, cellID::Integer)
    field_index = sys.field_to_idx[objectid(phi.values)]
    return _monolithic_reference_row(sys, field_index, cellID)
end

"""
    apply_monolithic_reference!(A, b, sys, field_index_or_field, value, cellID)

Apply an exact Dirichlet row to one scalar block of a monolithic system.  This is
the pressure gauge fix for block Stokes systems; applying `setReference!` to the
standalone pressure equation does not affect the freshly assembled monolithic
matrix.
"""
function apply_monolithic_reference!(A_csr::SparseMatricesCSR.SparseMatrixCSR, b, sys::MonolithicSystem,
                                     field_index::Integer, value, cellID::Integer)
    row = _monolithic_reference_row(sys, field_index, cellID)
    @inbounds begin
        for nzi in A_csr.rowptr[row]:(A_csr.rowptr[row + 1] - 1)
            A_csr.nzval[nzi] = zero(eltype(A_csr.nzval))
        end
        diag = spindex(A_csr.rowptr, A_csr.colval, row, row)
        @assert diag > 0 "Diagonal entry not found while applying monolithic reference at row $row"
        A_csr.nzval[diag] = one(eltype(A_csr.nzval))
        b[row] = value
    end
    return nothing
end

function apply_monolithic_reference!(A_csr::SparseMatricesCSR.SparseMatrixCSR, b, sys::MonolithicSystem,
                                     phi, value, cellID::Integer)
    field_index = sys.field_to_idx[objectid(phi.values)]
    return apply_monolithic_reference!(A_csr, b, sys, field_index, value, cellID)
end

function _apply_reference_argument!(A_csr, b, sys, reference)
    reference === nothing && return nothing
    if reference isa Tuple && length(reference) == 3
        field, value, cellID = reference
        apply_monolithic_reference!(A_csr, b, sys, field, value, cellID)
    else
        for ref in reference
            field, value, cellID = ref
            apply_monolithic_reference!(A_csr, b, sys, field, value, cellID)
        end
    end
    return nothing
end

function extract_global_vector(sys::MonolithicSystem)
    (; phi_list, n_vars, n_cells) = sys
    TF = _get_float(phi_list[1].mesh)
    N = n_vars * n_cells
    x = zeros(TF, N)
    for (i, phi) in enumerate(phi_list)
        row_off = (i - 1) * n_cells
        x[row_off+1:row_off+n_cells] .= phi.values  # bulk copy into raw LA vector
    end
    return x
end

function update_fields!(sys::MonolithicSystem, x, scale=one(eltype(x)))
    (; phi_list, n_cells) = sys
    for (i, phi) in enumerate(phi_list)
        row_off = (i - 1) * n_cells
        delta = view(x, row_off+1:row_off+n_cells)
        @. phi.values += scale * delta
    end
end

function set_fields!(sys::MonolithicSystem, x)
    (; phi_list, n_cells) = sys
    for (i, phi) in enumerate(phi_list)
        row_off = (i - 1) * n_cells
        phi.values .= x[row_off+1:row_off+n_cells]  # bulk copy from raw LA vector
    end
end

"""
    monolithic_residual!(r_mono, sys::MonolithicSystem, bcs_list, config)
"""
function monolithic_residual!(r_mono, sys::MonolithicSystem, bcs_list, config)
    A_csr, b_mono = assemble_monolithic_system(sys, bcs_list, config)
    x_mono = extract_global_vector(sys)
    r_mono .= A_csr * x_mono .- b_mono
    return r_mono
end

"""
    solve_monolithic!(sys::MonolithicSystem, config; kwargs...)

No-bcs_list overload — BCs are read directly from each sub-equation stored in `sys`.
Use after constructing with `MonolithicSystem([U_eqn, h_eqn], [U, h])` which auto-decomposes
VectorModel equations and stores projected BCs inside the sub-equations.
"""
solve_monolithic!(sys::MonolithicSystem, config; kwargs...) =
    solve_monolithic!(sys, nothing, config; kwargs...)

"""
    solve_monolithic!(sys::MonolithicSystem, bcs_list, config)
"""
function solve_monolithic!(
    sys::MonolithicSystem, bcs_list, config;
    reference=nothing, diagnostics=false, use_preconditioner=false, preconditioner=nothing,
    equilibrate=false, itmax=5000, atol=1e-12, rtol=1e-10
)
    (; hardware, runtime) = config
    TF = _get_float(sys.phi_list[1].mesh)
    iterations = runtime.iterations
    N = sys.n_vars * sys.n_cells
    mesh = sys.phi_list[1].mesh

    b_mono = zeros(TF, N)
    # Heuristic: use the solver from the first field for the monolithic system.
    # Monolithic preconditioning is opt-in because scalar field preconditioners
    # are not automatically good preconditioners for saddle-point block systems.
    # Some low-level unit tests construct a minimal Configuration with no
    # per-field solver setup; GMRES with no preconditioner is the safest default.
    setup = _monolithic_solver_setup(config, use_preconditioner, preconditioner)
    solver_type = setup.solver
    ws = _workspace(solver_type, b_mono)

    res = TF(NaN)
    stats_history = []
    precon_storage = nothing
    for iter in 1:iterations
        A_csr, b_mono = assemble_monolithic_system(sys, bcs_list, config)
        _apply_reference_argument!(A_csr, b_mono, sys, reference)

        original_nzval = diagnostics && equilibrate ? copy(A_csr.nzval) : nothing
        original_b = diagnostics && equilibrate ? copy(b_mono) : nothing
        col_scale = equilibrate ? _equilibrate_csr!(A_csr, b_mono) : nothing

        A_op = SparseXCSR(A_csr)
        precon = _monolithic_preconditioner(setup.preconditioner, A_op, mesh, config, sys,
                                            precon_storage)
        precon_storage = precon.storage
        x0 = extract_global_vector(sys)
        krylov_x0 = equilibrate ? x0 ./ col_scale : x0

        krylov_solve!(
            ws, A_op, b_mono, krylov_x0;
            M=precon.M, ldiv=precon.ldiv, atol=atol, rtol=rtol,
            itmax=itmax, history=true
        )

        if !ws.stats.solved
            @warn "Monolithic $(typeof(solver_type)) iter=$iter: did not converge (niter=$(Krylov.iteration_count(ws)))"
        end

        x_solution = equilibrate ? col_scale .* ws.x : ws.x
        set_fields!(sys, x_solution)
        res = isempty(ws.stats.residuals) ? TF(NaN) : TF(ws.stats.residuals[end])
        if diagnostics
            true_b = original_b === nothing ? b_mono : original_b
            true_nzval = original_nzval === nothing ? A_csr.nzval : original_nzval
            true_residual = _csr_residual_norm(A_csr, x_solution, true_b, true_nzval)
            relative_true_residual = true_residual / max(norm(true_b), eps(TF))
            push!(stats_history, _monolithic_step_stats(ws, iter, res, true_residual, relative_true_residual))
        end
    end

    return diagnostics ? (residual=res, linear=stats_history) : res
end

function _foreach_reference(f, reference)
    reference === nothing && return nothing
    if reference isa Tuple && length(reference) == 3
        f(reference)
    else
        foreach(f, reference)
    end
    return nothing
end

function _apply_newton_reference_residual!(r, sys, reference)
    _foreach_reference(reference) do ref
        field, value, cellID = ref
        row = _monolithic_reference_row(sys, field, cellID)
        phi = field isa Integer ? sys.phi_list[field] : field
        r[row] = phi.values[cellID] - value
    end
    return nothing
end

function _apply_newton_reference_step!(A_csr, b, r, sys, reference)
    _foreach_reference(reference) do ref
        field, _, cellID = ref
        row = _monolithic_reference_row(sys, field, cellID)
        apply_monolithic_reference!(A_csr, b, sys, field, -r[row], cellID)
    end
    return nothing
end

"""
    newton_solve!(sys::MonolithicSystem, [bcs_list], config; kwargs...)

Solve a CPU monolithic block system with assembled Newton linearisation.
`equilibrate=true` row/column-scales each correction system; `preconditioner=BlockJacobi()`
uses `MonolithicBlockJacobi` (exact LU of each field block; V-cycles with `BlockJacobi(AMG())`), and `SchurSplit(p)`
uses `MonolithicSchur` (saddle-point systems) for the Krylov solve.
Operators explicitly bound to another scalar field are routed to the
corresponding off-diagonal block. General multivariate nonlinear maps and GPU
linearisation are not yet supported.
"""
newton_solve!(sys::MonolithicSystem, config; kwargs...) =
    newton_solve!(sys, nothing, config; kwargs...)

function newton_solve!(
    sys::MonolithicSystem, bcs_list, config;
    tol=1e-8, maxiter=config.runtime.iterations, damping=1.0,
    susp=false, ad_backend=:forwarddiff, verbose=false,
    reference=nothing, use_preconditioner=false, preconditioner=nothing, equilibrate=false,
    itmax=5000, atol=1e-12, rtol=1e-10, fail_on_linear_failure=false
)
    0 < damping <= 1 ||
        throw(ArgumentError("damping must satisfy 0 < damping <= 1."))
    (; n_vars, n_cells) = sys
    TF = _get_float(sys.phi_list[1].mesh)
    history = TF[]
    linear_iterations = Int[]
    converged = false
    N = n_vars * n_cells
    active_bcs = bcs_list === nothing ?
        [get_bcs(eqn) for eqn in sys.equations] : bcs_list
    length(active_bcs) == length(sys.equations) ||
        throw(ArgumentError("Expected one BC collection per scalar monolithic equation."))

    # Heuristic: use the solver from the first field for the monolithic system.
    setup = _monolithic_solver_setup(config, use_preconditioner, preconditioner)
    solver_type = setup.solver
    ws = _workspace(solver_type, zeros(TF, N))
    r_mono = zeros(TF, N)
    precon_storage = nothing

    for iter in 1:maxiter
        # 1. Linearize all equations
        lin_eqns = []
        lin_bcs = []
        for (i, eqn) in enumerate(sys.equations)
            # Differentiate equation i w.r.t its self-field AND all other fields
            other_fields = filter(phi -> objectid(phi.values) != objectid(get_phi(eqn).values), sys.phi_list)

            new_bcs, lin_eqn, _ = linearize_physics(active_bcs[i], eqn, other_fields;
                                                     susp=susp, ad_backend=ad_backend)
            push!(lin_eqns, _with_bcs(lin_eqn, new_bcs))
            push!(lin_bcs, new_bcs)
        end
        lin_sys = MonolithicSystem(Vector{ModelEquation}(lin_eqns), sys.phi_list)

        # 2. Evaluate Exact Global Residual
        monolithic_residual!(r_mono, lin_sys, lin_bcs, config)
        _apply_newton_reference_residual!(r_mono, lin_sys, reference)
        rnorm = norm(r_mono)

        push!(history, TF(rnorm))
        verbose && @info "Monolithic Newton iteration $iter" residual=rnorm
        if rnorm <= tol
            converged = true
            break
        end

        # 3. Assemble Homogeneous Jacobian (for correction step J * dx = -R)
        homo_bcs_list = [homogeneous(bcs) for bcs in lin_bcs]
        A_homo, b_homo = assemble_monolithic_system(lin_sys, homo_bcs_list, config)
        @. b_homo = -r_mono
        _apply_newton_reference_step!(A_homo, b_homo, r_mono, lin_sys, reference)
        # row/column equilibration of the correction system (fields of very different scale,
        # e.g. Biot); the step is mapped back with the column scale below
        col_scale = equilibrate ? _equilibrate_csr!(A_homo, b_homo) : nothing

        # 4. Solve the linear system
        A_op = SparseXCSR(A_homo)
        precon = _monolithic_preconditioner(setup.preconditioner, A_op, sys.phi_list[1].mesh, config,
                                            sys, precon_storage)
        precon_storage = precon.storage
        # Using a very tight inner tolerance for the Newton step
        krylov_solve!(
            ws, A_op, b_homo;
            M=precon.M, ldiv=precon.ldiv, atol=atol, rtol=rtol,
            itmax=itmax, history=true
        )

        push!(linear_iterations, Krylov.iteration_count(ws))
        if !ws.stats.solved
            message = "Monolithic Newton inner $(typeof(solver_type)) did not converge (niter=$(Krylov.iteration_count(ws)))"
            if fail_on_linear_failure
                error(message)
            else
                @warn message
            end
        end

        # 5. Update Fields
        dx = equilibrate ? col_scale .* ws.x : ws.x
        update_fields!(sys, dx, damping)
    end

    return (converged=converged, iterations=length(history), residuals=history,
            linear_iterations=linear_iterations)
end
