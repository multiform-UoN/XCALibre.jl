export MonolithicBlockJacobi, MonolithicSchur, SchurSplit, BlockJacobi

# Field-split preconditioners of a MonolithicSystem. The blocks are extracted on the host from the
# CSR matrix; AMG hierarchies are then built and applied on the backend of the matrix, while sparse
# LU needs the CPU. Distributed meshes use PETSc's fieldsplit instead (Distribute_10_monolithic.jl).

"""
    BlockJacobi(block=nothing)

Selects `MonolithicBlockJacobi` with `block` as the solver of each field block: `nothing` for a
sparse LU or `AMG(...)` for one multigrid V-cycle,
which needs far less memory on large meshes. Passing `preconditioner=AMG(...)` to the monolithic
solvers is `BlockJacobi(AMG(...))`.
"""
struct BlockJacobi{B} <: PreconditionerType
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

# one V-cycle of AMG on a block, applied with `\`
struct AMGBlock{W,S,M}
    workspace::W
    solver::S
    A::M
end
Base.:\(F::AMGBlock, x::AbstractVector) =
    amg_apply_preconditioner!(similar(x), F.workspace.hierarchy, F.solver, x)

_factorised(F) = issuccess(F)
_factorised(::Union{AMGBlock,Diagonal}) = true

const _CPU_HARDWARE = (backend=CPU(), workgroup=1024)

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

# inverse-diagonal fallback, identity where the diagonal is zero
_diagonal_block(d, backend) = Diagonal(adapt(backend, map(x -> iszero(x) ? one(x) : x, Vector(d))))

# solver of a host CSC block: sparse LU (`nothing`) or an AMG V-cycle
_block_solver(::Nothing, B, hardware, previous=nothing) =
    hardware.backend isa CPU ? _lu(B, previous) : throw(ArgumentError(
        "a monolithic block solved by sparse LU needs the CPU backend; use AMG(...) on a GPU"))

# `previous` keeps the aggregates, and the coarse levels for `refresh` updates (see AMG), while the
# sparsity pattern is unchanged: a Schur complement may drop entries that cancel
function _block_solver(amg::AMG, B, hardware, previous=nothing)
    solver = _linear_amg(amg)
    isdiag(B) && return _diagonal_block(diag(B), hardware.backend)
    reuse = previous isa AMGBlock && previous.solver == solver &&
        previous.A.colptr == B.colptr && previous.A.rowval == B.rowval
    A = ModelFramework._build_A(hardware.backend, findnz(B)..., size(B, 1))
    ws = reuse ? previous.workspace : _workspace(solver,
        KernelAbstractions.zeros(hardware.backend, eltype(B), size(B, 1)), _index_type(A);
        solver=Bicgstab())
    try
        update!(ws, A, solver, (; hardware))
    catch e
        # blocks that cannot be coarsened (ArgumentError) or have a singular coarse operator
        e isa Union{ArgumentError,SingularException} && hardware.backend isa CPU || rethrow()
        @warn "AMG setup failed on a monolithic block; using a sparse LU" exception=e maxlog=1
        return _lu(B, nothing)
    end
    return AMGBlock(ws, solver, B)
end

"""
    MonolithicBlockJacobi(A, n_vars; block=nothing)

Field-split (block-Jacobi) preconditioner of a monolithic matrix: an exact sparse LU of each
diagonal block (i, i), or an AMG V-cycle with `block=AMG(...)`, applied with `ldiv!`. A block whose
LU fails, or with a zero on its diagonal under AMG, such as the zero pressure block
of a saddle-point system, uses the inverse of its diagonal (identity where that is zero), so for
Stokes-type systems this is a velocity-only preconditioner: use `MonolithicSchur` there.

Select it with `preconditioner=BlockJacobi()` or `BlockJacobi(AMG())` in `solve_monolithic!` or
`newton_solve!`.
"""
struct MonolithicBlockJacobi{R,F}
    ranges::R
    factors::F
end

function _block_factor(B, block, hardware, previous=nothing)
    d = diag(B)
    if block === nothing || !any(iszero, d)
        F = _block_solver(block, B, hardware, previous)
        _factorised(F) && return F
    end
    return _diagonal_block(d, hardware.backend)
end

function MonolithicBlockJacobi(A_mono, n_vars::Integer; block=nothing, hardware=_CPU_HARDWARE, previous=nothing)
    A = get_sparse_matrix(A_mono)
    n_cells = size(A, 1) ÷ n_vars
    ranges = [field_rows(n_vars, n_cells, i) for i in 1:n_vars]
    old(i) = previous isa MonolithicBlockJacobi ? previous.factors[i] : nothing
    factors = Tuple(_block_factor(A[r, r], block, hardware, old(i)) for (i, r) in enumerate(ranges))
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
struct SchurSplit{F<:Tuple,V,P,S} <: PreconditionerType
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
    MonolithicSchur(A, n_vars, schur_blocks)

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
diagonal entry.

Automatic selection (`SchurSplit()`): a field block is a constraint block when its
diagonal block is weaker than its coupling, mean row sum of |A_ii| < mean row sum of |A_ij|, j ≠ i
(the pressure row of Stokes: a small stabilisation against the divergence).
"""
struct MonolithicSchur{I,FA,FS,M,V}
    primary::I
    schur::I
    approximation::Symbol
    FA::FA
    FS::FS
    A::M        # the monolithic matrix, whose product gives Bᵀ xs
    work::V
    product::V
end

function MonolithicSchur(A_mono, n_vars::Integer, schur_blocks; approximation=:diag, viscosity=nothing,
                         volumes=nothing, primary_solver=nothing, schur_solver=nothing,
                         hardware=_CPU_HARDWARE, previous=nothing)
    isempty(schur_blocks) && throw(ArgumentError("Schur preconditioner: no constraint field"))
    length(schur_blocks) < n_vars || throw(ArgumentError("Schur preconditioner: no primary field"))
    A = get_sparse_matrix(A_mono)
    N = size(A, 1)
    # grouped by field, as the cell volumes are repeated below
    rows(blocks) = reduce(vcat, [collect(field_rows(n_vars, N ÷ n_vars, i)) for i in blocks])
    schur = rows(sort(collect(schur_blocks)))
    primary = rows(setdiff(1:n_vars, schur_blocks))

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

    reuse = previous isa MonolithicSchur && previous.approximation === approximation
    FA = _block_solver(primary_solver, App, hardware, reuse ? previous.FA : nothing)
    _factorised(FA) || throw(ArgumentError(
        "Schur preconditioner: the primary block is singular; check the constraint fields"))
    FS = _block_solver(schur_solver, S, hardware, reuse ? previous.FS : nothing)
    if !_factorised(FS)
        shift = 1e-10 * maximum(abs, diag(S); init=one(eltype(S)))
        FS = lu(S + shift * I)
    end
    (; backend) = hardware
    work, product = (KernelAbstractions.zeros(backend, eltype(A), N) for _ in 1:2)
    return MonolithicSchur(adapt(backend, primary), adapt(backend, schur), approximation, FA, FS,
        A_mono, work, product)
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
    (; primary, schur, work, product) = P
    xs = P.FS \ x[schur]
    fill!(work, zero(eltype(work)))
    work[schur] = xs
    mul!(product, P.A, work)
    y[primary] = P.FA \ (x[primary] .- product[primary])
    y[schur] = xs
    return y
end

# blocks whose diagonal block is weaker than their coupling to other fields; summed over the owned
# rows of all ranks
function _auto_schur_blocks(A_mono, n_vars, mesh=nothing)
    A = get_sparse_matrix(A_mono)
    n_owned = mesh === nothing ? size(A, 1) : n_vars*n_owned_cells(mesh)
    sums = zeros(2n_vars) # self, then coupling
    for (row, col, v) in zip(findnz(A)...)
        row > n_owned && continue
        i, j = mod1(row, n_vars), mod1(col, n_vars)
        sums[i == j ? i : n_vars + i] += abs(v)
    end
    sums = global_sum(sums, mesh)
    blocks = [i for i in 1:n_vars if sums[i] < sums[n_vars + i]]
    isempty(blocks) && throw(ArgumentError(
        "Schur preconditioner: no field block is weaker than its coupling; name the constraint " *
        "fields with SchurSplit(p, ...)"))
    return blocks
end

_field_index(sys, i::Integer) = Int(i)
_field_index(sys, phi) = sys.field_to_idx[objectid(phi.values)]

_schur_blocks(kind::SchurSplit, A, sys) = isempty(kind.fields) ?
    _auto_schur_blocks(A, sys.n_vars, sys.phi_list[1].mesh) : [_field_index(sys, f) for f in kind.fields]

# preconditioner of the Krylov solve and whether it applies with ldiv!; `previous` is that of the
# last outer or Newton iteration
_monolithic_preconditioner(::Nothing, A, sys, config, previous) = I, false
_monolithic_preconditioner(amg::AMG, A, sys, config, previous) =
    _monolithic_preconditioner(BlockJacobi(amg), A, sys, config, previous)
_monolithic_preconditioner(kind::BlockJacobi, A, sys, config, previous) =
    MonolithicBlockJacobi(A, sys.n_vars; block=kind.block, config.hardware, previous), true
function _monolithic_preconditioner(kind::SchurSplit, A, sys, config, previous)
    mesh = sys.phi_list[1].mesh
    volumes = kind.viscosity === nothing ? nothing : Array(mesh.cell_volume)
    MonolithicSchur(A, sys.n_vars, _schur_blocks(kind, A, sys); kind.approximation, kind.viscosity,
        volumes, primary_solver=kind.primary, schur_solver=kind.schur, config.hardware, previous), true
end
function _monolithic_preconditioner(kind::PreconditionerType, A, sys, config, previous)
    P = Preconditioner{typeof(kind)}(A)
    update_preconditioner!(P, sys.phi_list[1].mesh, config)
    P.P, is_ldiv(P)
end
