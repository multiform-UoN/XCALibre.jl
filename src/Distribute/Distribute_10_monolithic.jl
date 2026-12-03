# Monolithic systems on distributed meshes, solved by PETSc through PETScSolver. The unknowns of a cell
# are stored together, so a rank's owned rows are the leading rows of its local matrix and the global
# numbering is that of the cells scaled by the number of fields. Field-split preconditioners become
# PETSc's fieldsplit, whose splits are the components of a block of `n_vars` rows.

import XCALibre.Solve: BlockJacobi, SchurSplit, MonolithicEquation

# implemented in XCALibreMonolithicPETScExt
function preconditioned_residual_test! end
function set_schur! end
function product_matrix! end
function product_mul! end
function set_operator! end
function zero_product_rows! end

Solve._local_cell(dm::DistributedMesh, cellID) = _ref_local(dm, cellID)

# coupled systems stall under the short restarts of scalar equations; the serial solver does not restart
const GMRES_BASIS = 300

struct MonolithicPETSc{S<:AbstractDistributedSolver,B}
    solver::S
    schur::B # constraint fields of a SchurSplit, nothing otherwise
end

# the cell partition with n rows per cell, on the same local mesh
function _block_mesh(dm::DistributedMesh, n)
    p = getfield(dm, :partition)
    l2g = GlobalInt[n*(g - 1) + i for g in Array(p.local_to_global) for i in 1:n]
    partition = Partition(p.rank, p.nranks, n*p.n_owned, n*p.n_ghost, l2g, repeat(Array(p.owner), inner=n),
        n*(p.row_start - 1) + 1, n*p.row_end)
    DistributedMesh(getfield(dm, :mesh), partition, getfield(dm, :procs), getfield(dm, :orig_cells),
        getfield(dm, :orig_faces), HaloCache(), getfield(dm, :comm))
end

function Solve.monolithic_solver(dm::DistributedMesh, eqn::MonolithicEquation, sys, setup, config)
    (; solver, preconditioner, itmax, atol, rtol) = setup
    preconditioner isa AMG && (preconditioner = BlockJacobi(preconditioner))
    schur = preconditioner isa SchurSplit ? sort(Solve._schur_blocks(preconditioner, eqn.A, sys)) : nothing
    # -ksp_norm_type none keeps PETScSolver off its stopping test, replaced by preconditioned_residual_test!
    petsc_options = "-ksp_norm_type none -ksp_gmres_restart $GMRES_BASIS " * _fieldsplit_options(preconditioner, eqn, sys, solver, schur)
    # PETSc names the splits in petsc_options; Jacobi() stands in for them in the setup
    preconditioner isa Union{Nothing,BlockJacobi,SchurSplit} && (preconditioner = Jacobi())
    petsc_setup = SolverSetup(; solver, preconditioner, convergence=0.0, relax=1.0, itmax, atol, rtol)
    s = PETScSolver(eqn, _block_mesh(dm, sys.n_vars), petsc_setup; petsc_options, label="monolithic")
    preconditioned_residual_test!(s)
    return MonolithicPETSc(s, schur)
end

function Solve.monolithic_solve!(x, s::MonolithicPETSc, eqn::MonolithicEquation, sys, setup, config)
    passemble!(s.solver, _nzval(eqn.A), eqn.b)
    products = _product_matrices(sys)
    isempty(products) || set_operator!(s.solver, products) # the KSP solves with A + the products
    isnothing(s.schur) || _update_schur!(s, setup.preconditioner, eqn, sys)
    unconverged = s.solver.nwarn[] # counts the solves PETSc reports as diverged, on every rank
    psolve!(s.solver, x)
    solved = s.solver.nwarn[] == unconverged
    r = similar(x)
    Solve.monolithic_mul!(r, eqn.A, sys, _each_field!(sync!, x, sys, config))
    r .-= eqn.b
    return (; solved, iterations=piterations(s.solver), residual=Solve._owned_norm(r, sys))
end

# apply a halo operation to a monolithic vector, one field at a time
function _each_field!(exchange!, x, sys, config)
    for i in 1:sys.n_vars
        rows = field_rows(sys, i)
        phi = ScalarField(x[rows], sys.phi_list[1].mesh)
        exchange!(phi, phi.mesh, config)
        x[rows] = phi.values
    end
    return x
end

# add what the ghost entries collected to their owners, then refresh the ghosts
function _accumulate!(phi, dm, config)
    (; backend, workgroup) = config.hardware
    sync!(ScalarField(zero(phi.values), dm), dm, config) # builds the cached halo
    halo_exchange_adjoint!(phi, getfield(dm, :halos).w1, backend, workgroup)
    sync!(phi, dm, config)
end
Solve._sum_over_ranks!(x, sys, dm::DistributedMesh, config) = isempty(_product_terms(sys)) ?
    _each_field!(_accumulate!, x, sys, config) :
    throw(ArgumentError("equilibrate: not available for operator products on a distributed mesh"))

# NEW SECTION: operator products

# An owned row of A_outer V⁻¹ A_inner needs rows of A_inner two layers out, beyond the ghost cells. PETSc
# multiplies the owned rows of the two factors and keeps the product (in the rows and columns of its block
# of the monolithic matrix) in the term's cache; its source goes into the owned rows of b.
Discretise.scalar_products_supported(::DistributedMesh) = false

function Discretise.combine_product!(dm::DistributedMesh, t, inner, outer, A, b, rowptr, config)
    block = (rowptr.i, rowptr.j) # one bound product may appear in several blocks
    t.cache.matrices[block] = product_matrix!(get(t.cache.matrices, block, nothing), dm, inner, outer, b,
        rowptr.n_vars, rowptr.i, rowptr.j)
    return nothing
end

_product_terms(sys) = [t for eqn in sys.equations for t in eqn.model.terms if t isa OperatorProduct]
# in the same order on every rank, as the PETSc calls on them are collective
_product_matrices(sys) = [M for t in unique(t -> objectid(t.cache), _product_terms(sys))
    for (_, M) in sort!(collect(t.cache.matrices); by=first)]

# a reference row replaces the equation of its cell, products included
function Solve.reference_products!(dm::DistributedMesh, sys, cID, field)
    products = _product_matrices(sys)
    isempty(products) && return nothing
    rows = cID == 0 ? Int[] : [(cID - 1)*sys.n_vars + field - 1] # owned rows from 0, on the owner only
    zero_product_rows!(products, rows, eltype(sys.phi_list[1].values))
end

function Solve.add_global_products!(dm::DistributedMesh, r, sys, x)
    products = _product_matrices(sys)
    isempty(products) || product_mul!(r, products, x, sys.n_vars*getfield(dm, :partition).n_owned,
        getfield(dm, :comm))
    return r
end

# NEW SECTION: fieldsplit options

_fieldsplit_options(preconditioner, eqn, sys, solver, schur) = ""

function _fieldsplit_options(pc::BlockJacobi, eqn, sys, solver, schur)
    (; n_vars) = sys
    singular = _zero_diagonals(eqn, sys)
    block(i) = singular[i] ? "" : pc.block # as in MonolithicBlockJacobi, the inverse diagonal
    n_vars == 1 && return _split_solver(block(1), "", solver)
    join(["-pc_type fieldsplit -pc_fieldsplit_type additive -pc_fieldsplit_block_size $n_vars";
        ["-pc_fieldsplit_$(i-1)_fields $(i-1) " * _split_solver(block(i), "fieldsplit_$(i-1)_", solver)
            for i in 1:n_vars]], " ") # named fields: PETSc's default ones need blocked vectors
end

function _fieldsplit_options(pc::SchurSplit, eqn, sys, solver, schur)
    primary = setdiff(1:sys.n_vars, schur)
    isempty(primary) && throw(ArgumentError("Schur preconditioner: no primary field"))
    fields(blocks) = join(blocks .- 1, ",")
    join(["-pc_type fieldsplit -pc_fieldsplit_type schur -pc_fieldsplit_schur_fact_type upper",
        "-pc_fieldsplit_block_size $(sys.n_vars)",
        "-pc_fieldsplit_0_fields $(fields(primary)) -pc_fieldsplit_1_fields $(fields(schur))",
        _split_solver(pc.primary, "fieldsplit_0_", solver), _split_solver(pc.schur, "fieldsplit_1_", solver)], " ")
end

# one application of the block solver: exact LU (PETSc's redundant, gathered on every rank), GAMG, or the
# inverse diagonal, where a zero counts as one
_split_ksp(prefix) = isempty(prefix) ? "" : "-$(prefix)ksp_type preonly "
_split_solver(::Nothing, prefix, solver) = _split_ksp(prefix) * "-$(prefix)pc_type redundant"
_split_solver(::AbstractString, prefix, solver) = _split_ksp(prefix) * "-$(prefix)pc_type jacobi"
function _split_solver(amg::AMG, prefix, solver)
    options, refused = Solve._lower_gamg(amg, solver)
    isempty(refused) || throw(ArgumentError(join(refused, "; ")))
    _split_ksp(prefix) * "-$(prefix)pc_type gamg " * join(("-$prefix$k $v" for (k, v) in pairs(options)), " ")
end

# fields with a zero on the diagonal of their block, on any rank; a product on the field itself fills it
function _zero_diagonals(eqn, sys)
    mesh = sys.phi_list[1].mesh
    d = diag(Solve.get_sparse_matrix(eqn.A))
    n = sys.n_vars*n_owned_cells(mesh)
    zeros = [count(iszero, view(d, i:sys.n_vars:n)) for i in 1:sys.n_vars]
    self_product(i) = any(t -> t isa OperatorProduct && sys.field_to_idx[objectid(_term_phi(t).values)] == i,
        sys.equations[i].model.terms)
    return (global_sum(zeros, mesh) .> 0) .& .!map(self_product, 1:sys.n_vars)
end

# NEW SECTION: Schur complement

# approximation of the Schur complement as in MonolithicSchur, from the owned rows of the current matrix
function _update_schur!(s, pc::SchurSplit, eqn, sys)
    dm = sys.phi_list[1].mesh
    (; n_vars) = sys
    p = getfield(dm, :partition)
    (; schur) = s
    pc.approximation ∈ (:auto, :mass, :diag, :rowsum) || throw(ArgumentError(
        "Schur approximation :$(pc.approximation) (valid: :auto, :mass, :diag, :rowsum)"))
    pc.approximation === :mass && isnothing(pc.viscosity) && throw(ArgumentError(
        "Schur approximation :mass needs the viscosity"))
    rowptr, colval, nzval = Array(_rowptr(eqn.A)), Array(_colval(eqn.A)), Array(_nzval(eqn.A))
    owned = 1:(n_vars*p.n_owned)
    isschur(row) = mod1(row, n_vars) in schur
    primary_rows, schur_rows = filter(!isschur, owned), filter(isschur, owned)
    entries(row) = rowptr[row]:(rowptr[row + 1] - 1)

    ainv = map(primary_rows) do row
        Solve._safe_inv_diag(pc.approximation === :rowsum ?
            sum(abs(nzval[k]) for k in entries(row) if !isschur(colval[k]); init=0.0) :
            sum(nzval[k] for k in entries(row) if colval[k] == row; init=0.0))
    end

    mass = nothing
    if pc.approximation ∈ (:auto, :mass) && !isnothing(pc.viscosity)
        volumes = Array(dm.cell_volume)
        mu = Solve._cell_values(pc.viscosity, length(volumes))
        # V/μ, zero on rows without coupling (reference rows)
        mass = map(schur_rows) do row
            coupled = any(k -> !isschur(colval[k]) && !iszero(nzval[k]), entries(row))
            cell = (row - 1) ÷ n_vars + 1
            coupled ? volumes[cell]/mu[cell] : 0.0
        end
        pc.approximation === :auto && !_schur_mass_applies(mass, schur_rows, colval, nzval, entries, dm) &&
            (mass = nothing)
    end
    start = n_vars*(p.row_start - 1) - 1 # global row of the local row 0, from 0
    set_schur!(s.solver, start .+ primary_rows, start .+ schur_rows, ainv, mass, getfield(dm, :comm))
end

# at least half of the coupled rows have |C_ii| μ/V ≥ SCHUR_MASS_RATIO: the median test of Solve
function _schur_mass_applies(mass, rows, colval, nzval, entries, dm)
    coupled = weak = 0
    for (m, row) in zip(mass, rows)
        m > 0 || continue
        c = sum(abs(nzval[k]) for k in entries(row) if colval[k] == row; init=0.0)
        coupled += 1
        weak += c/m < Solve.SCHUR_MASS_RATIO
    end
    coupled, weak = global_sum([coupled, weak], dm)
    return coupled > 0 && weak < (coupled + 1) ÷ 2
end
