# Monolithic systems on distributed meshes, solved by PETSc through PETScSolver. The unknowns of a cell
# are stored together, so a rank's owned rows are the leading rows of its local matrix and the global
# numbering is that of the cells scaled by the number of fields. Field-split preconditioners become
# PETSc's fieldsplit, whose splits are the components of a block of `n_vars` rows.

import XCALibre.Solve: BlockJacobi, SchurSplit, MonolithicEquation

Solve._local_cell(dm::DistributedMesh, cellID) = _ref_local(dm, cellID)

struct MonolithicPETSc{S<:AbstractDistributedSolver}
    solver::S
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
    _check_diagonal(eqn, dm, sys.n_vars)
    (; solver, preconditioner, itmax, atol, rtol) = setup
    preconditioner isa AMG && (preconditioner = BlockJacobi(preconditioner))
    petsc_options = _fieldsplit_options(preconditioner, eqn, sys, solver)
    # PETSc names the splits in petsc_options; Jacobi() stands in for them in the setup
    preconditioner isa Union{Nothing,BlockJacobi,SchurSplit} && (preconditioner = Jacobi())
    petsc_setup = SolverSetup(; solver, preconditioner, convergence=0.0, relax=1.0, itmax, atol, rtol)
    MonolithicPETSc(PETScSolver(eqn, _block_mesh(dm, sys.n_vars), petsc_setup; petsc_options, label="monolithic"))
end

function Solve.monolithic_solve!(x, s::MonolithicPETSc, eqn::MonolithicEquation, sys, setup, config)
    passemble!(s.solver, _nzval(eqn.A), eqn.b)
    unconverged = s.solver.nwarn[] # counts the solves PETSc reports as diverged, on every rank
    psolve!(s.solver, x)
    solved = s.solver.nwarn[] == unconverged
    r = similar(x)
    mul!(r, eqn.A, _sync_vector!(x, sys, config))
    r .-= eqn.b
    return (; solved, iterations=piterations(s.solver), residual=Solve._owned_norm(r, sys))
end

# fill the ghost entries of a monolithic vector, one field at a time
function _sync_vector!(x, sys, config)
    for i in 1:sys.n_vars
        rows = field_rows(sys, i)
        phi = ScalarField(x[rows], sys.phi_list[1].mesh)
        sync!(phi, phi.mesh, config)
        x[rows] = phi.values
    end
    return x
end

# the stopping norm divides by the diagonal, and PETSc drops rows whose diagonal is zero
function _check_diagonal(eqn, dm, n_vars)
    d = diag(Solve.get_sparse_matrix(eqn.A))
    zeros = any(iszero, view(d, 1:(n_vars*getfield(dm, :partition).n_owned)))
    Solve.global_any(zeros, dm) && throw(ArgumentError("a monolithic system on a distributed mesh needs a " *
        "nonzero diagonal in every row; stabilise the constraint (e.g. pressure) equation"))
end

# NEW SECTION: fieldsplit options

_fieldsplit_options(preconditioner, eqn, sys, solver) = ""

function _fieldsplit_options(pc::BlockJacobi, eqn, sys, solver)
    sys.n_vars == 1 && return _split_solver(pc.block, "", solver)
    join(["-pc_type fieldsplit -pc_fieldsplit_type additive -pc_fieldsplit_block_size $(sys.n_vars)";
        ["-pc_fieldsplit_$(i)_fields $i " * _split_solver(pc.block, "fieldsplit_$(i)_", solver)
            for i in 0:(sys.n_vars - 1)]], " ") # named fields: PETSc's default ones need blocked vectors
end

function _fieldsplit_options(pc::SchurSplit, eqn, sys, solver)
    # PETSc's lumped variant takes signed row sums, which vanish for a Laplacian
    pc.approximation ∈ (:auto, :diag) || throw(ArgumentError(
        "SchurSplit(approximation=:$(pc.approximation)) is not available on distributed meshes; use :diag"))
    schur = sort(Solve._schur_blocks(pc, eqn.A, sys))
    primary = setdiff(1:sys.n_vars, schur)
    fields(blocks) = join(blocks .- 1, ",")
    join(["-pc_type fieldsplit -pc_fieldsplit_type schur -pc_fieldsplit_schur_fact_type upper",
        "-pc_fieldsplit_schur_precondition selfp -pc_fieldsplit_block_size $(sys.n_vars)",
        "-pc_fieldsplit_0_fields $(fields(primary)) -pc_fieldsplit_1_fields $(fields(schur))",
        _split_solver(pc.primary, "fieldsplit_0_", solver), _split_solver(pc.schur, "fieldsplit_1_", solver)], " ")
end

# one application of the block solver: exact LU (PETSc's redundant, gathered on every rank) or GAMG
_split_ksp(prefix) = isempty(prefix) ? "" : "-$(prefix)ksp_type preonly "
_split_solver(::Nothing, prefix, solver) = _split_ksp(prefix) * "-$(prefix)pc_type redundant"
function _split_solver(amg::AMG, prefix, solver)
    options, refused = Solve._lower_gamg(amg, solver)
    isempty(refused) || throw(ArgumentError(join(refused, "; ")))
    _split_ksp(prefix) * "-$(prefix)pc_type gamg " * join(("-$prefix$k $v" for (k, v) in pairs(options)), " ")
end
