export solve_monolithic!, assemble_monolithic_system, monolithic_residual!, set_fields!, update_fields!
export apply_monolithic_reference!, get_sparse_matrix

# matrix and right-hand side of a MonolithicSystem, read like an equation by the linear solvers
struct MonolithicEquation{M,V}
    A::M
    b::V
end
ModelFramework._A(eqn::MonolithicEquation) = eqn.A
ModelFramework._b(eqn::MonolithicEquation, component=nothing) = eqn.b

# host CSC copy of a CSR matrix on any backend
function get_sparse_matrix(A)
    rowptr = Array(_rowptr(A))
    rows = Vector{Int}(undef, length(_nzval(A)))
    for r in 1:(length(rowptr) - 1)
        rows[rowptr[r]:(rowptr[r + 1] - 1)] .= r
    end
    return sparse(rows, Int.(Array(_colval(A))), Array(_nzval(A)), size(A)...)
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

# zero matrix and right-hand side on the mesh backend: the scalar connectivity, with the entries the
# conditions of field j add (periodic pairs), in every active block (i, j)
function MonolithicEquation(sys::MonolithicSystem, bcs_list)
    (; n_vars, n_cells, phi_list) = sys
    mesh = phi_list[1].mesh
    backend, TF = _get_backend(mesh), _get_float(mesh)
    N = n_vars*n_cells
    host = adapt(CPU(), mesh)
    ci, cj, _ = ModelFramework.sparse_matrix_connectivity(host)
    active = _monolithic_block_pattern(sys)
    I_idx, J_idx = Int[], Int[]
    for j in 1:n_vars
        frows, fcols = ModelFramework.extend_matrix(mesh, bcs_list[j], ci, cj)
        for i in 1:n_vars
            active[i, j] || continue
            # operator products of equation i acting on field j widen the block
            products = filter(sys.equations[i].model.terms) do t
                t isa OperatorProduct && sys.field_to_idx[objectid(_term_phi(t).values)] == j
            end
            rows, cols = ModelFramework.extend_products(host, bcs_list[j], products, frows, fcols)
            append!(I_idx, (Int.(rows) .- 1) .* n_vars .+ i)
            append!(J_idx, (Int.(cols) .- 1) .* n_vars .+ j)
        end
    end
    A = ModelFramework._build_A(backend, I_idx, J_idx, zeros(TF, length(I_idx)), N)
    return MonolithicEquation(A, KernelAbstractions.zeros(backend, TF, N))
end

_bcs_list(sys, ::Nothing) = [get_bcs(eqn) for eqn in sys.equations]
_bcs_list(sys, bcs_list) = length(bcs_list) == length(sys.equations) ? bcs_list :
    throw(ArgumentError("Expected one BC collection per scalar monolithic equation."))

function assemble_monolithic!(
    eqn::MonolithicEquation, sys, bcs_list, config; time=nothing, previous=old_levels(sys))
    monolithic_discretise!(sys, eqn.A, eqn.b, config; time, previous)
    monolithic_apply_bcs!(sys, eqn.A, eqn.b, bcs_list, config; time=something(time, 0.0))
    return eqn
end

"""
    assemble_monolithic_system(sys::MonolithicSystem, bcs_list, config; time=nothing) -> (A, b)

`bcs_list` holds one collection of conditions per scalar field; `nothing` takes those of the equations.
"""
function assemble_monolithic_system(sys::MonolithicSystem, bcs_list, config; time=nothing)
    bcs_list = _bcs_list(sys, bcs_list)
    eqn = assemble_monolithic!(MonolithicEquation(sys, bcs_list), sys, bcs_list, config; time)
    return eqn.A, eqn.b
end

# r = A x, with the operator products a distributed mesh keeps outside A
monolithic_mul!(r, A, sys, x) = (mul!(r, A, x); add_global_products!(sys.phi_list[1].mesh, r, sys, x))
add_global_products!(mesh, r, sys, x) = r
reference_products!(mesh, sys, cID, field) = nothing

# NEW SECTION: fields and reference rows

function extract_global_vector(sys::MonolithicSystem)
    mesh = sys.phi_list[1].mesh
    x = KernelAbstractions.zeros(_get_backend(mesh), _get_float(mesh), sys.n_vars*sys.n_cells)
    for (i, phi) in enumerate(sys.phi_list)
        x[field_rows(sys, i)] = phi.values
    end
    return x
end

function set_fields!(sys::MonolithicSystem, x)
    for (i, phi) in enumerate(sys.phi_list)
        phi.values .= x[field_rows(sys, i)]
    end
end

function update_fields!(sys::MonolithicSystem, x, scale=one(eltype(x)))
    for (i, phi) in enumerate(sys.phi_list)
        phi.values .+= scale .* x[field_rows(sys, i)]
    end
end

_sync_fields!(sys, config) = foreach(phi -> sync!(phi, phi.mesh, config), sys.phi_list)

# norm over the owned rows of every rank
function _owned_norm(r, sys)
    mesh = sys.phi_list[1].mesh
    sqrt(global_sum(sum(abs2, view(r, 1:(sys.n_vars*n_owned_cells(mesh)))), mesh))
end

# local id of a reference cell, 0 when another rank owns it
_local_cell(mesh, cellID) = cellID

_foreach_reference(f, ::Nothing) = nothing
_foreach_reference(f, reference::Tuple{Any,Number,Integer}) = f(reference...)
_foreach_reference(f, reference) = foreach(r -> f(r...), reference)

"""
    apply_monolithic_reference!(A, b, sys, field, value, cellID)

Replace the row of `field` (or its index) in cell `cellID` by `field = value`, e.g. to fix the level
of a pressure known up to a constant. The solvers do this for `reference=(field, value, cellID)`.
"""
function apply_monolithic_reference!(A, b, sys::MonolithicSystem, field, value, cellID::Integer)
    mesh = sys.phi_list[1].mesh
    cID = _local_cell(mesh, cellID)
    reference_products!(mesh, sys, cID, _field_index(sys, field)) # collective on a distributed mesh
    cID == 0 && return nothing
    row = (cID - 1)*sys.n_vars + _field_index(sys, field)
    backend = KernelAbstractions.get_backend(b)
    _reference_row!(backend)(_rowptr(A), _colval(A), _nzval(A), b, row, eltype(b)(value); ndrange=1)
    KernelAbstractions.synchronize(backend)
    return nothing
end

@kernel function _reference_row!(rowptr, colval, nzval, b, row, value)
    i = @index(Global)
    @inbounds begin
        for k in rowptr[row]:(rowptr[row + 1] - 1)
            nzval[k] = colval[k] == row ? one(eltype(nzval)) : zero(eltype(nzval))
        end
        b[row] = value
    end
end

# NEW SECTION: equilibration

# scales rows, then columns, of (A, b) to unit absolute sum; returns the column scale
function _equilibrate!(eqn::MonolithicEquation, sys, config)
    (; A, b) = eqn
    mesh = sys.phi_list[1].mesh
    (; backend, workgroup) = config.hardware
    rowptr, colval, nzval = _rowptr(A), _colval(A), _nzval(A)
    scale = fill!(similar(b), zero(eltype(b)))
    n = length(b)
    owned = sys.n_vars*n_owned_cells(mesh) # ghost rows are incomplete; their owners scale and sum them
    _sized(_scale_rows_and_sum!, backend, workgroup, owned)(rowptr, colval, nzval, b, scale)
    KernelAbstractions.synchronize(backend)
    _sum_over_ranks!(scale, sys, mesh, config)
    scale .= ifelse.(scale .> eps(eltype(b)), inv.(scale), one(eltype(b)))
    _sized(_scale_columns!, backend, workgroup, n)(rowptr, colval, nzval, scale)
    KernelAbstractions.synchronize(backend)
    return scale
end

# distributed meshes add the contributions of the other ranks to the column sums
_sum_over_ranks!(x, sys, mesh, config) = x

@kernel function _scale_rows_and_sum!(rowptr, colval, nzval::AbstractArray{F}, b, column_sum) where {F}
    row = @index(Global)
    @inbounds begin
        total = zero(F)
        for k in rowptr[row]:(rowptr[row + 1] - 1)
            total += abs(nzval[k])
        end
        s = total > eps(F) ? inv(total) : one(F)
        b[row] *= s
        for k in rowptr[row]:(rowptr[row + 1] - 1)
            nzval[k] *= s
            Atomix.@atomic column_sum[colval[k]] += abs(nzval[k])
        end
    end
end

@kernel function _scale_columns!(rowptr, colval, nzval, scale)
    row = @index(Global)
    @inbounds for k in rowptr[row]:(rowptr[row + 1] - 1)
        nzval[k] *= scale[colval[k]]
    end
end

# NEW SECTION: linear solve

# solver, preconditioner and tolerances: those of the first equation's setup or of the first field in
# `config.solvers`. Field preconditioners are opt-in (`use_preconditioner`), as they suit few
# saddle-point systems; `preconditioner` overrides them, e.g. BlockJacobi().
function _monolithic_setup(sys, config; preconditioner, use_preconditioner, itmax, atol, rtol)
    setup = sys.equations[1].setup
    solvers = config.solvers
    isnothing(setup) && !isnothing(solvers) && (setup = solvers isa SolverSetup ? solvers : first(solvers))
    isnothing(preconditioner) && use_preconditioner && !isnothing(setup) &&
        (preconditioner = setup.preconditioner)
    return (solver=isnothing(setup) ? Gmres() : setup.solver, preconditioner, itmax, atol, rtol)
end

mutable struct KrylovMonolithic{W}
    workspace::W
    preconditioner::Any # of the last solve, reused where the sparsity pattern is unchanged
end

# distributed meshes return a PETSc solver from this seam
monolithic_solver(mesh, eqn, sys, setup, config) = KrylovMonolithic(_workspace(setup.solver, eqn.b), nothing)

# solves from the guess in `x` and overwrites it
function monolithic_solve!(x, s::KrylovMonolithic, eqn, sys, setup, config)
    (; A, b) = eqn
    (; atol, rtol, itmax) = setup
    M, ldiv = _monolithic_preconditioner(setup.preconditioner, A, sys, config, s.preconditioner)
    s.preconditioner = M
    ws = s.workspace
    krylov_solve!(ws, A, b, x; M, ldiv, atol, rtol, itmax, history=true)
    copyto!(x, ws.x)
    residuals = ws.stats.residuals
    return (solved=ws.stats.solved, iterations=Krylov.iteration_count(ws),
        residual=isempty(residuals) ? eltype(b)(NaN) : eltype(b)(last(residuals)))
end

_warn_monolithic(setup, stats) = stats.solved || (_LOG_RANK[]() &&
    @warn "Monolithic $(nameof(typeof(setup.solver))) did not converge in $(stats.iterations) iterations")

"""
    solve_monolithic!(sys::MonolithicSystem, [bcs_list], config; kwargs...)

Assemble and solve `sys` `config.runtime.iterations` times (outer iterations of one time step),
with the conditions of the equations or `bcs_list`.

- `time`: time of the step, needed by CrankNicolson and time-dependent conditions
- `reference=(field, value, cellID)`, or a collection of them, fixes the level of a field
- `preconditioner`: `BlockJacobi(...)`, `SchurSplit(...)`, `AMG(...)` or a scalar preconditioner;
  `use_preconditioner=true` takes the one of the solver setup
- `equilibrate=true` scales rows and columns, for fields of very different magnitude
- `itmax`, `atol`, `rtol`: linear solver limits
- `diagnostics=true` returns `(residual, linear)`, with the statistics of every linear solve
"""
solve_monolithic!(sys::MonolithicSystem, config; kwargs...) =
    solve_monolithic!(sys, nothing, config; kwargs...)

function solve_monolithic!(
    sys::MonolithicSystem, bcs_list, config;
    time=nothing, reference=nothing, diagnostics=false, use_preconditioner=false,
    preconditioner=nothing, equilibrate=false, itmax=5000, atol=1e-12, rtol=1e-10
)
    bcs_list = _bcs_list(sys, bcs_list)
    setup = _monolithic_setup(sys, config; preconditioner, use_preconditioner, itmax, atol, rtol)
    _sync_fields!(sys, config)
    previous = old_levels(sys)
    eqn = MonolithicEquation(sys, bcs_list)
    solver = nothing
    linear = []
    for _ in 1:config.runtime.iterations
        assemble_monolithic!(eqn, sys, bcs_list, config; time, previous)
        _foreach_reference(reference) do field, value, cellID
            apply_monolithic_reference!(eqn.A, eqn.b, sys, field, value, cellID)
        end
        x = extract_global_vector(sys)
        scale = equilibrate ? _equilibrate!(eqn, sys, config) : nothing
        equilibrate && (x ./= scale)
        # built once, from an assembled matrix
        isnothing(solver) && (solver = monolithic_solver(sys.phi_list[1].mesh, eqn, sys, setup, config))
        stats = monolithic_solve!(x, solver, eqn, sys, setup, config)
        _warn_monolithic(setup, stats)
        equilibrate && (x .*= scale)
        set_fields!(sys, x)
        _sync_fields!(sys, config)
        push!(linear, stats)
    end
    residual = last(linear).residual
    return diagnostics ? (; residual, linear) : residual
end
