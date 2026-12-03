# Operator products (A_outer V⁻¹ A_inner, two rings of neighbours) on a distributed mesh against the serial
# solution, cell by cell: PETSc multiplies the factors, as owned rows need factor rows beyond the ghost cells
using XCALibre, PETSc, MPI, Test

MPI.Init()
comm = MPI.COMM_WORLD
rank = MPI.Comm_rank(comm)

const W = (:top, :bottom, :inlet, :outlet)
grid() = UNV2D_mesh(joinpath(pkgdir(XCALibre, "examples/0_GRIDS"), "quad.unv"), scale=0.001) # unit square
config_for(bcs) = Configuration(hardware=Hardware(backend=CPU(), workgroup=64),
    solvers=(u=SolverSetup(solver=Gmres(), preconditioner=Jacobi(), convergence=1e-10, relax=1.0),),
    runtime=Runtime(iterations=1, time_step=1.0, write_interval=-1), schemes=(u=Schemes(),), boundaries=bcs)

source(mesh) = (f = ScalarField(mesh); f.values .= [sinpi(c[1])*sinpi(c[2]) for c in mesh.cell_centre]; f)

# simply supported plate Δ²φ = f as one field, by a solve or by Newton
function plate(mesh; newton=false)
    phi = ScalarField(mesh)
    walls = [Dirichlet(s, 0.0) for s in W]
    BCs = assign(region=mesh, (phi=walls, w=walls))
    eqn = (((Biharmonic{Linear}(ConstantScalar(1.0)) → BCs.w) == Source(source(mesh))) → BCs.phi)(phi)
    sys = MonolithicSystem([eqn], [phi])
    out = newton ? newton_solve!(sys, config_for(BCs); newton=Newton(tol=1e-8), preconditioner=BlockJacobi()) :
        solve_monolithic!(sys, config_for(BCs); preconditioner=BlockJacobi(), rtol=1e-12, diagnostics=true)
    (phi,), out
end

# the product in an off-diagonal block: u = Δ²φ
function pair(mesh)
    phi, u = ScalarField(mesh), ScalarField(mesh)
    walls = [Dirichlet(s, 0.0) for s in W]
    BCs = assign(region=mesh, (phi=walls, u=walls, w=walls))
    c = ConstantScalar(1.0)
    eq_phi = (((Biharmonic{Linear}(c) → BCs.w) == Source(source(mesh))) → BCs.phi)(phi)
    eq_u = (Si(c, u) - (Laplacian{Linear}(c, phi)*Laplacian{Linear}(c, phi) → BCs.w) == Source(0.0)) →
        ScalarEquation(u, BCs.u)
    out = solve_monolithic!(MonolithicSystem([eq_phi, eq_u], [phi, u]), [BCs.phi, BCs.u], config_for(BCs);
        preconditioner=BlockJacobi(), rtol=1e-12, diagnostics=true)
    (phi, u), out
end

gmesh = rank == 0 ? grid() : nothing
serial(f) = MPI.bcast(rank == 0 ? map(x -> collect(x.values), f()[1]) : nothing, comm; root=0)
plate_ref, pair_ref = serial(() -> plate(gmesh)), serial(() -> pair(gmesh))
@test rank != 0 || maximum(abs, pair_ref[2] .- source(gmesh).values) < 0.05*maximum(abs, pair_ref[2])

dm = distribute(gmesh; comm)
# owned and ghost cells
difference(fields, ref) = MPI.Allreduce(maximum(zip(fields, ref)) do (f, r)
    maximum(abs.(f.values .- r[dm.orig_cells]); init=0.0)/maximum(abs, r)
end, max, comm)
function matches(fields, ref; tol)
    d = difference(fields, ref)
    rank == 0 && @info "distributed product against serial" difference=d
    d <= tol
end

@testset "distributed operator products (rank $rank)" begin
    fields, out = plate(dm)
    @test out.linear[end].solved
    @test matches(fields, plate_ref; tol=1e-9)
    fields, out = pair(dm)
    @test out.linear[end].solved
    @test matches(fields, pair_ref; tol=1e-9)
    fields, result = plate(dm; newton=true)
    @test result.converged
    @test matches(fields, plate_ref; tol=1e-7)
    @test result.residuals[1] == MPI.bcast(result.residuals[1], comm; root=0) # the residual is global
    # a scalar equation cannot hold rows two layers out
    phi = ScalarField(dm)
    BCs = assign(region=dm, (phi=[Dirichlet(s, 0.0) for s in W], w=[Dirichlet(s, 0.0) for s in W]))
    eqn = (((Biharmonic{Linear}(ConstantScalar(1.0)) → BCs.w) == Source(0.0)) → BCs.phi)(phi)
    @test_throws ArgumentError discretise!(eqn, phi, config_for(BCs))
    # The public residual must include the PETSc product even though the local CSR does not.
    phi.values .= sin.(Float64.(dm.orig_cells))
    sys = MonolithicSystem([eqn], [phi])
    config = config_for(BCs)
    A, b = assemble_monolithic_system(sys, nothing, config)
    expected = similar(b)
    XCALibre.Solve.monolithic_mul!(expected, A, sys, copy(phi.values))
    expected .-= b
    r = similar(b)
    monolithic_residual!(r, sys, nothing, config)
    n = getfield(dm, :partition).n_owned
    @test r[1:n] ≈ expected[1:n]
end
