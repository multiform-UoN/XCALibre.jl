# Monolithic and Newton solves on a distributed mesh against the serial solution, cell by cell
using XCALibre, PETSc, MPI, Test

MPI.Init()
comm = MPI.COMM_WORLD
rank = MPI.Comm_rank(comm)

const W = (:top, :bottom, :inlet, :outlet)
grid() = UNV2D_mesh(joinpath(pkgdir(XCALibre, "examples/0_GRIDS"), "quad.unv"), scale=0.025)
config_for(bcs; solver=Gmres(), dt=0.5) = Configuration(hardware=Hardware(backend=CPU(), workgroup=64),
    solvers=(u=SolverSetup(; solver, preconditioner=Jacobi(), convergence=1e-10, relax=1.0),),
    runtime=Runtime(iterations=1, time_step=dt, write_interval=-1), schemes=(u=Schemes(),), boundaries=bcs)

# lid-driven Stokes with a stabilised pressure and a reference cell
function stokes(mesh, pc; h2, itmax=5000)
    u, v, p = (ScalarField(mesh) for _ in 1:3)
    BCs = assign(region=mesh, (
        u=[Dirichlet(:top, 1.0), Dirichlet(:bottom, 0.0), Dirichlet(:inlet, 0.0), Dirichlet(:outlet, 0.0)],
        v=[Dirichlet(w, 0.0) for w in W], p=[Zerogradient(w) for w in W]))
    c = ConstantScalar(1.0)
    L_u = (-Laplacian{Linear}(c) + ScalarGrad{Linear,1}(c, p) == Source(0.0)) → BCs.u
    L_v = (-Laplacian{Linear}(c) + ScalarGrad{Linear,2}(c, p) == Source(0.0)) → BCs.v
    L_p = (-Laplacian{Linear}(ConstantScalar(h2)) + VectorDiv{Linear,1}(c, u) + VectorDiv{Linear,2}(c, v)
        == Source(0.0)) → BCs.p
    sys = MonolithicSystem([L_u(u), L_v(v), L_p(p)], [u, v, p])
    out = solve_monolithic!(sys, config_for(BCs); reference=(p, 0.0, 1), preconditioner=pc(p),
        rtol=1e-11, itmax, diagnostics=true)
    (u, v, p), out.linear[end].iterations, out.linear[end].solved
end

# two steps of two coupled nonlinear equations, Crank-Nicolson and Newton with line search
function reaction(mesh, pc)
    a, b = ScalarField(mesh), ScalarField(mesh)
    initialise!(a, 1.0); initialise!(b, 0.5)
    BCs = assign(region=mesh, (a=[Dirichlet(:inlet, 2.0), Dirichlet(:outlet, 1.0), Zerogradient(:top), Zerogradient(:bottom)],
        b=[Dirichlet(w, 1.0) for w in W]))
    c = ConstantScalar(1.0)
    square = NonlinearMap(x -> x^2, x -> 2x)
    eq_a = (Time{CrankNicolson}(c, a) - Laplacian{Linear}(c, square, a) + Si(c, b) == Source(c)) → ScalarEquation(a, BCs.a)
    eq_b = (Time{Euler}(c, b) - Laplacian{Linear}(c, b) + NonLinearSi(square, b) - Si(c, a) == Source(c)) → ScalarEquation(b, BCs.b)
    sys = MonolithicSystem([eq_a, eq_b], [a, b])
    newton = Newton(tol=0.0, rtol=1e-9, step=Backtracking())
    results = [newton_solve!(sys, config_for(BCs); newton, time=0.5n, preconditioner=pc) for n in 1:2]
    (a, b), results
end

gmesh = rank == 0 ? grid() : nothing
serial(f) = MPI.bcast(rank == 0 ? map(x -> collect(x.values), f()) : nothing, comm; root=0)
h2 = MPI.bcast(rank == 0 ? sum(gmesh.cell_volume)/length(gmesh.cells) : 0.0, comm; root=0)
stokes_ref = serial(() -> stokes(gmesh, p -> BlockJacobi(); h2)[1])
reaction_ref = serial(() -> reaction(gmesh, BlockJacobi())[1])

dm = distribute(gmesh; comm)
n = dm.partition.n_owned
# owned and ghost cells
matches(fields, ref; tol) = all(zip(fields, ref)) do (f, r)
    maximum(abs.(f.values .- r[dm.orig_cells]); init=0.0) <= tol*maximum(abs, r)
end

@testset "monolithic Stokes (rank $rank)" begin
    amg = AMG(SmoothedAggregation(); coarsest=20)
    for (name, pc) in ("BlockJacobi" => p -> BlockJacobi(), "Schur LU" => p -> SchurSplit(p),
            "Schur AMG" => p -> SchurSplit(p; primary=amg, schur=amg))
        fields, its, solved = stokes(dm, pc; h2)
        @test solved
        rank == 0 && @info "distributed Stokes" name its
        @test matches(fields, stokes_ref; tol=1e-6)
        @test its < 200
    end
    for approximation in (:mass, :rowsum, :auto)
        fields, its, solved = stokes(dm, p -> SchurSplit(p; approximation, viscosity=1.0); h2)
        rank == 0 && @info "distributed Stokes" approximation its
        @test solved && its < 60
        @test matches(fields, stokes_ref; tol=1e-6)
    end
    @test !stokes(dm, p -> BlockJacobi(); h2, itmax=3)[3] # an unconverged solve is reported
    # no block weaker than its coupling: every rank refuses to guess the constraint field
    @test_throws ArgumentError stokes(dm, p -> SchurSplit(); h2)
end

@testset "distributed Newton (rank $rank)" begin
    for pc in (BlockJacobi(), AMG(coarsest=20))
        fields, results = reaction(dm, pc)
        @test all(r -> r.converged, results)
        @test matches(fields, reaction_ref; tol=1e-7)
        # the residual is global: the same on every rank
        rnorm = results[1].residuals[2]
        @test rnorm == MPI.bcast(rnorm, comm; root=0)
    end
end

# simply supported plate Δ²φ = f as φ, w = -Δφ: no φ in the first equation, so its diagonal block is zero
function plate(mesh, pc)
    phi, w = ScalarField(mesh), ScalarField(mesh)
    walls = [Dirichlet(s, 0.0) for s in W]
    BCs = assign(region=mesh, (phi=walls, w=walls))
    c = ConstantScalar(1.0)
    eq_phi = (-Laplacian{Linear}(c, w) == Source(c)) → ScalarEquation(phi, BCs.phi)
    eq_w = (Si(c, w) + Laplacian{Linear}(c, phi) == Source(0.0)) → ScalarEquation(w, BCs.w)
    out = solve_monolithic!(MonolithicSystem([eq_phi, eq_w], [phi, w]), [BCs.phi, BCs.w], config_for(BCs);
        preconditioner=pc(phi), rtol=1e-11, diagnostics=true)
    (phi, w), out.linear[end]
end

# nonlinear flux condition on one wall and strongly coupled rows of very different magnitude: about 200 GMRES
# iterations, which stall if the Krylov basis is restarted early or the residual is not preconditioned
function radiating(mesh; equilibrate)
    a, b = ScalarField(mesh), ScalarField(mesh)
    initialise!(a, 1.0); initialise!(b, 1.0)
    walls = [Dirichlet(:inlet, 1.0), Dirichlet(:outlet, 2.0), Zerogradient(:top)]
    BCs = assign(region=mesh, (a=[walls..., NonLinearRobin(:bottom, T -> -0.2*T^4)], b=[walls..., Zerogradient(:bottom)]))
    c, big = ConstantScalar(1.0), ConstantScalar(1e6)
    eq_a = (-Laplacian{Linear}(c, a) + Si(c, b) == Source(0.0)) → ScalarEquation(a, BCs.a)
    eq_b = (-Laplacian{Linear}(big, b) + Si(big, a) == Source(0.0)) → ScalarEquation(b, BCs.b)
    result = newton_solve!(MonolithicSystem([eq_a, eq_b], [a, b]), [BCs.a, BCs.b], config_for(BCs); equilibrate,
        newton=Newton(tol=0.0, rtol=1e-11, step=Backtracking()), preconditioner=BlockJacobi(), rtol=1e-10)
    (a, b), result
end

plate_ref = serial(() -> plate(gmesh, phi -> SchurSplit(phi))[1])
radiating_ref = serial(() -> radiating(gmesh; equilibrate=false)[1])
@testset "distributed zero diagonals, NonLinearRobin and equilibration (rank $rank)" begin
    fields, stats = plate(dm, phi -> SchurSplit(phi))
    @test stats.solved && stats.iterations <= 5 # the Schur complement is exact
    @test matches(fields, plate_ref; tol=1e-7)
    for equilibrate in (false, true)
        fields, result = radiating(dm; equilibrate)
        @test result.converged && maximum(result.linear_iterations) < 250
        @test matches(fields, radiating_ref; tol=1e-6)
    end
end

# x-periodic coupled Stokes flow driven by a body force; the gradient and divergence cross the patches
function periodic_stokes(mesh, pc; h2)
    u, v, p = (ScalarField(mesh) for _ in 1:3)
    pair = construct_periodic(mesh, CPU(), :inlet, :outlet)
    walls = [pair..., Dirichlet(:top, 0.0), Dirichlet(:bottom, 0.0)]
    BCs = assign(region=mesh, (u=walls, v=walls, p=[pair..., Zerogradient(:top), Zerogradient(:bottom)]))
    c = ConstantScalar(1.0)
    f = ScalarField(mesh)
    f.values .= [sin(0.3*x.centre[1])*x.centre[2] for x in mesh.cells]
    L_u = (-Laplacian{Linear}(c) + ScalarGrad{Linear,1}(c, p) == Source(f)) → BCs.u
    L_v = (-Laplacian{Linear}(c) + ScalarGrad{Linear,2}(c, p) == Source(0.0)) → BCs.v
    L_p = (-Laplacian{Linear}(ConstantScalar(h2)) + VectorDiv{Linear,1}(c, u) + VectorDiv{Linear,2}(c, v)
        == Source(0.0)) → BCs.p
    sys = MonolithicSystem([L_u(u), L_v(v), L_p(p)], [u, v, p])
    solve_monolithic!(sys, config_for(BCs); reference=(p, 0.0, 1), preconditioner=pc(p), rtol=1e-11)
    u, v, p
end

periodic_ref = serial(() -> periodic_stokes(gmesh, p -> SchurSplit(p); h2))
dm = distribute(gmesh; comm, periodic_patches=((:inlet, :outlet),))
n = dm.partition.n_owned
@testset "distributed periodic Stokes (rank $rank)" begin
    @test matches(periodic_stokes(dm, p -> SchurSplit(p); h2), periodic_ref; tol=1e-6)
    @test maximum(abs, periodic_ref[2]) > 1e-3*maximum(abs, periodic_ref[1]) # the flow is two-dimensional
end
