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
    for approximation in (:mass, :rowsum)
        @test_throws ArgumentError stokes(dm, p -> SchurSplit(p; approximation, viscosity=1.0); h2)
    end
    @test !stokes(dm, p -> BlockJacobi(); h2, itmax=3)[3] # an unconverged solve is reported
    @test_throws ArgumentError stokes(dm, p -> BlockJacobi(); h2=0.0)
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
