# Fourth-order problems as a coupled pair, and the face-wise NonLinearRobin condition
using XCALibre, Test

grid(name) = UNV2D_mesh(joinpath(pkgdir(XCALibre, "examples", "0_GRIDS"), name), scale=0.001) # unit square
config_for(BCs) = Configuration(hardware=Hardware(backend=CPU(), workgroup=1024),
    solvers=(u=SolverSetup(solver=Gmres(), preconditioner=Jacobi(), convergence=1e-10, relax=1.0),),
    runtime=Runtime(iterations=1, time_step=1.0, write_interval=-1), schemes=(u=Schemes(),), boundaries=BCs)
const WALLS = (:inlet, :outlet, :bottom, :top)

# Δ²φ = 4π⁴ φ, φ = Δφ = 0 on the walls, solved as -Δw = f, w = -Δφ: φ = sin(πx) sin(πy)
function plate_error(name)
    mesh = grid(name)
    L = maximum(n.coords[1] for n in mesh.nodes)
    phi, w, f = (ScalarField(mesh) for _ in 1:3)
    exact = [sinpi(c.centre[1]/L)*sinpi(c.centre[2]/L) for c in mesh.cells]
    f.values .= 4*(π/L)^4 .* exact
    walls = [Dirichlet(s, 0.0) for s in WALLS]
    BCs = assign(region=mesh, (phi=walls, w=walls))
    one_ = ConstantScalar(1.0)
    eq_phi = (-Laplacian{Linear}(one_, w) == Source(f)) → ScalarEquation(phi, BCs.phi)
    eq_w = (Si(one_, w) + Laplacian{Linear}(one_, phi) == Source(0.0)) → ScalarEquation(w, BCs.w)
    out = solve_monolithic!(MonolithicSystem([eq_phi, eq_w], [phi, w]), [BCs.phi, BCs.w], config_for(BCs);
        preconditioner=SchurSplit(phi), diagnostics=true)
    @test out.linear[end].solved
    sqrt(sum(abs2, phi.values .- exact)/length(exact)), 1/sqrt(length(exact))
end

@testset "biharmonic problem as a coupled pair" begin
    (e1, h1), (e2, h2), (e3, h3) = plate_error.(("quad.unv", "quad40.unv", "quad100.unv"))
    @info "biharmonic errors" e1 e2 e3
    @test log(e1/e2)/log(h1/h2) > 1.8
    @test log(e2/e3)/log(h2/h3) > 1.8
end

@testset "NonLinearRobin holds at every face" begin
    mesh = grid("quad40.unv")
    flux(T) = -3T^4
    walls = [DirichletFunction(:inlet, (x, t, i) -> 1 + 0.5*sinpi(x[2])), Zerogradient(:top), Dirichlet(:bottom, 1.0)]
    c = ConstantScalar(1.0)

    T = ScalarField(mesh); initialise!(T, 1.0)
    for derivative in ((), (T -> -12T^3,))
        initialise!(T, 1.0)
        BCs = assign(region=mesh, (T=[walls..., NonLinearRobin(:outlet, flux, derivative...)],))
        eqn = (-Laplacian{Linear}(c, T) == Source(0.0)) → ScalarEquation(T, BCs.T)
        result = newton_solve!(MonolithicSystem([eqn], [T]), [BCs.T], config_for(BCs);
            newton=Newton(tol=1e-11), preconditioner=BlockJacobi())
        @test result.converged
        @test result.iterations <= 8
    end

    # the same problem with the flux of every face iterated outside the equation
    patch = only(b for b in mesh.boundaries if b.name === :outlet).IDs_range
    g = zeros(length(patch))
    T2 = ScalarField(mesh); initialise!(T2, 1.0)
    BCs = assign(region=mesh, (T=[walls..., NeumannFunction(:outlet, (x, t, i) -> g[i])],))
    eqn = (-Laplacian{Linear}(c, T2) == Source(0.0)) → ScalarEquation(T2, BCs.T)
    for _ in 1:200
        solve_monolithic!(MonolithicSystem([eqn], [T2]), [BCs.T], config_for(BCs); preconditioner=BlockJacobi())
        g .+= 0.1 .* [flux(T2.values[mesh.boundary_cellsID[f]] + mesh.faces[f].delta*g[i]) - g[i]
            for (i, f) in enumerate(patch)]
    end
    @test maximum(abs, T.values .- T2.values) < 1e-8
    @test maximum(g) - minimum(g) > 0.1 # the flux varies along the patch
end
