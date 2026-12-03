# Operator products: a fourth-order operator on one field, A = A_outer V⁻¹ A_inner, against the coupled pair
using XCALibre, Test, LinearAlgebra, SparseArrays, Accessors

grid(name) = UNV2D_mesh(joinpath(pkgdir(XCALibre, "examples", "0_GRIDS"), name), scale=0.001) # unit square
config_for(BCs; dt=1.0, setup=SolverSetup(solver=Gmres(), preconditioner=Jacobi(), convergence=1e-10, relax=1.0)) =
    Configuration(hardware=Hardware(backend=CPU(), workgroup=1024), solvers=(u=setup,),
        runtime=Runtime(iterations=1, time_step=dt, write_interval=-1), schemes=(u=Schemes(),), boundaries=BCs)
const WALLS = (:inlet, :outlet, :bottom, :top)
const ONE = ConstantScalar(1.0)
relerr(a, b) = maximum(abs, a .- b)/maximum(abs, b)
nzval(eqn) = XCALibre.ModelFramework._nzval(eqn.equation.A)

function plate(name)
    mesh = grid(name)
    L = maximum(n.coords[1] for n in mesh.nodes)
    exact = [sinpi(c.centre[1]/L)*sinpi(c.centre[2]/L) for c in mesh.cells]
    f = ScalarField(mesh)
    f.values .= 4*(π/L)^4 .* exact
    walls = [Dirichlet(s, 0.0) for s in WALLS]
    BCs = assign(region=mesh, (phi=walls, w=walls))
    return mesh, exact, f, BCs
end

# Δ²φ = 4π⁴ φ, φ = Δφ = 0 on the walls, as -Δw = f, w = -Δφ (plate_error of unit_test_newton_high_order.jl,
# solved to round-off: sparse LU)
function plate_pair(name)
    mesh, exact, f, BCs = plate(name)
    phi, w = ScalarField(mesh), ScalarField(mesh)
    eq_phi = (-Laplacian{Linear}(ONE, w) == Source(f)) → ScalarEquation(phi, BCs.phi)
    eq_w = (Si(ONE, w) + Laplacian{Linear}(ONE, phi) == Source(0.0)) → ScalarEquation(w, BCs.w)
    out = solve_monolithic!(MonolithicSystem([eq_phi, eq_w], [phi, w]), [BCs.phi, BCs.w], config_for(BCs);
        preconditioner=nothing, rtol=1e-11, atol=1e-15, diagnostics=true)
    @test out.linear[end].solved
    phi.values, sqrt(sum(abs2, phi.values .- exact)/length(exact)), 1/sqrt(length(exact))
end

# the same as one field: Δ²φ = f with the condition Δφ = 0 carried by the product
function plate_product(name)
    mesh, exact, f, BCs = plate(name)
    phi = ScalarField(mesh)
    eqn = (((Biharmonic{Linear}(ONE) → BCs.w) == Source(f)) → BCs.phi)(phi)
    out = solve_monolithic!(MonolithicSystem([eqn], [phi]), config_for(BCs);
        preconditioner=nothing, rtol=1e-11, atol=1e-15, diagnostics=true)
    @test out.linear[end].solved
    phi.values, sqrt(sum(abs2, phi.values .- exact)/length(exact)), 1/sqrt(length(exact))
end

@testset "plate: one field equals the coupled pair" begin
    errors = map(("quad.unv", "quad40.unv", "quad100.unv")) do name
        x1, e1, h = plate_product(name)
        x2, e2, _ = plate_pair(name)
        d = relerr(x1, x2)
        @info "operator product, $name" error=e1 pair=e2 difference=d
        @test d < 1e-9
        (e1, h)
    end
    (e1, h1), (e2, h2), (e3, h3) = errors
    @test log(e1/e2)/log(h1/h2) > 1.8
    @test log(e2/e3)/log(h2/h3) > 1.8
end

@testset "two-ring pattern, scalar and monolithic assembly" begin
    mesh, exact, f, BCs = plate("quad40.unv")
    phi = ScalarField(mesh)
    eqn = (((Biharmonic{Linear}(ONE) → BCs.w) == Source(f)) → BCs.phi)(phi)
    widths = diff(Array(XCALibre.ModelFramework._rowptr(eqn.equation.A)))
    @test maximum(widths) == 13 && minimum(widths) == 6 # interior and corner cells
    @test count(==(13), widths) == 36^2                  # cells two layers in from the walls
    config = config_for(BCs)
    discretise!(eqn, phi, config)
    apply_boundary_conditions!(eqn, config)
    A, b = assemble_monolithic_system(MonolithicSystem([eqn], [phi]), [BCs.phi], config)
    As = get_sparse_matrix(eqn.equation.A)
    @test norm(get_sparse_matrix(A) - As) <= 1e-12*norm(As)
    @test norm(b - eqn.equation.b) <= 1e-12*norm(b)
    @test issymmetric(As) || norm(As - As')/norm(As) < 1e-12
    # explicitly evaluated residuals do not see products
    @test_throws ArgumentError residual!(similar(eqn.equation.b), eqn, config; explicit=true)
end

@testset "operators, signs and scaling" begin
    mesh, exact, f, BCs = plate("quad40.unv")
    config = config_for(BCs)
    assembled(eqn) = (discretise!(eqn, get_phi(eqn), config); apply_boundary_conditions!(eqn, config); eqn)
    B = Biharmonic{Linear}(ONE) → BCs.w
    reference = assembled(((B == Source(f)) → BCs.phi)(ScalarField(mesh)))
    p = ScalarField(mesh)
    direct = assembled(((Laplacian{Linear}(ONE, p)*Laplacian{Linear}(ONE, p) → BCs.w) == Source(f)) → ScalarEquation(p, BCs.phi))
    @test nzval(direct) ≈ nzval(reference)
    @test nzval(assembled(((-B == Source(f)) → BCs.phi)(ScalarField(mesh)))) == -nzval(reference)
    twice = assembled(((2.0*(B + Si(ONE)) == Source(f)) → BCs.phi)(ScalarField(mesh)))
    once = assembled((((B + Si(ONE)) == Source(f)) → BCs.phi)(ScalarField(mesh)))
    @test nzval(twice) ≈ 2 .* nzval(once)
    # one Newton step solves the linear problem
    q = ScalarField(mesh)
    result = newton_solve!(MonolithicSystem([((B == Source(f)) → BCs.phi)(q)], [q]), config;
        newton=Newton(tol=1e-9), preconditioner=nothing)
    @test result.converged
    @test sqrt(sum(abs2, q.values .- exact)/length(exact)) < 1e-3
end

@testset "transient: Time{Euler} + product" begin
    mesh, exact, _, BCs = plate("quad40.unv")
    dt, steps = 1e-3, 5
    setup = SolverSetup(solver=Cg(), preconditioner=Jacobi(), convergence=1e-12, relax=1.0, itmax=4000,
        rtol=1e-12, atol=1e-14)
    config = config_for(BCs; dt, setup)

    # scalar equation, solved by its own Krylov solver
    phi = ScalarField(mesh); phi.values .= exact
    pde = Time{Euler}() + (Biharmonic{Linear}(ONE) → BCs.w) == Source(0.0)
    eqn = (pde → BCs.phi)(phi)
    @reset eqn.setup = setup
    @reset eqn.preconditioner = set_preconditioner(setup, eqn)
    @reset eqn.solver = XCALibre._workspace(setup, eqn)
    for n in 1:steps
        solve_equation!(eqn, config; time=n*dt)
    end

    # coupled pair, ∂φ/∂t - Δw = 0, w + Δφ = 0
    p2, w = ScalarField(mesh), ScalarField(mesh); p2.values .= exact
    eq_phi = (Time{Euler}(p2) - Laplacian{Linear}(ONE, w) == Source(0.0)) → ScalarEquation(p2, BCs.phi)
    eq_w = (Si(ONE, w) + Laplacian{Linear}(ONE, p2) == Source(0.0)) → ScalarEquation(w, BCs.w)
    pair = MonolithicSystem([eq_phi, eq_w], [p2, w])
    for n in 1:steps
        solve_monolithic!(pair, [BCs.phi, BCs.w], config_for(BCs; dt); preconditioner=nothing, rtol=1e-13,
            atol=1e-15) # Gmres: the pair is not symmetric
    end
    d = relerr(phi.values, p2.values)
    decay = maximum(phi.values)/maximum(exact)
    @info "transient product" difference=d decay expected=(1 + 4π^4*dt)^-steps
    @test d < 1e-9
    @test isapprox(decay, (1 + 4π^4*dt)^-steps; rtol=1e-2)
end
