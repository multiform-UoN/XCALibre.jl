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

# Regression checks for reuse and ordinary-term composition.
@testset "bound product reuse and composition" begin
    mesh, _, _, BCs = plate("quad.unv")
    p = ScalarField(mesh)
    config = config_for(BCs)
    P = Laplacian{Linear}(ONE, p)*Laplacian{Linear}(ONE, p) → BCs.w
    assembled(model) = begin
        eqn = model isa PDEOperator ? (model → BCs.phi)(p) : model → ScalarEquation(p, BCs.phi)
        discretise!(eqn, p, config)
        apply_boundary_conditions!(eqn, config)
        get_sparse_matrix(eqn.equation.A)
    end
    A = assembled(P == Source(0.0)) # populate the bound product's cache before transforming it
    @test assembled(-P == Source(0.0)) ≈ -A
    L = P + Si(ONE, p) == Source(0.0)
    M = assembled(L)
    scaled = XCALibre.ModelFramework._scale_template(P, 2.0)
    @test assembled(scaled == Source(0.0)) ≈ 2A
    @test assembled(L) ≈ M # transforming a term must not change its original

    @test (Time{Euler}() + P) isa PDEOperator
    @test (P + Si(ONE)) isa PDEOperator
    @test (Time{Euler}() + Si(ONE) + P) isa PDEOperator
    @test (Time{Euler}() + Si(ONE) - P) isa PDEOperator
    nonlinear = Laplacian{Linear}(ONE, NonlinearMap(x -> x^2, x -> 2x), p)
    @test length(P - nonlinear) == 2
    scaled_eqn = ((2.0*(Si(ONE) + P == Source(0.0))) → BCs.phi)(p)
    discretise!(scaled_eqn, p, config)
    apply_boundary_conditions!(scaled_eqn, config)
    @test get_sparse_matrix(scaled_eqn.equation.A) ≈ 2 .* (A + spdiagm(0 => mesh.cells.volume))
    p.values .= sin.(1:length(p.values))
    for time_term in (Time{Euler}(), Time{Euler}(ONE), Time{Euler}(ONE, p))
        @test assembled(P + time_term == Source(0.0)) ≈ A + spdiagm(0 => mesh.cells.volume)
    end
    template = (Biharmonic{Linear}(ONE) → BCs.w) + Time{Euler}() == Source(0.0)
    reversed = (template → BCs.phi)(p)
    @test (discretise!(reversed, p, config); apply_boundary_conditions!(reversed, config);
        get_sparse_matrix(reversed.equation.A)) ≈ A + spdiagm(0 => mesh.cells.volume)
    @test reversed.equation.b ≈ mesh.cells.volume .* p.values
end

@testset "product matrix and boundary source formula" begin
    mesh = grid("quad.unv")
    mesh.cell_volume .*= 0.5 .+ (1:length(mesh.cells)) ./ length(mesh.cells)
    p = ScalarField(mesh)
    c, k = FaceScalarField(mesh), FaceScalarField(mesh)
    c.values .= 1 .+ (1:length(c.values)) ./ length(c.values)
    k.values .= 2 .- (1:length(k.values)) ./ length(k.values)
    periodic = construct_periodic(mesh, CPU(), :inlet, :outlet)
    for wrap in (false, true)
        walls(v) = wrap ? [periodic..., Dirichlet(:top, v), Dirichlet(:bottom, 2v)] :
            [Dirichlet(s, v) for s in WALLS]
        BCs = assign(region=mesh, (phi=walls(1.3), w=walls(-0.7)))
        config = config_for(BCs)
        assemble(eqn) = begin
            discretise!(eqn, p, config)
            apply_boundary_conditions!(eqn, config)
            get_sparse_matrix(eqn.equation.A), copy(eqn.equation.b)
        end
        inner = (Laplacian{Linear}(c, p) == Source(0.0)) → ScalarEquation(p, BCs.phi)
        outer = (Laplacian{Linear}(k, p) == Source(0.0)) → ScalarEquation(p, BCs.w)
        Ai, bi = assemble(inner)
        Ao, bo = assemble(outer)
        eqn = (((Laplacian{Linear}(k)*Laplacian{Linear}(c) → BCs.w) == Source(0.0)) → BCs.phi)(p)
        expected_A = Ao*spdiagm(0 => inv.(mesh.cell_volume))*Ai
        expected_b = Ao*(bi ./ mesh.cell_volume) + bo
        for _ in 1:2
            A, b = assemble(eqn)
            @test A ≈ expected_A
            @test b ≈ expected_b
        end
        sys = MonolithicSystem([eqn], [p])
        A, b = assemble_monolithic_system(sys, nothing, config)
        @test get_sparse_matrix(A) ≈ expected_A
        @test b ≈ expected_b
        p.values .= sin.(1:length(p.values))
        r = similar(p.values)
        monolithic_residual!(r, sys, nothing, config)
        @test r ≈ expected_A*p.values - expected_b
    end
end

@testset "products without boundary cells" begin
    mesh = grid("quad.unv")
    empty!(mesh.boundary_cells)
    p = ScalarField(mesh)
    eqn = ((Si(ONE)*Si(ONE) == Source(0.0)) → ())(p)
    A, b = assemble_monolithic_system(MonolithicSystem([eqn], [p]), nothing, config_for(nothing))
    @test get_sparse_matrix(A) ≈ spdiagm(0 => mesh.cells.volume)
    @test all(iszero, b)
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
