using XCALibre
using Test
using LinearAlgebra
using SparseArrays

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
mesh = adapt(CPU(), UNV2D_mesh(joinpath(grids_dir, "quad.unv"), scale=0.025))
hardware = Hardware(backend=CPU(), workgroup=64)
W = (:inlet, :outlet, :top, :bottom)
X = [c.centre[1] for c in mesh.cells]
x0, x1 = extrema(n.coords[1] for n in mesh.nodes)

config_for(bcs; dt=1.0, iterations=1) = Configuration(; hardware, solvers=nothing,
    runtime=Runtime(; iterations, time_step=dt, write_interval=-1),
    schemes=(T=Schemes(),), boundaries=bcs)

@testset "Periodic conditions in a monolithic system" begin
    periodic = construct_periodic(mesh, CPU(), :inlet, :outlet)
    walls(a, b) = [periodic..., Dirichlet(:top, a), Dirichlet(:bottom, b)]
    flux = FaceScalarField(mesh)
    for (i, f) in enumerate(mesh.faces)
        flux.values[i] = 0.7*f.area*f.normal[1]
    end
    u, v = ScalarField(mesh), ScalarField(mesh)
    u.values .= 1 .+ 0.3 .* sin.(1:length(X)); v.values .= 2 .+ 0.2 .* cos.(1:length(X))
    BCs = assign(region=mesh, (u=walls(1.0, 0.0), v=walls(0.5, 2.0)))
    config = config_for(BCs)
    one_cst = ConstantScalar(1.0)

    # one field: the same matrix as apply_boundary_conditions!
    for make in (φ -> -Laplacian{Linear}(one_cst, φ), φ -> Divergence{Upwind}(flux, φ),
                 φ -> Divergence{Linear}(flux, φ))
        eqn = (make(u) == Source(one_cst)) → ScalarEquation(u, BCs.u)
        discretise!(eqn, u, config)
        apply_boundary_conditions!(eqn, BCs.u, nothing, 0.0, config)
        A, b = assemble_monolithic_system(MonolithicSystem([eqn], [u]), nothing, config)
        @test get_sparse_matrix(A) ≈ get_sparse_matrix(eqn.equation.A)
        @test b ≈ eqn.equation.b

        # two fields: each block holds the entries of its own field
        L(φ, B) = (make(φ) == Source(one_cst)) → ScalarEquation(φ, B)
        sys = MonolithicSystem([L(u, BCs.u), L(v, BCs.v)], [u, v])
        M = get_sparse_matrix(first(assemble_monolithic_system(sys, nothing, config)))
        @test M[field_rows(sys, 2), field_rows(sys, v)] ≈ get_sparse_matrix(eqn.equation.A)
        @test nnz(M[field_rows(sys, u), field_rows(sys, v)]) == 0
    end

    # gradient, divergence and grad-div operators annihilate constants and conserve: with only
    # periodic conditions in x, the x derivative has zero row and column sums
    open_bcs = assign(region=mesh, (u=[periodic..., Zerogradient(:top), Zerogradient(:bottom)],
        v=[periodic..., Zerogradient(:top), Zerogradient(:bottom)]))
    matrix(term) = get_sparse_matrix(first(assemble_monolithic_system(MonolithicSystem(
        [(term == Source(ConstantScalar(0.0))) → ScalarEquation(u, open_bcs.u)], [u]), nothing, config)))
    for op in (ScalarGrad{Linear,1}, VectorDiv{Linear,1}, GradDiv{Linear,1,1})
        A = matrix(op(one_cst, u))
        @test maximum(abs, A*ones(length(X))) < 1e-12
        @test maximum(abs, A'*ones(length(X))) < 1e-12
        @test norm(A) > 0
    end
    # central difference of f(x) = sin(2πx/L) on the uniform periodic grid
    k = 2π/(x1 - x0); f = sin.(k .* (X .- x0)); h = (x1 - x0)/10
    G = matrix(ScalarGrad{Linear,1}(one_cst, u))
    vol = [c.volume for c in mesh.cells]
    @test (G*f) ./ vol ≈ sin(k*h)/h .* cos.(k .* (X .- x0)) rtol=1e-8

    # nonlinear operators: the residual of f(u) is that of the linear operator acting on f(u)
    map = NonlinearMap(x -> x^2, x -> 2x)
    f_bcs = assign(region=mesh, (u=walls(1.0, 0.0),)).u
    w = ScalarField(mesh); w.values .= u.values .^ 2
    for (nonlinear, linear) in (
            (-Laplacian{Linear}(one_cst, map, u), φ -> -Laplacian{Linear}(one_cst, φ)),
            (Divergence{Upwind}(flux, map, u), φ -> Divergence{Upwind}(flux, φ)),
            (Divergence{Linear}(flux, map, u), φ -> Divergence{Linear}(flux, φ)))
        eqn = (nonlinear == Source(ConstantScalar(0.0))) → ScalarEquation(u, BCs.u)
        direct = (linear(w) == Source(ConstantScalar(0.0))) → ScalarEquation(w, f_bcs)
        r = similar(u.values); rd = similar(r)
        XCALibre.Solve.monolithic_residual!(r, MonolithicSystem([eqn], [u]), nothing, config)
        XCALibre.Solve.monolithic_residual!(rd, MonolithicSystem([direct], [w]), nothing, config)
        @test r ≈ rd atol=1e-11
    end
    # and Newton converges quadratically with it
    eqn = (-Laplacian{Linear}(one_cst, map, u) + NonLinearSi(map, u) == Source(one_cst)) → ScalarEquation(u, BCs.u)
    result = newton_solve!(eqn, config; newton=Newton(tol=1e-11))
    @test result.converged && result.iterations <= 9
end

# dT/dt = -T in every cell, exact solution exp(-t)
function decay(scheme, steps; rhs=T -> Si(ConstantScalar(1.0), T), solve=solve_monolithic!, T0=1.0)
    T = ScalarField(mesh); initialise!(T, T0)
    S = ScalarField(mesh); initialise!(S, 0.0)
    BCs = assign(region=mesh, (T=[Zerogradient(w) for w in W],))
    dt = 1.0/steps
    config = config_for(BCs; dt, iterations=3)
    eqn = (Time{scheme}(ConstantScalar(1.0), T) + rhs(T) == Source(S)) → ScalarEquation(T, BCs.T)
    sys = MonolithicSystem([eqn], [T])
    foreach(n -> solve(sys, config; time=n*dt), 1:steps)
    return T.values[1]
end

@testset "Time schemes in monolithic solves" begin
    exact = exp(-1)
    # a call is one step, whatever the number of outer iterations: backward Euler exactly
    @test decay(Euler, 10) ≈ (1/1.1)^10 rtol=1e-9
    errors = [abs(decay(CrankNicolson, n) - exact) for n in (20, 40, 80)]
    @info "Crank-Nicolson errors" errors
    @test 1.8 < log2(errors[2]/errors[3]) < 2.3

    # Newton on dT/dt = -T², T = 1/(1 + t)
    square(T) = NonLinearSi(NonlinearMap(x -> x^2, x -> 2x), T)
    newton(sys, config; time) = @test newton_solve!(sys, config; time, newton=Newton(tol=0.0, rtol=1e-11)).converged
    step(T, dt) = (sqrt(1 + 4dt*T) - 1)/(2dt) # backward Euler
    @test decay(Euler, 4; rhs=square, solve=newton) ≈ foldl((T, _) -> step(T, 0.25), 1:4; init=1.0) rtol=1e-8
    e = [abs(decay(CrankNicolson, n; rhs=square, solve=newton) - 0.5) for n in (20, 40, 80)]
    @test 1.8 < log2(e[2]/e[3]) < 2.3

    # vector equations keep time levels per component
    U = VectorField(mesh); initialise!(U, [1.0, 2.0, 0.0])
    BCs = assign(region=mesh, (U=[Zerogradient(w) for w in W],))
    eqn = (Time{CrankNicolson}(ConstantScalar(1.0), U) + Si(ConstantScalar(1.0), U)
        == Source(VectorField(mesh))) → VectorEquation(U, BCs.U)
    sys = MonolithicSystem([eqn], [U])
    config = config_for(BCs; dt=0.05)
    foreach(n -> solve_monolithic!(sys, config; time=0.05n), 1:20)
    @test U.x.values[1] ≈ exact rtol=2e-2
    @test U.y.values ≈ 2 .* U.x.values
    @test_throws ArgumentError solve_monolithic!(sys, config)
    # calls that would rebuild the history every step
    @test_throws ArgumentError newton_solve!(eqn, config; time=2.0)

    # the old density is that of the start of the step, also when it is an unknown: d(h T)/dt = 0, dh/dt = h
    h, T = ScalarField(mesh), ScalarField(mesh); initialise!(h, 1.0); initialise!(T, 3.0)
    BCs = assign(region=mesh, (h=[Zerogradient(w) for w in W], T=[Zerogradient(w) for w in W]))
    zero_src = Source(ConstantScalar(0.0))
    eq_h = (Time{Euler}(ConstantScalar(1.0), h) - Si(ConstantScalar(1.0), h) == zero_src) → ScalarEquation(h, BCs.h)
    eq_T = (Time{Euler}(h, T) == zero_src) → ScalarEquation(T, BCs.T)
    sys = MonolithicSystem([eq_h, eq_T], [h, T])
    foreach(_ -> solve_monolithic!(sys, config_for(BCs; dt=0.1, iterations=4)), 1:5)
    @test h.values[1] ≈ 0.9^-5 rtol=1e-8
    @test h.values[1]*T.values[1] ≈ 3 rtol=1e-8
end

@testset "Newton step rules and continuation" begin
    T = ScalarField(mesh)
    BCs = assign(region=mesh, (T=[Zerogradient(w) for w in W],))
    config = config_for(BCs)
    build(f, df, rhs) = MonolithicSystem([(NonLinearSi(NonlinearMap(f, df), T) == Source(ConstantScalar(rhs))) →
        ScalarEquation(T, BCs.T)], [T])
    # atan(T) = 0 from T = 3: the full step diverges, backtracking converges
    arctan = build(atan, x -> 1/(1 + x^2), 0.0)
    initialise!(T, 3.0)
    @test !newton_solve!(arctan, config; newton=Newton(maxiter=6)).converged
    initialise!(T, 3.0)
    result = newton_solve!(arctan, config; newton=Newton(step=Backtracking(), tol=1e-12))
    @test result.converged && issorted(result.residuals; rev=true)
    @test maximum(abs, T.values) < 1e-7
    @test_throws ArgumentError Damped(1.5)
    # an overflowing residual is not convergence
    initialise!(T, 1e200)
    @test !newton_solve!(build(x -> x^2, x -> 2x, 1.0), config; newton=Newton(rtol=1e-3)).converged
    # Extrapolated is exact in the Jacobian: a linear problem takes one step
    initialise!(T, 1.0)
    ex = assign(region=mesh, (T=[Dirichlet(:inlet, 2.0), Extrapolated(:outlet), Extrapolated(:top), Extrapolated(:bottom)],)).T
    eqn = (-Laplacian{Linear}(ConstantScalar(1.0), T) == Source(ConstantScalar(1.0))) → ScalarEquation(T, ex)
    @test newton_solve!(eqn, config; newton=Newton(tol=1e-7)).iterations == 2

    # T + T³ = λ up to λ = 10, and a path that cannot reach its end: T² = 1 - λ stops at λ = 1
    initialise!(T, 0.1)
    path = continuation_solve!(Continuation(stop=10.0, step=1.0), config; newton=Newton(tol=1e-10)) do λ
        build(x -> x + x^3, x -> 1 + 3x^2, λ)
    end
    @test path.converged && path.parameter == 10.0 && all(T.values .≈ 2.0)
    initialise!(T, 1.0)
    path = continuation_solve!(Continuation(stop=2.0, step=0.3, min_step=0.01), config) do λ
        build(x -> x^2, x -> 2x, 1 - λ)
    end
    @test !path.converged && 0.9 < path.parameter <= 1.0
    @test T.values[1]^2 ≈ 1 - path.parameter atol=1e-6
end
