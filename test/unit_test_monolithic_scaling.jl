using XCALibre
using Test
using LinearAlgebra
using SparseArrays
using SparseMatricesCSR
using Random

grids_dir = pkgdir(XCALibre, "examples/0_GRIDS")
mesh = UNV2D_mesh(joinpath(grids_dir, "laplace_2d_mesh.unv"))
backend = CPU()
mesh_dev = adapt(backend, mesh)
walls = (:left_wall, :upper_wall, :right_wall, :bottom_wall)

function scaling_config(names, bcs; iterations=1)
    Configuration(
        hardware=Hardware(backend=backend, workgroup=1024),
        runtime=Runtime(iterations=iterations, time_step=1.0, write_interval=-1),
        schemes=NamedTuple{names}(Tuple(Schemes(laplacian=Linear) for _ in names)),
        solvers=NamedTuple{names}(Tuple(
            SolverSetup(solver=Gmres(), preconditioner=Jacobi(), convergence=1e-10, relax=1.0)
            for _ in names)),
        boundaries=bcs,
    )
end

@testset "Monolithic active blocks and block-Jacobi" begin
    # One-way coupling: a does not see b, b sees a. Block (1, 2) is structurally zero.
    a = ScalarField(mesh_dev); initialise!(a, 0.0)
    b = ScalarField(mesh_dev); initialise!(b, 0.0)
    BCs = assign(
        region=mesh_dev,
        (
            a = [Dirichlet(:left_wall, 1.0), Dirichlet(:right_wall, 0.0),
                 Zerogradient(:upper_wall), Zerogradient(:bottom_wall)],
            b = [Dirichlet(name, 0.0) for name in walls],
        )
    )
    L_a = (-Laplacian{Linear}(ConstantScalar(1.0)) == Source(0.0)) → BCs.a
    L_b = (
        -Laplacian{Linear}(ConstantScalar(1.0))
        - Laplacian{Linear}(ConstantScalar(0.5), a)
        == Source(1.0)
    ) → BCs.b
    sys = MonolithicSystem([L_a(a), L_b(b)], [a, b])
    config = scaling_config((:a, :b), BCs)

    pattern = XCALibre.Solve._monolithic_block_pattern(sys)
    @test pattern == Bool[1 0; 1 1]

    A_csr, rhs = XCALibre.Solve.assemble_monolithic_system(sys, nothing, config)
    n = sys.n_cells
    A = get_sparse_matrix(A_csr)
    @test nnz(A[field_rows(sys, a), field_rows(sys, b)]) == 0
    x_direct = get_sparse_matrix(A_csr) \ rhs

    plain = solve_monolithic!(sys, config; diagnostics=true)
    x_plain = XCALibre.Solve.extract_global_vector(sys)
    initialise!(a, 0.0); initialise!(b, 0.0)
    bj = solve_monolithic!(sys, config; preconditioner=BlockJacobi(), diagnostics=true)
    x_bj = XCALibre.Solve.extract_global_vector(sys)

    @test norm(x_plain - x_direct) <= 1e-7 * norm(x_direct)
    @test norm(x_bj - x_direct) <= 1e-7 * norm(x_direct)
    # block lower-triangular: M⁻¹A = I + nilpotent, so GMRES needs at most two iterations
    @test bj.linear[end].iterations <= 3
    @test bj.linear[end].iterations < plain.linear[end].iterations

    # neither block is weaker than its coupling: SchurSplit() refuses to guess
    @test_throws ArgumentError solve_monolithic!(sys, config; preconditioner=SchurSplit())
end

@testset "Monolithic Newton with equilibration and block-Jacobi" begin
    # -k lap(T) + k T² = 4k with T = 2 on the walls: solution T = 2, for any scale k
    k = 1e6
    T = ScalarField(mesh_dev); initialise!(T, 1.0)
    BCs = assign(region=mesh_dev, (T=[Dirichlet(name, 2.0) for name in walls],))
    L_T = (
        -Laplacian{Linear}(ConstantScalar(k)) +
        NonLinearSi(x -> k*x^2, x -> 2k*x) == Source(4k)
    ) → BCs.T
    sys = MonolithicSystem([L_T(T)], [T])
    config = scaling_config((:T,), BCs; iterations=12)

    result = newton_solve!(sys, config; newton=Newton(tol=1e-3), equilibrate=true, preconditioner=BlockJacobi())
    @test result.converged
    @test all(isapprox.(T.values, 2.0; atol=1e-8))
    @test length(result.linear_iterations) == result.iterations - 1
    # one exact block: every correction solve is a single preconditioned iteration
    @test all(<=(2), result.linear_iterations)
end

@testset "Schur preconditioner algebra" begin
    # [D Bᵀ; B C] with D diagonal: S = C - B D⁻¹ Bᵀ is the exact Schur complement
    n = 30
    D = spdiagm(0 => 2.0 .+ (1:n) ./ n)
    B = 0.1 * sprand(MersenneTwister(1), n, n, 0.2) + 0.1I
    C = spdiagm(0 => fill(1e-3, n))
    A = [D B'; B C]
    order = vec([1:n (n+1):2n]') # unknowns of a cell together
    A = A[order, order]
    A_csr = SparseMatrixCSR(A)
    P = MonolithicSchur(A_csr, 2, [2])
    z = collect(range(-1, 1; length=2n))
    S = C - B * (D \ B')
    zu, zp = z[1:2:end], z[2:2:end]
    Pz = vec([D*zu + B'*zp S*zp]')
    y = similar(z)
    ldiv!(y, P, Pz)
    @test y ≈ z
    # exact S: P⁻¹A = I + N with N² = 0, so GMRES converges in two iterations
    PinvA = similar(Matrix(A))
    for j in 1:2n
        ldiv!(view(PinvA, :, j), P, Vector(A[:, j]))
    end
    N = PinvA - I
    @test norm(N * N) <= 1e-10 * max(norm(N), 1)
    @test XCALibre.Solve._auto_schur_blocks(A_csr, 2) == [2]

    # refactorisation into the previous LU objects (same pattern) gives the same preconditioner
    A_csr.nzval .*= 2
    P2 = MonolithicSchur(A_csr, 2, [2]; previous=P)
    @test P2.FA === P.FA && P2.FS === P.FS
    y2 = similar(z); ldiv!(y2, P2, Pz)
    @test y2 ≈ z ./ 2
    BJ = MonolithicBlockJacobi(A_csr, 2)
    BJ2 = MonolithicBlockJacobi(A_csr, 2; previous=BJ)
    @test BJ2.factors[1] === BJ.factors[1]
end

@testset "Schur preconditioner on weakly stabilised Stokes" begin
    u = ScalarField(mesh_dev); initialise!(u, 0.0)
    v = ScalarField(mesh_dev); initialise!(v, 0.0)
    p = ScalarField(mesh_dev); initialise!(p, 0.0)
    BCs = assign(
        region=mesh_dev,
        (
            u = [Dirichlet(:upper_wall, 1.0), Dirichlet(:left_wall, 0.0),
                 Dirichlet(:right_wall, 0.0), Dirichlet(:bottom_wall, 0.0)],
            v = [Dirichlet(name, 0.0) for name in walls],
            p = [Zerogradient(name) for name in walls],
        )
    )
    one_cst = ConstantScalar(1.0)
    L_u = (-Laplacian{Linear}(one_cst) + ScalarGrad{Linear,1}(one_cst, p) == Source(0.0)) → BCs.u
    L_v = (-Laplacian{Linear}(one_cst) + ScalarGrad{Linear,2}(one_cst, p) == Source(0.0)) → BCs.v
    L_p = (
        -Laplacian{Linear}(ConstantScalar(1e-4))
        + VectorDiv{Linear,1}(one_cst, u) + VectorDiv{Linear,2}(one_cst, v)
        == Source(0.0)
    ) → BCs.p
    sys = MonolithicSystem([L_u(u), L_v(v), L_p(p)], [u, v, p])
    config = scaling_config((:u, :v, :p), BCs)
    reference = (3, 0.0, 1)

    A_csr, rhs = XCALibre.Solve.assemble_monolithic_system(sys, nothing, config)
    XCALibre.Solve.apply_monolithic_reference!(A_csr, rhs, sys, 3, 0.0, 1)
    x_direct = get_sparse_matrix(A_csr) \ rhs
    @test XCALibre.Solve._auto_schur_blocks(A_csr, 3) == [3]

    its = Dict{String,Int}()
    for (name, pc) in [("blockjacobi", BlockJacobi()), ("schur", SchurSplit(p)), ("auto", SchurSplit())]
        foreach(f -> initialise!(f, 0.0), (u, v, p))
        d = solve_monolithic!(sys, config; reference, preconditioner=pc, diagnostics=true)
        x = XCALibre.Solve.extract_global_vector(sys)
        @test d.linear[end].solved
        @test norm(x - x_direct) <= 1e-7 * norm(x_direct)
        its[name] = d.linear[end].iterations
    end
    @test its["schur"] == its["auto"]
    @test its["schur"] < its["blockjacobi"]
end

@testset "Schur mass approximation with h²-scaled stabilisation" begin
    # lid cavity, Stokes with pressure stabilisation ε = α h²: C + V/μ is h-uniform, SIMPLE is not
    function cavity_iterations(grid, alpha, pc_of)
        m = adapt(backend, UNV2D_mesh(joinpath(grids_dir, grid), scale=0.025))
        vol = [c.volume for c in m.cells]
        ε = alpha * sum(vol) / length(vol)
        W = (:top, :bottom, :inlet, :outlet)
        u = ScalarField(m); v = ScalarField(m); p = ScalarField(m)
        foreach(f -> initialise!(f, 0.0), (u, v, p))
        BCs = assign(region=m, (
            u = [Dirichlet(:top, 1.0), Dirichlet(:bottom, 0.0), Dirichlet(:inlet, 0.0),
                 Dirichlet(:outlet, 0.0)],
            v = [Dirichlet(w, 0.0) for w in W],
            p = [Zerogradient(w) for w in W],
        ))
        one_cst = ConstantScalar(1.0)
        L_u = (-Laplacian{Linear}(one_cst) + ScalarGrad{Linear,1}(one_cst, p) == Source(0.0)) → BCs.u
        L_v = (-Laplacian{Linear}(one_cst) + ScalarGrad{Linear,2}(one_cst, p) == Source(0.0)) → BCs.v
        L_p = (-Laplacian{Linear}(ConstantScalar(ε)) + VectorDiv{Linear,1}(one_cst, u)
               + VectorDiv{Linear,2}(one_cst, v) == Source(0.0)) → BCs.p
        sys = MonolithicSystem([L_u(u), L_v(v), L_p(p)], [u, v, p])
        config = scaling_config((:u, :v, :p), BCs)
        d = solve_monolithic!(sys, config; reference=(3, 0.0, 1), preconditioner=pc_of(p),
                              diagnostics=true)
        @test d.linear[end].solved
        return d.linear[end].iterations
    end
    grids = ("quad.unv", "quad40.unv")   # 100 and 1600 cells
    mass = [cavity_iterations(g, 1.0, p -> SchurSplit(p; viscosity=1.0)) for g in grids]
    forced = [cavity_iterations(g, 1.0, p -> SchurSplit(p; approximation=:mass, viscosity=1.0))
              for g in grids]
    simple = [cavity_iterations(g, 1.0, p -> SchurSplit(p; approximation=:diag)) for g in grids]
    @test mass == forced                 # :auto picks :mass for ε = h²
    @test mass[2] <= 1.7 * mass[1]       # measured 15 → 23 (→ 27 at 10⁴ cells)
    @test simple[2] >= 2.5 * simple[1]   # measured 12 → 35 (→ 67)
    @test mass[2] < simple[2]
    # under-stabilised (ε = h²/4000): :auto falls back to :diag
    weak_auto = cavity_iterations("quad40.unv", 1e-3, p -> SchurSplit(p; viscosity=1.0))
    weak_diag = cavity_iterations("quad40.unv", 1e-3, p -> SchurSplit(p; approximation=:diag))
    @test weak_auto == weak_diag
    @test_throws ArgumentError cavity_iterations("quad.unv", 1.0, p -> SchurSplit(p; approximation=:mass))
end

@testset "AMG field blocks" begin
    u = ScalarField(mesh_dev); initialise!(u, 0.0)
    v = ScalarField(mesh_dev); initialise!(v, 0.0)
    BCs = assign(region=mesh_dev, (
        u = [Dirichlet(name, 0.0) for name in walls],
        v = [Dirichlet(name, 1.0) for name in walls]))
    L_u = (-Laplacian{Linear}(ConstantScalar(1.0)) + Si(ConstantScalar(0.1), v) == Source(1.0)) → BCs.u
    L_v = (-Laplacian{Linear}(ConstantScalar(2.0)) + Si(ConstantScalar(0.1), u) == Source(1.0)) → BCs.v
    sys = MonolithicSystem([L_u(u), L_v(v)], [u, v])
    config = scaling_config((:u, :v), BCs)
    A_csr, rhs = XCALibre.Solve.assemble_monolithic_system(sys, nothing, config)
    n = sys.n_cells
    x_direct = get_sparse_matrix(A_csr) \ rhs

    # the V-cycle is a fixed linear operator, also through the public constructor
    for amg in (AMG(), AMG(SmoothedAggregation()), AMG(coarsest=10))
        P = MonolithicBlockJacobi(A_csr, 2; block=amg)
        @test P.factors[1] isa XCALibre.Solve.AMGBlock
        rng = MersenneTwister(2)
        x1, x2 = randn(rng, 2n), randn(rng, 2n)
        y1, y2, y3 = (similar(x1) for _ in 1:3)
        ldiv!(y1, P, x1); ldiv!(y2, P, x2); ldiv!(y3, P, 2 .* x1 .- 3 .* x2)
        @test y3 ≈ 2 .* y1 .- 3 .* y2
        # same pattern: the hierarchy is kept
        Q = MonolithicBlockJacobi(A_csr, 2; block=amg, previous=P)
        @test Q.factors[1].workspace === P.factors[1].workspace
    end

    for pc in (BlockJacobi(AMG(coarsest=10)), AMG())
        foreach(f -> initialise!(f, 0.0), (u, v))
        d = solve_monolithic!(sys, config; preconditioner=pc, diagnostics=true)
        @test d.linear[end].solved
        @test norm(XCALibre.Solve.extract_global_vector(sys) - x_direct) <= 1e-7 * norm(x_direct)
    end

    # blocks AMG cannot coarsen fall back to LU: diagonal, and singular pairwise coarse operator
    solver = XCALibre.Solve._block_solver
    D = spdiagm(0 => [1.0, 2.0, 4.0])
    @test solver(AMG(), D, XCALibre.Solve._CPU_HARDWARE) \ [1.0, 2.0, 4.0] ≈ ones(3)
    B = blockdiag(sparse([1.0 2.0; -2.0 -1.0]), sparse([1.0 2.0; -2.0 -1.0]))
    @test B * (solver(AMG(), B, XCALibre.Solve._CPU_HARDWARE) \ ones(4)) ≈ ones(4)
    @test_throws ArgumentError BlockJacobi(Jacobi())
    @test_throws ArgumentError BlockJacobi(AMG(native=NativeAMG(coarse=Iterative())))
end

@testset "AMG blocks in the Schur preconditioner" begin
    m = adapt(backend, UNV2D_mesh(joinpath(grids_dir, "quad40.unv"), scale=0.025))
    vol = [c.volume for c in m.cells]
    u = ScalarField(m); v = ScalarField(m); p = ScalarField(m)
    W = (:top, :bottom, :inlet, :outlet)
    BCs = assign(region=m, (
        u = [Dirichlet(:top, 1.0), Dirichlet(:bottom, 0.0), Dirichlet(:inlet, 0.0), Dirichlet(:outlet, 0.0)],
        v = [Dirichlet(w, 0.0) for w in W],
        p = [Zerogradient(w) for w in W]))
    one_cst = ConstantScalar(1.0)
    L_u = (-Laplacian{Linear}(one_cst) + ScalarGrad{Linear,1}(one_cst, p) == Source(0.0)) → BCs.u
    L_v = (-Laplacian{Linear}(one_cst) + ScalarGrad{Linear,2}(one_cst, p) == Source(0.0)) → BCs.v
    L_p = (-Laplacian{Linear}(ConstantScalar(sum(vol)/length(vol))) + VectorDiv{Linear,1}(one_cst, u)
           + VectorDiv{Linear,2}(one_cst, v) == Source(0.0)) → BCs.p
    sys = MonolithicSystem([L_u(u), L_v(v), L_p(p)], [u, v, p])
    config = scaling_config((:u, :v, :p), BCs)
    amg = AMG(SmoothedAggregation(); coarsest=50)
    function run(pc)
        foreach(f -> initialise!(f, 0.0), (u, v, p))
        d = solve_monolithic!(sys, config; reference=(3, 0.0, 1), preconditioner=pc, diagnostics=true)
        @test d.linear[end].solved
        vcat(u.values, v.values, p.values), d.linear[end].iterations
    end
    x_lu, its_lu = run(SchurSplit(p; viscosity=1.0))
    x_amg, its_amg = run(SchurSplit(p; viscosity=1.0, primary=amg, schur=amg))
    @info "Schur GMRES iterations" its_lu its_amg
    @test norm(x_amg - x_lu) <= 1e-6 * norm(x_lu)
    @test its_amg <= 4 * its_lu
end
