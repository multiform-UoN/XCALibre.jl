# Simply supported plate: Δ²φ = f with φ = Δφ = 0 on the walls
#
# A fourth-order operator needs no wide stencil: with w = -Δφ it is a coupled pair of second-order equations,
#   -Δw = f,    w + Δφ = 0,
# with conditions on both φ and Δφ, and works on any mesh, on GPUs and with MPI. The first equation does not
# contain φ, so its diagonal block is zero and SchurSplit(φ) is the preconditioner to use: its Schur complement
# is exact here.

using XCALibre, Printf

function plate(grid)
    mesh = UNV2D_mesh(joinpath(pkgdir(XCALibre, "examples/0_GRIDS"), grid), scale=0.001) # unit square
    phi, w, f = (ScalarField(mesh) for _ in 1:3)
    exact = [sinpi(c.centre[1])*sinpi(c.centre[2]) for c in mesh.cells]
    f.values .= 4π^4 .* exact

    walls = [Dirichlet(s, 0.0) for s in (:inlet, :outlet, :bottom, :top)]
    BCs = assign(region=mesh, (phi=walls, w=walls))
    setup = SolverSetup(solver=Gmres(), preconditioner=Jacobi(), convergence=1e-10, relax=1.0)
    config = Configuration(solvers=(phi=setup,), schemes=(phi=Schemes(), w=Schemes()),
        runtime=Runtime(iterations=1, time_step=1.0, write_interval=-1),
        hardware=Hardware(backend=CPU(), workgroup=1024), boundaries=BCs)

    c = ConstantScalar(1.0)
    balance = (-Laplacian{Linear}(c, w) == Source(f)) → ScalarEquation(phi, BCs.phi)
    curvature = (Si(c, w) + Laplacian{Linear}(c, phi) == Source(0.0)) → ScalarEquation(w, BCs.w)
    solve_monolithic!(MonolithicSystem([balance, curvature], [phi, w]), config; preconditioner=SchurSplit(phi))
    return sqrt(sum(abs2, phi.values .- exact)/length(exact))
end

coarse, fine = plate("quad.unv"), plate("quad40.unv")
@printf("RMS error: %.2e (10 x 10), %.2e (40 x 40), order %.2f\n", coarse, fine, log(4, coarse/fine))
