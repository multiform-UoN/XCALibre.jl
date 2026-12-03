# Simply supported plate: Δ²φ = f with φ = Δφ = 0 on the walls, in two forms
#
# 1. One field: Biharmonic{Linear}(1) = Laplacian * Laplacian is the product A V⁻¹ A of two assembled Laplacians,
#    a 13-point stencil on quadrilaterals (two rings of neighbours). The intermediate field Δφ takes its
#    conditions with →.
# 2. A coupled pair of second-order equations with w = -Δφ, -Δw = f, w + Δφ = 0, on the one-ring stencil.
#    The first equation does not contain φ, so its diagonal block is zero and SchurSplit(φ) is the
#    preconditioner to use: its Schur complement is exact here.
#
# Both give the same φ to round-off. The pair also takes conditions on ∂ₙφ (clamped walls); the product does not.

using XCALibre, Printf

function plate(grid; single_field)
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
    if single_field
        plate_eqn = (((Biharmonic{Linear}(c) → BCs.w) == Source(f)) → BCs.phi)(phi)
        solve_monolithic!(MonolithicSystem([plate_eqn], [phi]), config; preconditioner=nothing) # sparse LU
    else
        balance = (-Laplacian{Linear}(c, w) == Source(f)) → ScalarEquation(phi, BCs.phi)
        curvature = (Si(c, w) + Laplacian{Linear}(c, phi) == Source(0.0)) → ScalarEquation(w, BCs.w)
        solve_monolithic!(MonolithicSystem([balance, curvature], [phi, w]), config; preconditioner=SchurSplit(phi))
    end
    return sqrt(sum(abs2, phi.values .- exact)/length(exact))
end

for single_field in (true, false)
    coarse, fine = plate("quad.unv"; single_field), plate("quad40.unv"; single_field)
    @printf("%s RMS error: %.2e (10 x 10), %.2e (40 x 40), order %.2f\n",
        single_field ? "one field: " : "pair:      ", coarse, fine, log(4, coarse/fine))
end
