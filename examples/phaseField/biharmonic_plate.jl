# Plates: Δ²φ = f on the unit square, simply supported (φ = Δφ = 0) and clamped (φ = ∂ₙφ = 0)
#
# 1. One field: Biharmonic{Linear}(1) = Laplacian * Laplacian is the product A V⁻¹ A of two assembled Laplacians,
#    a 13-point stencil on quadrilaterals (two rings of neighbours). The intermediate field Δφ takes its
#    conditions with →: Dirichlet(0) on a simply supported wall, Clamped on a clamped one (φ keeps its own
#    Dirichlet value and the product adds ∂ₙφ = 0).
# 2. A coupled pair of second-order equations with w = -Δφ, -Δw = f, w + Δφ = 0, on the one-ring stencil.
#    The first equation does not contain φ, so its diagonal block is zero and SchurSplit(φ) is the
#    preconditioner to use: its Schur complement is exact here. A clamped wall does not fit the pair, as it
#    puts two conditions on φ and none on w.
#
# The two forms give the same φ to round-off on the simply supported plate.

using XCALibre, Printf

s(x) = sinpi(x)^2; s2(x) = 2π^2*cospi(2x); s4(x) = -8π^4*cospi(2x) # sin²(πx) and its derivatives

function plate(grid; form)
    mesh = UNV2D_mesh(joinpath(pkgdir(XCALibre, "examples/0_GRIDS"), grid), scale=0.001) # unit square
    phi, w, f = (ScalarField(mesh) for _ in 1:3)
    x, y = [c.centre[1] for c in mesh.cells], [c.centre[2] for c in mesh.cells]
    walls = (:inlet, :outlet, :bottom, :top)
    if form === :clamped # φ = sin²(πx) sin²(πy)
        exact = s.(x) .* s.(y)
        f.values .= s4.(x) .* s.(y) .+ 2 .* s2.(x) .* s2.(y) .+ s.(x) .* s4.(y)
        BCs = assign(region=mesh, (phi=[Dirichlet(b, 0.0) for b in walls], w=[Clamped(b) for b in walls]))
    else                 # φ = sin(πx) sin(πy)
        exact = sinpi.(x) .* sinpi.(y)
        f.values .= 4π^4 .* exact
        BCs = assign(region=mesh, (phi=[Dirichlet(b, 0.0) for b in walls], w=[Dirichlet(b, 0.0) for b in walls]))
    end
    setup = SolverSetup(solver=Gmres(), preconditioner=Jacobi(), convergence=1e-10, relax=1.0)
    config = Configuration(solvers=(phi=setup,), schemes=(phi=Schemes(), w=Schemes()),
        runtime=Runtime(iterations=1, time_step=1.0, write_interval=-1),
        hardware=Hardware(backend=CPU(), workgroup=1024), boundaries=BCs)

    c = ConstantScalar(1.0)
    if form === :pair
        balance = (-Laplacian{Linear}(c, w) == Source(f)) → ScalarEquation(phi, BCs.phi)
        curvature = (Si(c, w) + Laplacian{Linear}(c, phi) == Source(0.0)) → ScalarEquation(w, BCs.w)
        solve_monolithic!(MonolithicSystem([balance, curvature], [phi, w]), config; preconditioner=SchurSplit(phi))
    else
        plate_eqn = (((Biharmonic{Linear}(c) → BCs.w) == Source(f)) → BCs.phi)(phi)
        # BlockJacobi() is a sparse LU of the one block here
        solve_monolithic!(MonolithicSystem([plate_eqn], [phi]), config; preconditioner=BlockJacobi())
    end
    return sqrt(sum(abs2, phi.values .- exact)/length(exact))
end

for (form, label) in ((:single_field, "simply supported, one field"), (:pair, "simply supported, pair     "),
        (:clamped, "clamped, one field         "))
    coarse, fine = plate("quad.unv"; form), plate("quad40.unv"; form)
    @printf("%s RMS error: %.2e (10 x 10), %.2e (40 x 40), order %.2f\n", label, coarse, fine, log(4, coarse/fine))
end
