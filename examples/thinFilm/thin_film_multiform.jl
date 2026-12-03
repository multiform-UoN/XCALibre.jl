# Thin film levelled by surface tension, with a mobility model and a coupled biomass
#
#   ∂h/∂t = ∇·(M(h) ∇p),    p = -γ Δh + Π(h) - σ(b),    ∂b/∂t = Db Δb
#
# h and p are one monolithic system, so the fourth-order term is implicit. The mobility on the faces and Π(h)
# are updated in a few outer iterations. Run without Π and b, a small perturbation cos(kx) of a flat film must
# decay at the rate γ M k⁴, which is checked first.

using XCALibre, Printf

mobility = (viscous=(h, μ) -> h^3/(3μ), darcy=(h, μ) -> h/μ)

# film step: h and p at the new time from h_old, with `Π` and `active` stress fields, outer iterations
function film_step!(h, p, h_old, M, Π, active, γ, dt, BCs, config, outer)
    mesh = h.mesh
    Mf, source = FaceScalarField(mesh), ScalarField(mesh)
    storage, old, c = ConstantScalar(1/dt), ScalarField(mesh), ConstantScalar(1.0)
    old.values .= h_old ./ dt
    for _ in 1:outer
        M_cells = M.(h.values)
        for fID in eachindex(Mf.values)
            a, b = mesh.faces[fID].ownerCells
            Mf.values[fID] = (M_cells[a] + M_cells[b])/2 # boundary faces have the same owner twice
        end
        source.values .= Π.(h.values) .- active.values
        mass = (Si(storage, h) - Laplacian{Linear}(Mf, p) == Source(old)) → ScalarEquation(h, BCs.h)
        capillarity = (Si(c, p) + Laplacian{Linear}(ConstantScalar(γ), h) == Source(source)) → ScalarEquation(p, BCs.p)
        solve_monolithic!(MonolithicSystem([mass, capillarity], [h, p]), config; preconditioner=BlockJacobi(),
            rtol=1e-12)
    end
end

mesh = UNV2D_mesh(joinpath(pkgdir(XCALibre, "examples/0_GRIDS"), "quad40.unv"), scale=0.001) # unit square
natural = [Zerogradient(b.name) for b in mesh.boundaries]
BCs = assign(region=mesh, (h=natural, p=natural, b=natural))
setup = SolverSetup(solver=Gmres(), preconditioner=Jacobi(), convergence=1e-10, relax=1.0)
config(dt) = Configuration(solvers=(h=setup, b=setup), schemes=(h=Schemes(), p=Schemes(), b=Schemes()),
    runtime=Runtime(iterations=1, time_step=dt, write_interval=-1),
    hardware=Hardware(backend=CPU(), workgroup=1024), boundaries=BCs)

# 1. Verification: decay of h = 0.1 + 1e-4 cos(πx), M constant to first order
γ, μ, h0, k = 1.0, 1.0, 0.1, π
M = h -> mobility.viscous(h, μ)
rate = γ*M(h0)*k^4
dt = 0.02/rate
h, p, zero_stress = (ScalarField(mesh) for _ in 1:3)
shape = [cos(k*c.centre[1]) for c in mesh.cells]
h.values .= h0 .+ 1e-4 .* shape
amplitude() = 2sum((h.values .- h0) .* shape)/length(shape)
a0 = amplitude()
for _ in 1:50
    film_step!(h, p, copy(h.values), M, h -> 0.0, zero_stress, γ, dt, BCs, config(dt), 2)
end
@printf("decay rate of a perturbation: %.4f, backward Euler gives %.4f and γMk⁴ is %.4f\n",
    -log(amplitude()/a0)/(50dt), log(1 + rate*dt)/dt, rate)

# 2. Film on a biomass layer with disjoining pressure
model = mobility.viscous # or mobility.darcy
γ, Db, dt = 1e-3, 1e-4, 0.01
Π(h) = 1e-4/(h^3 + 1e-6)
σ(b) = 0.5b
h.values .= 0.1 .+ 0.001 .* [cospi(3c.centre[1])*cospi(2c.centre[2]) for c in mesh.cells]
p.values .= 0.0
b, active = ScalarField(mesh), ScalarField(mesh)
b.values .= [0.01exp(-40*((c.centre[1] - 0.5)^2 + (c.centre[2] - 0.5)^2)) for c in mesh.cells]
b_eqn = (Time{Euler}(b) - Laplacian{Linear}(ConstantScalar(Db), b) == Source(0.0)) → ScalarEquation(b, BCs.b)
biomass = MonolithicSystem([b_eqn], [b])
volume() = sum(h.values .* mesh.cell_volume)
v0 = volume()
for step in 1:50
    solve_monolithic!(biomass, config(dt); time=step*dt, preconditioner=BlockJacobi())
    active.values .= σ.(b.values)
    film_step!(h, p, copy(h.values), h -> model(h, μ), Π, active, γ, dt, BCs, config(dt), 3)
    step % 10 == 0 && @printf("step %2d: h in [%.5f, %.5f], relative volume change %.1e\n",
        step, extrema(h.values)..., volume()/v0 - 1)
end
