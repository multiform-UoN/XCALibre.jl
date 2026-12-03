# Coupled 2D creeping flow of an Oldroyd-B fluid, shared by the oldroyd_*.jl examples
#
#   -div(2 ηs D) - div τ + ∇p = 0,   div u = 0
#   τ + λ (∂τ/∂t + u·∇τ - ∇uᵀ·τ - τ·∇u) = 2 ηp D       (upper-convected derivative)
#
# Velocity, pressure and stress are one monolithic system per time step. The coupling to ∇u is implicit; the
# stretching terms and the advecting flux are those of the previous step (first order in time).

using XCALibre, LinearAlgebra

struct OldroydB
    ηs::Float64 # solvent viscosity
    ηp::Float64 # polymer viscosity
    λ::Float64  # relaxation time
end

"""
    oldroyd_run(mesh, BCs, fluid; dt, steps, initial=nothing, monitor=(step, fields) -> nothing)

`BCs` holds the conditions of u, v, p, xx, yy and xy. Returns the fields `(; u, v, p, xx, yy, xy)`.
`monitor` is called after every step and stops the run when it returns `true`.
"""
function oldroyd_run(mesh, BCs, fluid::OldroydB; dt, steps, initial=nothing, monitor=(step, fields) -> nothing)
    (; ηs, ηp, λ) = fluid
    names = (:u, :v, :p, :xx, :yy, :xy)
    f = NamedTuple{names}(ntuple(_ -> ScalarField(mesh), 6))
    isnothing(initial) || initial(f)
    setup = SolverSetup(solver=Gmres(), preconditioner=Jacobi(), convergence=1e-10, relax=1.0)
    config = Configuration(solvers=(u=setup,), schemes=NamedTuple{names}(ntuple(_ -> Schemes(), 6)),
        runtime=Runtime(iterations=1, write_interval=-1, time_step=dt),
        hardware=Hardware(backend=CPU(), workgroup=1024), boundaries=BCs)

    ∇u, ∇v = Grad{Gauss}(f.u), Grad{Gauss}(f.v)
    uf, vf, flux = (FaceScalarField(mesh) for _ in 1:3)
    sxx, syy, sxy = (ScalarField(mesh) for _ in 1:3) # stretching
    normals = [x.normal*x.area for x in mesh.faces]

    c, G = ConstantScalar(1.0), ConstantScalar(ηp/λ)
    G2, relax, solvent = ConstantScalar(2ηp/λ), ConstantScalar(1/λ), ConstantScalar(ηs)
    h2 = sum(mesh.cell_volume)/length(mesh.cells)
    stabilisation = ConstantScalar(0.25h2/(ηs + ηp)) # pressure Laplacian, of the size of the truncation error

    momentum(i, a, b) = -Laplacian{Linear}(solvent) - ScalarGrad{Linear,1}(c, a) - ScalarGrad{Linear,2}(c, b) +
        ScalarGrad{Linear,i}(c, f.p) == Source(0.0)
    continuity = -Laplacian{Linear}(stabilisation) + VectorDiv{Linear,1}(c, f.u) + VectorDiv{Linear,2}(c, f.v) == Source(0.0)
    stress = Time{Euler}(c) + Divergence{BoundedUpwind}(flux) + Si(relax)
    equations = [
        (momentum(1, f.xx, f.xy) → BCs.u)(f.u),
        (momentum(2, f.xy, f.yy) → BCs.v)(f.v),
        (continuity → BCs.p)(f.p),
        ((stress - ScalarGrad{Linear,1}(G2, f.u) == Source(sxx)) → BCs.xx)(f.xx),
        ((stress - ScalarGrad{Linear,2}(G2, f.v) == Source(syy)) → BCs.yy)(f.yy),
        ((stress - ScalarGrad{Linear,2}(G, f.u) - ScalarGrad{Linear,1}(G, f.v) == Source(sxy)) → BCs.xy)(f.xy)]
    system = MonolithicSystem(equations, collect(f))

    for step in 1:steps
        grad!(∇u, uf, f.u, BCs.u, 0.0, config)
        grad!(∇v, vf, f.v, BCs.v, 0.0, config)
        flux.values .= [uf.values[i]*n[1] + vf.values[i]*n[2] for (i, n) in enumerate(normals)]
        (ux, uy), (vx, vy) = ((g.result.x.values, g.result.y.values) for g in (∇u, ∇v))
        xx, yy, xy = f.xx.values, f.yy.values, f.xy.values
        @. sxx.values = 2(ux*xx + uy*xy)
        @. syy.values = 2(vx*xy + vy*yy)
        @. sxy.values = vx*xx + uy*yy + (ux + vy)*xy
        solve_monolithic!(system, config; time=step*dt, reference=(f.p, 0.0, 1),
            preconditioner=SchurSplit(f.p; viscosity=ηs + ηp))
        monitor(step, f) === true && break
    end
    return f
end
