# Start-up of simple shear of an Oldroyd-B fluid, with the exact solution
#
# The plate at y = 1 moves at speed 1 from t = 0 over a fluid without stress. The velocity is linear at all times:
#   τxy = ηp (1 - exp(-t/λ))
#   τxx = 2 ηp λ (1 - exp(-t/λ) (1 + t/λ))
# The first-order time scheme reproduces its own recursion to the accuracy of the linear solver, and the
# exact solution to O(dt).

include("oldroyd_common.jl")
using Printf

mesh = UNV2D_mesh(joinpath(pkgdir(XCALibre, "examples/0_GRIDS"), "quad.unv"), scale=0.001) # unit square
fluid = OldroydB(0.5, 0.5, 1.0)

shear(x, t, i) = x[2]
walls = [DirichletFunction(s, shear) for s in (:inlet, :outlet, :top, :bottom)]
still = [Dirichlet(s, 0.0) for s in (:inlet, :outlet, :top, :bottom)]
natural = [Zerogradient(s) for s in (:inlet, :outlet, :top, :bottom)]
BCs = assign(region=mesh, (u=walls, v=still, p=natural, xx=natural, yy=natural, xy=natural))

function startup(dt; t_end=2.0)
    (; ηp, λ) = fluid
    steps = round(Int, t_end/dt)
    f = oldroyd_run(mesh, BCs, fluid; dt, steps, initial=f -> f.u.values .= [c.centre[2] for c in mesh.cells])
    # recursion of the scheme
    xx = xy = 0.0
    for _ in 1:steps
        xx, xy = (xx/dt + 2xy)/(1/dt + 1/λ), (xy/dt + ηp/λ)/(1/dt + 1/λ)
    end
    recursion = max(maximum(abs, f.xx.values .- xx), maximum(abs, f.xy.values .- xy))
    s = t_end/λ
    exact = max(maximum(abs, f.xx.values .- 2ηp*λ*(1 - exp(-s)*(1 + s))), maximum(abs, f.xy.values .- ηp*(1 - exp(-s))))
    return recursion, exact
end

errors = map((0.1, 0.05, 0.025)) do dt
    recursion, exact = startup(dt)
    @printf("dt = %.3f: error against the recursion %.1e, against the exact solution %.2e\n", dt, recursion, exact)
    exact
end
@printf("order in time: %.2f, %.2f\n", log2(errors[1]/errors[2]), log2(errors[2]/errors[3]))
