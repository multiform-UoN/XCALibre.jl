# Lid-driven cavity of an Oldroyd-B fluid without inertia: ηs/(ηs + ηp) = 0.5, De = λU/L = 0.5
#
# The lid moves at 16 U x²(1 - x)², which is zero at the corners. Reference (Sousa, Poole, Afonso, Pinho, Oliveira,
# Morozov, Alves, "Lid-driven cavity flow of viscoelastic liquids", J. Non-Newtonian Fluid Mech. 2016,
# arXiv:1603.02142, Tables 4 and 5):
#   De = 0.5        ψmin = -0.06978, vortex centre (0.467, 0.801)
#   Newtonian       ψmin = -0.08366
# First-order upwind stress advection is used here. Differences in ψmin, De = 0.5: -4.9% on 40², -1.3% on 100²
# (five minutes).

include("oldroyd_common.jl")
using Printf

mesh_name = get(ARGS, 1, "quad100.unv") # or quad40.unv
mesh = UNV2D_mesh(joinpath(pkgdir(XCALibre, "examples/0_GRIDS"), mesh_name), scale=0.001) # unit square
n = round(Int, sqrt(length(mesh.cells)))

walls = [Dirichlet(s, 0.0) for s in (:inlet, :outlet, :bottom)]
lid = DirichletFunction(:top, (x, t, i) -> 16x[1]^2*(1 - x[1])^2)
natural = [Zerogradient(s) for s in (:inlet, :outlet, :top, :bottom)]
BCs = assign(region=mesh, (u=[walls..., lid], v=[walls..., Dirichlet(:top, 0.0)], p=natural,
    xx=natural, yy=natural, xy=natural))

# minimum of the streamfunction ψ = ∫ u dy over the cells, with its position
function vortex(u)
    cell = zeros(Int, n, n)
    for (id, c) in enumerate(mesh.cells)
        cell[floor(Int, c.centre[1]*n) + 1, floor(Int, c.centre[2]*n) + 1] = id
    end
    ψ = [(sum(u[cell[i, k]] for k in 1:j) - u[cell[i, j]]/2)/n for i in 1:n, j in 1:n]
    ψmin, at = findmin(ψ)
    return ψmin, (at[1] - 0.5)/n, (at[2] - 0.5)/n
end

for (name, fluid, reference) in (("Newtonian", OldroydB(0.5, 0.5, 1e-3), -0.08366), ("De = 0.5", OldroydB(0.5, 0.5, 0.5), -0.06978))
    previous = Ref(0.0)
    steady(step, f) = (s = sum(abs, f.xx.values)/length(f.xx.values); done = abs(s - previous[]) < 1e-6*s;
        previous[] = s; done)
    f = oldroyd_run(mesh, BCs, fluid; dt=0.02, steps=600, monitor=steady)
    ψmin, x, y = vortex(f.u.values)
    @printf("%-10s ψmin = %.5f (%+.1f%% from the reference), vortex centre (%.3f, %.3f)\n",
        name, ψmin, 100(ψmin/reference - 1), x, y)
end
