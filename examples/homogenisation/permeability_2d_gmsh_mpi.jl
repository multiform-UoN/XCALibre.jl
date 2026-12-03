# Permeability of a square array of cylinders: coupled Stokes flow on a Gmsh mesh, in serial or with MPI
#
#   julia --project permeability_2d_gmsh_mpi.jl
#   mpiexec -n 4 julia --project permeability_2d_gmsh_mpi.jl     (mpiexec from MPI.jl: MPI.mpiexec())
#
# Only rank 0 calls Gmsh; `distribute` sends every rank its part. The cell is [-1, 1]² with a cylinder of radius 0.5,
# periodic in x and y, and a unit body force along x (μ = 1). Then K = mean of u over the whole cell; the
# Drummond-Tahir series for this array gives K = 0.07983. Velocity and pressure are one system.
#
# On macOS, if `using Gmsh` fails under mpiexec with "Library not loaded: libbz2", DYLD_FALLBACK_LIBRARY_PATH is
# set in the shell without /usr/lib: unset it or append /usr/lib.

using XCALibre, PETSc, MPI, Gmsh, Printf

function unit_cell(h)
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.option.setNumber("Mesh.MeshSizeMax", h)
    occ = gmsh.model.occ
    occ.cut([(2, occ.addRectangle(-1, -1, 0, 2, 2))], [(2, occ.addDisk(0, 0, 0, 0.5, 0.5))])
    occ.synchronize()
    side(x1, y1, x2, y2) = gmsh.model.getEntitiesInBoundingBox(x1 - 1e-3, y1 - 1e-3, -1, x2 + 1e-3, y2 + 1e-3, 1, 1)[1][2]
    sides = (left=side(-1, -1, -1, 1), right=side(1, -1, 1, 1), bottom=side(-1, -1, 1, -1), top=side(-1, 1, 1, 1))
    gmsh.model.mesh.setPeriodic(1, [sides.right], [sides.left], [1, 0, 0, 2, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1])
    gmsh.model.mesh.setPeriodic(1, [sides.top], [sides.bottom], [1, 0, 0, 0, 0, 1, 0, 2, 0, 0, 1, 0, 0, 0, 0, 1])
    cylinder = [t for (_, t) in gmsh.model.getEntities(1) if t ∉ values(sides)]
    for (name, tags) in pairs((; map(t -> [t], sides)..., cylinder))
        gmsh.model.setPhysicalName(1, gmsh.model.addPhysicalGroup(1, tags), String(name))
    end
    gmsh.model.mesh.generate(2)
    mesh = Gmsh2D_mesh()
    gmsh.finalize()
    return mesh
end

h = parse(Float64, get(ARGS, 1, "0.03"))
mesh = distribute(() -> unit_cell(h); periodic_patches=((:left, :right), (:bottom, :top)))

u, v, p = (ScalarField(mesh) for _ in 1:3)
pairs_xy = [construct_periodic(mesh, CPU(), :left, :right)..., construct_periodic(mesh, CPU(), :bottom, :top)...]
noslip = [pairs_xy..., Dirichlet(:cylinder, 0.0)]
BCs = assign(region=mesh, (u=noslip, v=noslip, p=[pairs_xy..., Zerogradient(:cylinder)]))
setup = SolverSetup(solver=Gmres(), preconditioner=Jacobi(), convergence=1e-10, relax=1.0)
config = Configuration(solvers=(u=setup,), schemes=(u=Schemes(), v=Schemes(), p=Schemes()),
    runtime=Runtime(iterations=1, time_step=1.0, write_interval=-1),
    hardware=Hardware(backend=CPU(), workgroup=1024), boundaries=BCs)

c, stabilisation = ConstantScalar(1.0), ConstantScalar(0.1h^2)
momentum(i, force) = -Laplacian{Linear}(c) + ScalarGrad{Linear,i}(c, p) == Source(force)
continuity = -Laplacian{Linear}(stabilisation) + VectorDiv{Linear,1}(c, u) + VectorDiv{Linear,2}(c, v) == Source(0.0)
system = MonolithicSystem([(momentum(1, 1.0) → BCs.u)(u), (momentum(2, 0.0) → BCs.v)(v), (continuity → BCs.p)(p)],
    [u, v, p])
amg = AMG(SmoothedAggregation(); coarsest=50)
out = solve_monolithic!(system, config; reference=(p, 0.0, 1), diagnostics=true,
    preconditioner=SchurSplit(p; viscosity=1.0, primary=amg, schur=amg))

owned = 1:n_owned_cells(mesh)
K = global_sum(sum(u.values[owned] .* mesh.cell_volume[owned]), mesh)/4
cells = global_sum(length(owned), mesh)
is_root() && @printf("%d cells on %d ranks, %d GMRES iterations: K = %.5f (Drummond-Tahir 0.07983)\n",
    cells, MPI.Comm_size(MPI.COMM_WORLD), out.linear[end].iterations, K)
