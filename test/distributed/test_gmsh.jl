# A Gmsh mesh built on rank 0 only and distributed, against the serial solution, cell by cell
using XCALibre, PETSc, MPI, Test, Gmsh

MPI.Init()
comm = MPI.COMM_WORLD
rank = MPI.Comm_rank(comm)

# unit square with a hole, periodic left-right: the mesh of both ranks' opposite faces matches
function holed_square(h)
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    occ = gmsh.model.occ
    square, hole = occ.addRectangle(0, 0, 0, 1, 1), occ.addDisk(0.5, 0.5, 0, 0.2, 0.2)
    occ.cut([(2, square)], [(2, hole)])
    occ.synchronize()
    gmsh.option.setNumber("Mesh.MeshSizeMax", h)
    side(x) = gmsh.model.getEntitiesInBoundingBox(x - 1e-3, -1e-3, -1, x + 1e-3, 1 + 1e-3, 1, 1)[1][2]
    left, right = side(0), side(1)
    gmsh.model.mesh.setPeriodic(1, [right], [left], [1, 0, 0, 1, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1])
    walls = [t for (_, t) in gmsh.model.getEntities(1) if t ∉ (left, right)]
    for (name, tags) in ("left" => [left], "right" => [right], "walls" => walls)
        gmsh.model.setPhysicalName(1, gmsh.model.addPhysicalGroup(1, tags), name)
    end
    gmsh.model.mesh.generate(2)
    mesh = Gmsh2D_mesh()
    gmsh.finalize()
    return mesh
end

# heat source with periodic sides and cooled walls
function heated(mesh)
    T = ScalarField(mesh)
    pair = construct_periodic(mesh, CPU(), :left, :right)
    BCs = assign(region=mesh, (T=[pair..., Dirichlet(:walls, 0.0)],))
    config = Configuration(hardware=Hardware(backend=CPU(), workgroup=64), boundaries=BCs,
        solvers=(T=SolverSetup(solver=Gmres(), preconditioner=Jacobi(), convergence=1e-10, relax=1.0),),
        runtime=Runtime(iterations=1, time_step=1.0, write_interval=-1), schemes=(T=Schemes(),))
    c = ConstantScalar(1.0)
    f = ScalarField(mesh)
    f.values .= [1 + sinpi(2x.centre[1]) for x in mesh.cells]
    eqn = (-Laplacian{Linear}(c, T) == Source(f)) → ScalarEquation(T, BCs.T)
    solve_monolithic!(MonolithicSystem([eqn], [T]), [BCs.T], config; preconditioner=BlockJacobi(), rtol=1e-12)
    T
end

h = 0.05
ref = MPI.bcast(rank == 0 ? collect(heated(holed_square(h)).values) : nothing, comm; root=0)
dm = distribute(() -> holed_square(h); comm, periodic_patches=((:left, :right),))
@testset "Gmsh mesh on $(MPI.Comm_size(comm)) ranks (rank $rank)" begin
    T = heated(dm)
    @test maximum(abs.(T.values .- ref[dm.orig_cells])) < 1e-9*maximum(abs, ref)
    @test 0 < dm.partition.n_owned <= length(ref) # owns part of the mesh
end
