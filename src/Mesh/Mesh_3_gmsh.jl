export Gmsh2D_mesh, Gmsh3D_mesh

# methods in XCALibreGmshExt, loaded by `using Gmsh`

"""
    Gmsh2D_mesh(; scale=1, integer_type=Int64, float_type=Float64) -> Mesh2

Convert the mesh of the active Gmsh model (`using Gmsh`), with its physical groups as boundaries. In an MPI
run only rank 0 needs the model:

    mesh = distribute() do
        build_model() # gmsh calls, ending in Gmsh2D_mesh()
    end
"""
function Gmsh2D_mesh end

"""
    Gmsh3D_mesh(; scale=1, integer_type=Int64, float_type=Float64) -> Mesh3

Three-dimensional counterpart of [`Gmsh2D_mesh`](@ref).
"""
function Gmsh3D_mesh end
