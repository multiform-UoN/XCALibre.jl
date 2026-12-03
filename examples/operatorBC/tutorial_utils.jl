using XCALibre
using SparseArrays

import XCALibre.Solve: assemble_monolithic_system

function tutorial_straight_mesh()
    grids_dir = pkgdir(XCALibre, "examples", "0_GRIDS")
    mesh = UNV2D_mesh(joinpath(grids_dir, "quad40.unv"), scale=0.025)
    return mesh, adapt(CPU(), mesh)
end
