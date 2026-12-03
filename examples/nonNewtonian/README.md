# XCALibre.jl Non-Newtonian Examples

This directory contains compact examples for the XCALibre non-Newtonian and
viscoelastic finite-volume machinery.  Keep these examples small and useful for
XCALibre users:

- `stokes_incomp_channel.jl`: Newtonian incompressible channel Stokes example.
- `stokes_incomp_bend.jl`: imported OpenFOAM bend-mesh Stokes example.
- `maxwell_incomp_channel.jl`: pressure-plus-stress Maxwell prototype.
- `oldroyd_incomp_channel.jl`: pressure-plus-stress Oldroyd-B prototype.
- `oldroyd_startup_shear.jl`: coupled Oldroyd-B, exact start-up of simple shear.
- `oldroyd_lid_cavity.jl`: coupled Oldroyd-B in a lid-driven cavity, against published values.
- `oldroyd_common.jl`: the coupled Oldroyd-B time loop of these two.
- `kv_incomp_channel.jl`: Kelvin-Voigt history prototype.
- `maxwell_objective_rates_channel.jl`: objective-rate comparison prototype.
- `branch_practical_up.jl`: practical `(u,p,tau)` formulation sketch.
- `branch_experimental_usigma.jl`: total-stress formulation sketch.
