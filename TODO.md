# TODO: Roadmap for Advanced Upscaling & Coupled Solvers in XCALibre.jl

## Upstream Alignment

Status date: 29 July 2026 (last full audit).

The current `main` includes upstream v0.6.0 at `859d3a92`. The integration
merge is `810c2eee`. The post-merge CPU test suite has since grown to
969/969 tests passing. GPU execution was not available in the integration
environment, so GPU correctness still depends on hardware-backed CI.

The most promising identity for this software is:

> A typed, backend-aware finite-volume operator platform whose primary
> production application is CFD.

Upstream should continue to lead the mesh, field-storage, sparse-algebra,
backend, GPU-kernel, and production CFD layers. The fork's main contribution
should be a mathematical operator layer that lowers into those same
mechanisms. The goal is not to replace specialised SIMPLE, PISO, CPISO,
Godunov, multiphase, or thin-film algorithms with one universal nonlinear
solver. The goal is to let the same low-level finite-volume machinery also
support ADR, elasticity, Biot, phase-field, homogenisation, non-Newtonian, and
other PDE systems.

The central long-term contract should be:

> Define an operator once and execute it as an assembled equation, explicit
> residual, matrix-free action, Jacobian-vector product, or monolithic block
> contribution.

### Suggested layers

| Layer | Responsibility | Likely ownership |
|---|---|---|
| Mesh, fields, storage and backends | Geometry, connectivity, field types, CPU/GPU storage | Predominantly upstream |
| Local finite-volume kernels | Face fluxes, cell sources, interpolation, gradients | Predominantly upstream |
| Mathematical operator representation | Unbound templates, composition, scaling, nonlinear maps, cross-field binding | Fork, designed for possible upstream adoption |
| Normalisation and lowering | Canonical term order, BC lowering, scalar/vector traits, execution selection | Shared architectural boundary |
| Algorithms | SIMPLE/PISO family, Newton, Picard, JFNK, block solves | Specialised algorithms over common kernels |
| Applications and validation | CFD and general-PDE examples, manufactured solutions, benchmarks | Both |

### Principal risks

#### 1. Two overlapping boundary-condition paths

The production boundary path modifies the ordinary finite-volume coefficients.
The experimental boundary-action path expresses residual and Newton actions.
They currently duplicate parts of the BC semantics, and the action path is
CPU-only and allocation-heavy.

Note: this risk is about the production coefficient path versus the
experimental Newton/residual boundary-action path
(`Discretise_7_boundary_actions.jl`), and remains open. It is a distinct
concern from the two call *signatures* of `apply_boundary_conditions!`
(equation-owned vs positional BCs, both in `Discretise_5_apply_bcs.jl`) —
those two signatures were audited and confirmed to delegate to a single
shared `_apply_boundary_conditions!` implementation, so they cannot drift
into competing BC semantics. See `test/unit_test_bc_entrypoints.jl` for the
regression test.

Mitigation:
- Represent mathematical BC intent once.
- Lower that representation separately to assembled, explicit-residual,
  Newton-row, and device-kernel implementations.
- Keep the existing production GPU path authoritative until a replacement
  passes parity and performance tests.

#### 2. Hidden operator-ordering rules

The legacy discretisation expects a time term to occur first. Operator
composition now preserves that invariant, but the invariant should not remain
implicit in tuple ordering.

Status: an audit found that raw `TemplateTerm + TemplateTerm` composition
(e.g. `Laplacian(...) + Time(...)`) did *not* normalise order, silently
placing the time term second, while `Time(...) + Laplacian(...)` and
`PDEOperator + Time(...)` happened to be correct — an order-dependent
footgun. `ModelFramework_1_operations.jl` now normalises all four
composition orders (`TemplateTerm+TemplateTerm`, `PDEOperator+Time`,
`Time+PDEOperator`) so the time term is always placed first regardless of
the written order. See `test/unit_test_operator_ordering.jl`. The deeper
recommendation below (an explicit normalisation pass with term traits)
remains valid follow-up work — the fix here is a targeted patch, not the
full trait-based normalisation layer.

Mitigation:
- Add an explicit normalisation pass before binding/discretisation.
- Classify terms by traits such as temporal, face, cell, source, explicit and
  implicit.
- Test equivalent expressions written in different algebraic orders.

#### 3. Wrapper types leaking into generated discretisation

`ScaledFlux` required special unwrapping so generated code could determine
whether a source was scalar or vector. Similar wrapper combinations could
expose more hidden assumptions.

Status: term rebuilds go through `map_operator(f, term; fields)`, which
applies `f` to the innermost `Operator` and keeps `NonlinearOperator` and
`AffineOperator` (kernel and typed forms, `decompose`, gradient sync). A
tripwire in `test/unit_test_operator_wrappers.jl` fails when a new
`Operator(t.flux, ...)` rebuild appears in `src`, so an upstream rewrite of
the term mapping is caught at merge time. When upstream changes how terms
are mapped, wrap its new constructor call in `map_operator` rather than
adding wrapper methods by hand.

Mitigation:
- Define central traits such as `base_flux_type`, `value_rank`,
  `operator_kind`, `bound_field` and `coefficient_type`.
- Normalise nested wrappers before generated kernel selection.
- Test scaling, negation, affine wrapping and nonlinear wrapping together.

#### 4. Residual terminology is ambiguous

The code has several useful but distinct residuals: the algebraic residual
`A*phi - b`; an explicit discrete PDE residual; a nonlinear residual; and a
normalised linear-solver monitoring residual.

Mitigation:
- Give these separate public names and definitions.
- State whether BC contributions are included.
- State whether assembly or linearisation occurs during evaluation.
- Use the nonlinear/PDE residual, not the Krylov monitor, for Newton
  convergence.

#### 5. Mandatory scientific dependencies enlarge the core

Gmsh, ForwardDiff and Enzyme are direct dependencies even though many CFD
users do not need them. This increases installation and compilation burden
and may conflict with upstream's lean GPU philosophy.

Mitigation:
- Move Gmsh conversion into a Julia package extension/weak dependency.
- Make ForwardDiff and Enzyme optional AD backends.
- Retain analytic derivatives as the dependency-free nonlinear contract.

#### 6. Matrix-free evaluation lacks a mature preconditioning strategy

Residuals and finite-difference JVPs are useful, but difficult PDEs will not
be competitive without preconditioning.

Mitigation:
- Use matrix-free JVPs for Krylov actions.
- Assemble a cheaper approximate Jacobian for AMG, ILU or block
  preconditioning.
- Treat the matrix-free and assembled forms as complementary execution modes.

#### 7. Monolithic sparsity and solvers do not yet scale well

The current block sparsity builder allocates mesh-neighbour connectivity for
every possible variable block, including structurally zero blocks. The
default linear solve has no field-aware block preconditioner.

Status: the block pattern is taken from the terms of each equation
(`_monolithic_block_pattern`, diagonal blocks always kept) and only active
blocks are allocated. `newton_solve!` takes `equilibrate=true` like
`solve_monolithic!`, and both take `preconditioner=BlockJacobi()`
(`MonolithicBlockJacobi`: exact LU per field block, diagonal fallback for a
singular block). Newton returns `linear_iterations`. Saddle-point systems
take `preconditioner=SchurSplit(p)` or `SchurSplit()` (automatic: blocks weaker
than their coupling): `MonolithicSchur`, block upper-triangular with an
exact LU of the primary block and the Schur approximation `:mass`
(S = C ± V/mu, needs `SchurSplit(p; viscosity=mu)`), SIMPLE (`:diag`,
S = C - B diag(A)⁻¹ Bᵀ) or SIMPLEC (`:rowsum`); `:auto` (default of
`SchurSplit`) takes `:mass` when the viscosity is given and the pressure
stabilisation is h²-scaled (median |C_ii| mu/V_i >= 0.1), otherwise `:diag`.
Lid-driven cavity
with weak stabilisation (1e-4): GMRES 27/74/139 iterations on 100/1600/10000
cells against 131/786/not converged (3000) for block-Jacobi; Oldroyd-B
channel 2-5 per step; stabilised bend 4 (block-Jacobi 6, none 2176).
Tests: `test/unit_test_monolithic_scaling.jl`. The block preconditioners
refactorise into the LU objects of the previous outer/Newton iteration
(same pattern, UMFPACK keeps the symbolic analysis): Schur setup 0.23 s ->
0.057 s on 10000 cells, identical result.

Schur preconditioner, next steps (theory in splittingSchemes2,
`sec:monolithicSchur`):
1. With an h²-scaled stabilisation (ε = αh²/mu, as Brezzi-Pitkäranta or
   Rhie-Chow V/a_P in viscous flow) `:mass` is h-uniform: lid cavity
   100/1600/10000 cells, α = 0.1: 20/28/30 (`:diag` 20/56/110); α = 1:
   15/23/27 (12/35/67); α = 10: 10/17/22 (7/17/32). With a constant weak
   ε = 1e-4 (α ≈ 1e-5 to 1e-3) it is worse than `:diag` (51/179/150 against
   27/74/139): the checkerboard modes, invisible to collocated grad/div,
   have S ≈ C, which then is far below V/mu. Open: a Rhie-Chow-consistent
   stabilisation in the monolithic Stokes/Navier-Stokes examples so they
   get `:mass`; transient or convective momentum (Cahouet-Chabard
   S⁻¹ ≈ mu M⁻¹ + (Δt/ρ) L⁻¹, or PCD); arbitrary/weak stabilisation (LSC
   for stabilised discretisations, Elman-Howle-Shadid-Silvester-Tuminaro
   2008); the threshold of `:auto` is calibrated on Cartesian meshes only
   (`SCHUR_MASS_RATIO`).
2. Inexact inner solves: replace the LU of the primary block by one AMG
   V-cycle (upstream `AMG/`) per field block, with flexible GMRES when the
   inner solve is itself a Krylov method. Needed for meshes beyond ~1e5
   cells, and for GPU (LU is CPU only).
3. S by AMG instead of LU (S keeps a compact second-neighbour stencil).
4. Lagged numeric factorisation: refactorise every k Newton steps, or when
   the Krylov count grows past a threshold (`preconditioner_refresh`).
   Symbolic reuse is done.
5. Viscoelastic (u, p, tau): eliminate the stress first with the cell-local
   dense elimination of splittingSchemes2 (the stress block is mass-like
   plus transport), then the u-p Schur complement; compare with the
   current single split (tau in the primary block, exact LU).
6. Block lower-triangular and symmetric (block LDU) variants, and the
   interplay with `equilibrate` (S is built from the scaled matrix; check
   that the automatic Schur-block detection is scale invariant).
7. Expose the same preconditioners to the segregated algorithms (SIMPLE /
   PISO pressure equation is this S applied once, without Krylov).

Mitigation:
- Declare the block dependency graph before allocating sparsity.
- Allocate only active blocks.
- Develop field scaling, null-space treatment, field splits and Schur
  approximations.

#### 8. CPU/GPU feature asymmetry

Nonlinear linearisation currently performs CPU loops and scalar AD calls.
Boundary actions also mutate CPU sparse matrices. A general API can therefore
appear backend-generic while failing only when executed on a GPU.

Mitigation:
- State backend support in each API contract.
- Add a minimal hardware-backed GPU smoke suite.
- Require inference, allocation and CPU/GPU parity checks for proposed
  upstream abstractions.

#### 9. Examples have mixed maturity

Validated tutorials, diagnostics, research experiments and pending designs
are currently stored near one another. A script starting successfully does
not necessarily establish numerical validity.

Mitigation:
- Classify examples as `validated`, `smoke`, `experimental`, `benchmark` or
  `design-sketch`.
- Record expected norms, convergence rates or reference values for validated
  cases.
- Keep external-data and long-running cases out of the fast test tier.

#### 10. The fork delta may become expensive to maintain

The fork adds substantial operator, solver and example functionality.
Repeated edits inside upstream solver files will make every future merge
harder.

Mitigation:
- Prefer new modules, extension methods and narrow hooks.
- Maintain a short list of deliberate upstream deviations.
- Merge upstream frequently.
- Review the upstream-relative diff after each release and remove obsolete
  compatibility code.

### Roadmap phases

**Phase 1: Synchronisation and package hygiene** — continue regular upstream
merges into `main`; avoid broad rewrites of production CFD solvers; classify
examples by maturity and expected runtime; move Gmsh and AD packages toward
optional extensions; add a small CPU smoke tier and at least one GPU smoke
job; document residual definitions and backend limitations.
Exit criteria: the working tree remains close enough to upstream that a
release merge is a reviewable semantic change rather than a rewrite; optional
PDE facilities do not impose unnecessary dependencies on core CFD users.

**Phase 2: Stable scalar operator contract** — formalise construction,
binding, normalisation and lowering as separate stages; stabilise scalar
time, divergence, Laplacian, implicit source and explicit source operators;
make operator scaling, signs and time ordering canonical; define a single
mathematical BC interface with multiple lowering targets; verify assembled
and explicit residual equivalence.
Exit criteria: a scalar ADR operator can be written once and used for
assembly, residual evaluation and JVP tests; equivalent operator expressions
lower to equivalent discrete equations.

**Phase 3: Nonlinear and matrix-free execution** — standardise nonlinear
residual evaluation; add reusable JVP workspaces for allocation-sensitive
solver loops; add analytic, ForwardDiff and Enzyme derivative backends
behind one contract; add a high-level matrix-free Krylov/JFNK driver; pair
matrix-free actions with assembled approximate preconditioners.
Exit criteria: JVPs pass directional-derivative comparisons; scalar Newton
and JFNK converge to the same manufactured solution; CPU and supported GPU
backends agree numerically.

**Phase 4: Scalable CPU monolithic nonlinear systems** — add backtracking or
another nonlinear globalization strategy; support multivariate nonlinear
maps and their off-diagonal Jacobian blocks; allocate only structurally
active block sparsity; add field scaling and block/Schur preconditioning;
compare assembled Jacobian actions with finite-difference JVPs; validate
nonlinear Robin conditions inside block systems.
Exit criteria: a nonlinear two-field manufactured problem shows quadratic
Newton convergence; vector decomposition produces the same solution as the
equivalent manually decomposed scalar system; representative saddle-point
systems converge with mesh-independent or acceptably growing Krylov
iteration counts.

**Phase 5: Production multiphysics and GPU strategy** — add block
preconditioners and Schur/field-split approximations; harden elasticity,
Biot, phase-field and viscoelastic systems; decide between assembled GPU
Jacobians and GPU JFNK with approximate preconditioners; add performance and
memory regression thresholds.
Exit criteria: representative coupled systems scale beyond demonstration
meshes; GPU execution is not merely API-compatible but
performance-competitive.

### Questions to discuss with Humberto

1. Does he see XCALibre primarily as a CFD solver or as a finite-volume
   platform whose main application is CFD?
2. Should equations own their BCs and solver setup, or should configuration
   remain the single owner?
3. What is the smallest acceptable operator protocol: face contribution, cell
   contribution, source contribution and BC contribution?
4. Should term ordering be an explicit lowering trait rather than tuple
   position?
5. Which residual definitions should be public and stable?
6. Is matrix-free execution desirable when an approximate matrix remains
   available for preconditioning?
7. Which features must be GPU-ready before merge, and which may initially be
   explicitly CPU-only?
8. Would he accept Gmsh, ForwardDiff and Enzyme as optional package
   extensions?
9. Should experimental block and nonlinear solvers live in the main package,
   an experimental namespace, or a companion package?
10. What inference, allocation, numerical-equivalence and performance gates
    should new abstractions satisfy?
11. How should field scaling, pressure gauges and block preconditioning be
    represented?
12. Would he support a staged upstream roadmap beginning with a linear Robin
    BC and a minimal scalar operator layer?

## COMPLETED

### Monolithic Block-Coupled Solvers
- `MonolithicSystem` assembles multiple scalar equations into a single block-sparse system
- Term-to-column routing via `field_to_idx` (objectid-based, no special coupling operator needed)
- `solve_monolithic!` solves the assembled block system
- Examples: `monolithic_quad_laplacian.jl`, `linear_elastic_2d.jl`, `cahn_hilliard_monolithic.jl`

### Newton Linearisation (ForwardDiff + Enzyme)
- `NonLinearSi(func)` — nonlinear implicit source, linearised per cell
- `NonlinearOperator` — wraps any differential operator (Laplacian, Divergence) with a nonlinear map
- `NonlinearOperatorTemplate` — field-free nonlinear template for PDEOperator DSL
- `NonLinearRobin` — nonlinear boundary condition, linearised at each outer iteration
- `linearize_physics(BCs, eqn)` — full Newton pre-pass via ForwardDiff (Enzyme optional)
- `newton_solve!(L, phi, config)` — self-contained Newton loop with convergence history
- `homogeneous(L)` — zeros all Dirichlet values for correction-step BVPs
- Examples: `nonlinear_adr.jl`, `nonlinear_ops_adr.jl`, `nonlinear_source_adr.jl`

### Operator-First PDE Abstraction (Chebfun-style)
- `OperatorTemplate{F,S,T}` — operator without bound field; all existing operators return templates when called with flux only
- `PDEOperator` — container of templates + sources + BCs + SolverSetup
- DSL: `L = -Laplacian{Linear}(D) + Si(k) == Source(f)` → `L → BCs → solvers.C` → `eqn = L(phi)`
- `→ BoundaryCollection` attaches BCs; `→ SolverSetup` attaches solver config; fallback errors clearly
- `Source(x::Number)` auto-wraps to `ConstantScalar`
- `solve_equation!(eqn, config)` — self-contained solve from stored BCs and setup
- `ModelEquation` now stores BCs (`eqn.equation.BCs`) and SolverSetup (`eqn.setup`)

### Residual and Split-Assembly API (Phases 3–5)
- `residual(eqn, config)` / `residual!(r, eqn, config)` — mathematical residual vector `Au - b`
- `residual(L, phi, config)` — operator-first residual evaluation
- `residual_norm(r)` / `residual_norm(eqn, config)` — norm of mathematical residual
- `solve_residual(eqn, component, config)` — solver monitor norm (renamed from old `residual`)
- `assemble_matrix!(eqn, config)` — assemble stiffness matrix only (Phase 4)
- `assemble_rhs!(eqn, source, config)` — assemble RHS only, swap sources without rebuilding A (Phase 4)
- `explicit_residual!(r, eqn, phi, config)` — matrix-free residual kernel (Phase 5 foundation)

### Higher-Order Operators
- `Biharmonic{T}` — 4th-order operator (Δ²ϕ) with extended stencil support
- `extended_sparse_matrix_connectivity` — 2nd-degree neighbour stencil for wide-stencil operators
- Examples: `biharmonic_operator.jl`, `cahn_hilliard_scalar.jl`

### GradDiv Operator (replaces gradient transpose)
- `GradDiv{T,I,J}(flux)` — implicit two-point FVM operator for the (I,J) block of `(μ+λ)∇(∇·U)`
- Assembles full Cauchy-stress stiffness block-coupled with `Laplacian{Linear}(mu, U_i)`
- Replaces the need for a separate gradient-transpose operator: the off-diagonal blocks `GradDiv{T,i,j}` cover all coupling terms exactly
- Examples: `linear_elastic_1field.jl`, `linear_elastic_2d.jl`

### Robin and NonLinear Robin Boundary Conditions
- `Robin(:patch, a=..., b=..., value=...)` — generalised `a·ϕ + b·∂ₙϕ = c`
- `NonLinearRobin` — nonlinear Robin, linearised each outer iteration
- Tests: `unit_test_robin.jl`

### Periodic BC with Rotational Transform
- `RotationalTransform` + `transform_point` for rotationally periodic meshes

### Extended Post-Processing and Homogenisation
- Volume averaging, permeability tensor (2D/3D), dispersivity optimisation
- Examples: `homogenisationFoam.jl`, `permeability_tensor_2d/3d.jl`, `optimise_dispersivity.jl`

### Additional Examples
- Thin-film: viscous (`thin_film_shallow_water.jl`), Darcy (`thin_film_darcy.jl`), coupled (`thin_film_multiform.jl`)
- Phase field: Cahn-Hilliard scalar and monolithic, biharmonic demo
- Linear elastic: 1-field bar stretch, 2-field monolithic uniaxial

### Non-Newtonian & Viscoelastic Flow (Phase 2 & 3)
- Fully functional `(u, p, τ)` Practical branch using decoupled pressure and extra-stress.
- Monolithic field update infrastructure (`set_fields!`, `update_fields!`) and block-coupled variable scattering resolved.
- Explicit AST operator construction adopted for robust `PDEOperator` scaling and composition.
- Missing boundary conditions (`Dirichlet`, `Zerogradient`) for `ScalarGrad` and `VectorDiv` coupling operators implemented.
- Viscoelastic models implemented:
  - **Maxwell (Linear & Corotational/Jaumann)**
  - **Kelvin-Voigt**
  - **Oldroyd-B (Upper-Convected)**
- Advective transport (`Divergence{Upwind}`) for tensor fields integrated and stabilised.
- Validation hierarchy established (Stokes baseline $\rightarrow$ Maxwell $\rightarrow$ Oldroyd-B).
- **Finding**: Rhie-Chow pressure stabilisation does not conflict with viscoelastic extra-stresses; checkerboard modes are successfully suppressed.
- **Benchmark Suite**: A systematic `Stokes3x3` matrix created in `examples/nonNewtonian/benchmarks` exploring straight vs L-bend geometries and Neumann vs Pressure-driven BCs.
- **Compressible Foundations**: Weakly compressible Stokes and Maxwell formulations verified. Rhie-Chow stabilization gracefully accommodates the $\beta p + \nabla \cdot u = 0$ continuity modifications.

### Topology-First Periodicity Prototype
- `XCALibre.Mesh.construct_periodic_topology` rewires translational periodic patch pairs into internal-face-like owner/neighbour connections before assembly.
- Straight-channel Stokes and Maxwell periodic examples assemble and solve using the topology path.
- Periodic examples now route through the shared mesh helper instead of maintaining separate sparse-mutation or copied connectivity logic.
- This is the preferred long-term direction for monolithic systems because scalar, pressure, stress, and auxiliary block offsets are handled by the ordinary sparsity builder.
- Still prototype-level for rotations, component transforms, non-orthogonal correction details, output metadata, and MPI/domain decomposition.

### GPU Kernel Prototypes and JVP Infrastructure
- `examples/gpu_kernels/prototype_A_laplacian_residual.jl` — matrix-free scalar Laplacian residual `@kernel`; no sparse matrix; allocation-free inner loop; GPU-portable
- `examples/gpu_kernels/prototype_B_bc_residual.jl` — static BC residual kernel; Dirichlet uses `Atomix.@atomic`; typed-tuple dispatch; `full_residual! = interior + BC` agrees with assembled `A·φ - b` to floating-point precision
- `examples/gpu_kernels/prototype_C_jvp.jl` — three JVP implementations: (1) assembled A·v, (2) linear-kernel JVP (exact for linear ops, zero FD error), (3) FD-JVP `(R(u+εv)-R(u))/ε` (universal, nonlinear-safe, GPU-compatible); all three agree; includes BC JVP kernel `dirichlet_bc_jvp_kernel!`
- `examples/gpu_kernels/prototype_D_bc_lowering.jl` — architectural lowering from `Discretise_7` action vocabulary to static `@inline bc_residual(BC::T, ...)` / `bc_jvp_coeff(BC::T, ...)` functions; verifies same numerical values as `LocalScalarResidualBC`; documents semantic distinction (row-replacement vs scatter-add) and `NonLinearRobin` extension path
- `examples/gpu_kernels/benchmark_mf_vs_assembled.jl` — timing benchmark on 3×3 / 5×5 / 2D mesh: assembled CSR SpMV vs `explicit_residual!` vs Prototype A+B; memory footprint comparison

---

## PENDING

### Consolidation Priorities
- Stabilise the operator-first, monolithic, residual, and topology-periodic APIs before adding more rheology models or external ML/AD integrations.
- Keep examples short and numerical: each benchmark should identify the model, mesh, boundary setup, stabilisation, solver/preconditioner, and reported residual.
- Avoid duplicating mesh rewiring, sparse conversion, field scattering, and pressure-pinning utilities in examples; move repeated mechanics into small explicit helpers.
- Preserve direct sparse solves as verification mode for benchmark-scale systems, especially when Krylov convergence is the object under study.
- Treat bend Maxwell/viscoelastic GMRES limits as conditioning/preconditioning work. The current evidence points to block scaling, near-zero solvent viscosity stiffness, Schur-complement quality, and simple preconditioners rather than corrupt PDE assembly.

### Monolithic Periodic Boundary Conditions Hardening
- **Current Limitation**: The existing `Periodic` BC is scalar-oriented. Its sparse connectivity extension assumes `global row == cell id`, which is not true for monolithic block systems where pressure/stress/auxiliary fields live at block offsets. Algebraic post-assembly correction can be made to work by applying row/column offsets, but it becomes fragile because every operator (`Laplacian`, `ScalarGrad`, `VectorDiv`, upwind transport, Rhie-Chow terms) needs its own periodic insertion semantics.
- **Preferred Long-Term Design**: Periodicity should remain mesh topology, not boundary-condition algebra. The translational prototype now exists in `src/Mesh/Mesh_2_periodic.jl`; the remaining task is to harden and generalise it.
- **Mesh Data Changes Needed**:
  - Add periodic face-pair records that store owner cell, periodic neighbour cell, master/slave face ids, orientation/sign, and the geometric transform from owner to periodic neighbour.
  - Extend `cell_faces`, `cell_neighbours`, `cell_nsign`, and each cell `faces_range` so periodic connections appear in the same loops as internal faces.
  - Preserve patch metadata for user-facing BC assignment and output, but exclude rewired periodic faces from ordinary boundary-condition application.
  - Compute periodic geometry (`delta`, interpolation weights, non-orthogonal correction vectors, transformed centre-to-centre vector) using the periodic transform rather than the physical unshifted coordinates.
- **Sparsity Requirement**: Sparse allocation must see periodic owner/neighbour pairs before matrix construction. Both scalar equation matrices and monolithic block matrices must allocate `(owner, periodic_neighbour)` and reciprocal entries; monolithic offsets then fall out naturally from the existing block sparsity builder.
- **Operators That Become Periodic-Safe Automatically**: Interior-face implementations of `Laplacian`, `Divergence`, `ScalarGrad`, `VectorDiv`, `GradDiv`, source-free cross-field couplings, and monolithic block assembly should work without periodic-specific sparse mutation once periodic faces are traversed as internal connections.
- **Remaining Delicate Areas**:
  - Rhie-Chow / pressure-Laplacian stabilisation must use periodic face distances and transformed pressure gradients consistently.
  - Upwind transport must choose owner/neighbour states using the periodic face flux orientation and transform vector/tensor components where needed.
  - Non-orthogonal corrections must use periodic centre-to-centre vectors, not physical patch separation.
  - Vector/tensor fields may need rotational transforms, not only translational pairing.
  - MPI/domain decomposition must either create periodic ghost cells or include periodic neighbour ownership in halo exchange and sparsity ownership.
  - VTK/OpenFOAM output should retain patch identity even if solver topology treats the faces as internal.
- **Transitional Option**: A post-assembly periodic correction can be used only as a narrow proof-of-concept for scalar operators. It should not become the main monolithic design because it duplicates operator logic and is easy to break with block offsets.

### Residual/Jacobian BC Action Prototype
- `examples/operatorBC/fv_residual_bc_laplacian.jl` connects the BC residual/action idea to a real assembled FV Laplacian rather than a synthetic matrix.
- The reusable action types and `LocalScalarResidualBC` helper now live in `src/Discretise/Discretise_7_boundary_actions.jl`; the examples no longer define their own action backend.
- Useful parts:
  - BC semantics can be expressed as local residuals `B(u)=0`.
  - Nonlinear BC Jacobian rows fit naturally into Newton correction systems.
  - Matrix layout, monolithic offsets, CSR/CSC storage, and future matrix-free backends can be treated as backend concerns.
- Keep experimental:
  - Current action objects and vectors are allocation-heavy and CPU-oriented.
  - Sparse row replacement is a demonstration backend, not a production assembly path.
  - Real integration needs explicit hooks in FV operator/boundary assembly, not a dispatch-heavy layer wrapped around completed matrices.
- GPU/HPC requirement before promotion: lower BC actions into static, allocation-free residual/Jacobian kernels with predictable memory access and no runtime dispatch in inner loops.

### Direct Solver Diagnostics (Completed)
- Diagnostics run using Julia's sparse `\` (UMFPACK) on the unstructured 9440-cell L-bend mesh confirmed the PDE assembly is correct, and isolated the slow Krylov convergence in Maxwell to an iterative conditioning problem.
  - *Stokes-like ($\mu_s=1, \mu_p=0$)*: Direct solve 1.18s, max|u| 0.124.
  - *Oldroyd-B-like ($\mu_s=1, \mu_p=1$)*: Direct solve 0.20s, max|u| 0.064.
  - *Maxwell ($\mu_s=10^{-6}, \mu_p=1$)*: Direct solve 5.88s, max|u| 0.148.
- **Conclusion**: The monolithic block-coupled equations are physically and algebraically valid. The stiffness introduced by the near-zero solvent viscosity in Maxwell cases makes simple GMRES+Jacobi struggle. Direct solvers provide an excellent verification mode for benchmark-scale domains without requiring advanced preconditioning research.

### GPU Readiness Audit

#### Currently GPU-ready (runs as `@kernel` today)
- `apply_boundary_conditions!` — `Discretise_5_apply_bcs.jl`; typed BC tuple, no dynamic dispatch
- `correct_boundaries!` — `Discretise_3_boundary_conditions.jl`
- All FV assembly kernels — `Discretise_2_generated_distretisation.jl` (`@generated` + `@kernel`)
- `explicit_residual!` — matrix-free, allocation-free, type-stable
- Prototype A/B kernels — `examples/gpu_kernels/`; swap `backend = CUDABackend()` to run on GPU

#### GPU-compatible architecture (CPU today; GPU port is straightforward)
- `construct_periodic_topology` — CPU preprocessing; once topology is rewired, periodic faces appear as interior connections and all cell-loop `@kernel`s are automatically periodic-safe, no kernel changes needed
- `MonolithicSystem` sparsity construction — CPU preprocessing; the resulting CSR matrix can be adapted to GPU with `adapt(backend, A)`
- Assembled CSR path — `SparseMatricesCSR` on GPU is supported by `CUDA.jl` via `CUSPARSE`

#### CPU-only (explicit design choice or technical blocker)
- `linearize_physics` — ForwardDiff on CPU arrays; `_assert_cpu_linearization` throws if backend ≠ CPU
- `Discretise_7_boundary_actions.jl` — `SparseMatrixCSC` row surgery, `Vector{AbstractBoundaryAction}` dynamic dispatch; documented CPU-only
- `monolithic_discretise!` — `@kernel`, one launch per (equation, term); tested on CPU only
- `monolithic_apply_bcs!` — `@kernel` over boundary cells; tested on CPU only
- `newton_solve!` (all variants) — depends on `linearize_physics`

#### GPU-dangerous abstractions (need redesign before GPU port)
- `Vector{<:AbstractBoundaryAction}` in `apply_boundary_actions!` — runtime polymorphism kills GPU dispatch
- `SparseMatrixCSC` mutation anywhere — column-oriented, GPU-hostile; GPU path must use CSR
- `objectid(phi.values)` in `field_to_idx` — pointer-based identity; brittle if CPU/GPU arrays are different objects (currently only used at CPU assembly time, not in kernels, so not an immediate hazard)

#### Staged GPU roadmap
1. **(Ready now)** Matrix-free residual `R(u)`: `explicit_residual!` / Prototype A+B.
2. **(Ready now)** FD-JVP `J(u)·v`: Prototype C `fd_jvp!` — two `full_residual!` calls; no matrix; nonlinear-safe; GPU-compatible by swapping backend.
3. **(Near)** JFNK solver: wrap `fd_jvp!` in a matrix-free Krylov loop (GMRES/BiCGSTAB via LinearAlgebra or IterativeSolvers); outer Newton uses `full_residual!` for convergence check.
4. **(Near)** Diagonal preconditioner: kernel that accumulates `Σ D_f` per cell — avoids `linearize_physics` entirely for Jacobi preconditioning.
5. **(Medium)** BC JVP for `NonLinearRobin`: scalar FD or `Enzyme.autodiff` per face; allocation-free, device-safe (Prototype D documents the extension path).
6. **(Long)** Assembled GPU Jacobian: Enzyme device-side AD through `@kernel` functions, or CPU-compute J then `adapt(backend, J)`. Required only for ILU/block preconditioners. `linearize_physics` stays CPU-only until this step.

### Non-Orthogonal Correction for Biharmonic
- Current Biharmonic scheme is orthogonal-mesh only
- Non-orthogonal correction requires the cross-diffusion term at ∇² level before applying Δ²

### Poroelasticity Example
- `examples/linearElastic/biot_consolidation_1d.jl`: Terzaghi 1-D consolidation with fixed-stress split ✓
- Elastic block: `MonolithicSystem([u_eqn, v_eqn])` + GradDiv (same as linear_elastic_2d)
- Flow block: `Time{Euler}(Sε) - Laplacian{Linear}(k) == Source(div_u_src)` via PDEOperator DSL
- Live-reference sources: `Source(p_grad_x)` / `Source(div_u_src)` update without equation rebuild
- Monolithic 3-field Biot complete: `examples/linearElastic/biot_consolidation_monolithic.jl` — uses `ScalarGrad{T,I}` and `VectorDiv{T,J}` coupling operators

### SciML / Lux Integration
- Lux.jl preferred over Flux.jl for Enzyme compatibility
- Targeted use: learned preconditioners, neural constitutive models, surrogate BCs
- Fully differentiable simulation pipeline (sensitivity analysis, topology optimisation)
- Secondary until core FV residual/Jacobian and monolithic solver APIs are stable.

### JFNK (Jacobian-Free Newton-Krylov)
- `jvp!(y, L, u, v, config)` — Jacobian-vector product via `explicit_residual!` + finite difference
- Enables Newton with no matrix assembly; purely matrix-free inner Krylov iterations
- Foundation (`explicit_residual!`) is in place; only the JVP wrapper remains
- Keep this behind explicit residual verification; matrix-free correctness should be tested against assembled residuals before adding more nonlinear physics.

### Upstream PR Candidates

No pull request should combine all of the items below. Small, independently
reviewable contributions are much more likely to match upstream's style.

Relatively small and independent:

1. **Linear Robin boundary condition** — contribute only the standard linear
   finite-volume Robin BC, following the current upstream BC dispatch and GPU
   style. Include a manufactured scalar test. Leave nonlinear Robin and
   boundary actions for later.
2. **Gmsh mesh conversion as an optional extension** — direct 2D/3D Gmsh
   conversion without making Gmsh a core dependency. Include a very small
   conversion and boundary-name test.
3. **Patch and domain integral utilities** — extract generally useful
   integration functions with backend-safe reductions and conservation
   tests.
4. **Topological periodic mesh support** — propose periodic
   owner/neighbour connectivity at the mesh level, with a small Laplace or
   Stokes test. Agree on topology representation before preparing the PR.
5. **Residual terminology and documentation** — separate algebraic, explicit
   PDE, nonlinear and solver-monitor residuals. This can improve the public
   API without importing the full operator DSL.
6. **Example smoke-test metadata** — add a minimal convention that
   identifies fast validated tutorials, longer smoke cases and experimental
   scripts.
7. `Biharmonic` operator (wait for non-orthogonal correction).

Foundational PRs requiring prior design agreement:

8. **Minimal scalar `PDEOperator` template and field binding** — start with a
   small scalar Laplace/ADR example. Demonstrate lowering into the existing
   upstream discretisation without altering SIMPLE or PISO. Wait for
   Humberto's API review.
9. **Operator normalisation and scaling** — add canonical time ordering,
   sign handling and coefficient unwrapping only after the base operator
   abstraction is accepted.
10. **Assembled versus explicit residual API** — use one scalar equation and
    standard BCs. Test numerical equality between the matrix and direct
    finite-volume evaluations.
11. **Matrix-free action and finite-difference JVP** — present these as
    execution policies over existing kernels. Include
    assembled-Jacobian-vector equivalence tests and a documented
    preconditioning strategy.
12. **Local nonlinear maps** — begin with user-provided analytic
    derivatives. Add ForwardDiff and Enzyme as optional extensions after the
    mathematical contract is stable.
13. **Monolithic block assembly** — discuss this before preparing code. A
    credible first PR needs an explicit block dependency graph, a very
    small coupled scalar test, correct BC lowering and a clear CPU/GPU
    scope.
14. **Monolithic Newton** — should follow, not accompany, basic block
    assembly. It needs exact multivariate Jacobian tests, nonlinear
    globalization and a field-aware inner-solver/preconditioner contract.
15. Rotational periodic BC (algebraic path exists, but topology-first
    implications should be reviewed before upstreaming).

## Current monolithic Newton status

The CPU assembled Newton path is operational rather than pending. Its public
entry point is `newton_solve!(::MonolithicSystem, config; kwargs...)`;
callers may still provide an explicit scalar-equation BC list when needed.

It currently supports:
- automatic `VectorModel` decomposition into scalar blocks;
- linear and scalar nonlinear self-field operators;
- ordinary cross-field operators routed to off-diagonal blocks;
- correct homogeneous BCs for Newton correction equations;
- fixed damping of the Newton correction;
- pressure/reference constraints in both the nonlinear residual and
  correction system;
- configurable inner tolerance, iteration limit, preconditioner use and
  failure policy;
- analytic, ForwardDiff or Enzyme scalar-map derivatives on CPU;
- reuse of the global residual workspace across Newton iterations.

The validated example is `examples/operatorBC/monolithic_newton_vector.jl`.
It solves the manufactured nonlinear vector problem

```text
-gamma*laplacian(U) + U.^3 = f
```

with nonzero Dirichlet data. Automatic vector decomposition produces two
scalar blocks, and Newton reaches the constant solution `[2, -1]` in six
iterations.

The fast regression test also verifies fixed damping on `u^2 = 4`, nonlinear
convergence with nonzero Dirichlet data, and pressure/null-space removal
through a Newton reference row.

### Remaining difficulty

The remaining work is not basic Newton plumbing. It is the solver research
needed for large, strongly coupled multiphysics:
- general multivariate maps such as `f(u, p, T)` and their off-diagonal
  Jacobian blocks;
- backtracking, trust-region or another globalization strategy;
- active-block sparsity rather than allocating every possible block;
- field/equation scaling;
- block, Schur or field-split preconditioners;
- assembled-Jacobian versus JVP verification for coupled systems;
- nonlinear Robin conditions in monolithic systems;
- reduced per-iteration matrix and linearisation allocation;
- GPU residual/JVP execution and hardware-backed validation.

For one experienced developer, a stronger CPU research solver with
multivariate local Jacobians, globalization and better validation is a
several-week project. A robust solver for incompressible, Biot, phase-field
and viscoelastic systems is likely several weeks to a few months because
preconditioning and scaling dominate the difficulty. A performant GPU
monolithic Newton implementation remains a multi-stage project; GPU JFNK
with an assembled approximate preconditioner is probably the closest match
to upstream philosophy.
