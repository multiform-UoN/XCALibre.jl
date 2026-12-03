export AbstractOperator, AbstractSource, AbstractEquation   
export Operator, Source, Src
export Time, Laplacian, Divergence, Si, time_operator
export Model, ScalarEquation, VectorEquation, ModelEquation, ScalarModel, VectorModel
export nzval_index
export spindex, spindex_csc
# PDE operator layer
export OperatorTemplate, PDEOperator, ScaledFlux, TimeTerm, NonLinearSi
export NonlinearMap, NonlinearOperator, NonlinearOperatorTemplate, AffineOperator, map_operator
export GradDiv, ScalarGrad, VectorDiv, _get_flux
export MonolithicSystem, field_rows, nzadd!
export OperatorProduct, Biharmonic, product_pattern

# ABSTRACT TYPES 

abstract type AbstractSource end
abstract type AbstractOperator end
abstract type AbstractEquation end

# OPERATORS

# Base Operator

# `grad` holds the cell gradient of `phi` for schemes that reconstruct face values (`nothing` otherwise)
struct Operator{F,P,S,T,G} <: AbstractOperator
    flux::F
    phi::P 
    sign::S
    type::T
    grad::G
end
Adapt.@adapt_structure Operator
Operator(flux, phi, sign, type) = Operator(flux, phi, sign, type, nothing)

# Operator Template (field bound optionally)
struct OperatorTemplate{F,S,T,P} <: AbstractOperator
    flux::F
    sign::S
    type::T
    phi::P  # Bound field for cross-field coupling, or Nothing for self-field
end
Adapt.@adapt_structure OperatorTemplate

# Default 3-arg constructor sets phi=nothing
OperatorTemplate(flux, sign, type) = OperatorTemplate(flux, sign, type, nothing)

# Binding: apply template to a field → current Operator
function (t::OperatorTemplate)(phi)
    # If t already has a bound phi (cross-field), use it. Otherwise use the bind-time phi.
    target_phi = t.phi === nothing ? phi : t.phi
    flux = t.flux === nothing ? ConstantScalar(one(_get_int(target_phi.mesh))) : t.flux
    Operator(flux, target_phi, t.sign, t.type)
end

# Scaled flux wrapper — allows PDEOperator * scalar without touching scheme! signatures
struct ScaledFlux{F, V<:Number}
    flux::F
    scale::V
end
Base.getindex(sf::ScaledFlux, i) = sf.flux[i] * sf.scale
Base.length(sf::ScaledFlux) = length(sf.flux)
Adapt.@adapt_structure ScaledFlux

# constructors

# operators

# `state` holds the old time levels of schemes that keep them (`nothing` otherwise)
struct Time{T,S}
    state::S
end
Time{T}() where T = Time{T,Nothing}(nothing)
function Adapt.adapt_structure(to, itp::Time{T}) where {T}
    state = adapt(to, itp.state)
    Time{T,typeof(state)}(state)
end

# the Time operator of scheme T for field phi; schemes with old levels extend it
time_operator(T, phi) = Time{T}()

# Alias used by the operator-template API to make the role of a temporal term
# explicit while preserving the existing fused Time{T} dispatch surface.
const TimeTerm = Time

struct Laplacian{T} end
function Adapt.adapt_structure(to, itp::Laplacian{T}) where {T}
    Laplacian{T}()
end

struct Divergence{T} end
function Adapt.adapt_structure(to, itp::Divergence{T}) where {T}
    Divergence{T}()
end

struct Si end
function Adapt.adapt_structure(to, itp::Si)
    Si()
end

# constructors

Time{T}(flux) where T = OperatorTemplate(flux, 1, Time{T}())
Time{T}(flux, phi) where T = Operator(
    flux, phi, 1, time_operator(T, phi)
    )

# Support passing ConstantScalar or Number as time coefficient (flux/storage)
# for abstract PDE definitions, e.g. Time{Euler}(Se) where Se is storage coeff.
# These produce OperatorTemplate (flux set, phi deferred for later bind).
Time{T}(flux::ConstantScalar) where T = OperatorTemplate(flux, 1, TimeTerm{T}())
Time{T}(flux::Number) where T = OperatorTemplate(ConstantScalar(flux), 1, TimeTerm{T}())

Time{T}(phi::AbstractField) where T = Operator(
    ConstantScalar(one(_get_int(phi.mesh))), phi, 1, time_operator(T, phi)
    )

Laplacian{T}(flux) where T = OperatorTemplate(flux, 1, Laplacian{T}())
Laplacian{T}(flux, phi) where T = Operator(
    flux, phi, 1, Laplacian{T}()
    )

Divergence{T}(flux) where T = OperatorTemplate(flux, 1, Divergence{T}())
Divergence{T}(flux, phi) where T = Operator(
    flux, phi, 1, Divergence{T}()
    )

# schemes without a face reconstruction ignore the gradient (see `LinearUpwind`)
Divergence{T}(flux, phi, grad) where T = Divergence{T}(flux, phi)

Si(flux) = OperatorTemplate(flux, 1, Si())
Si(flux, phi) = Operator(
    flux, phi, 1, Si()
)

# OPERATOR PRODUCTS

mutable struct ProductCache
    inner::Any  # factor equations, built at the first assembly
    outer::Any
    BCs::Any    # conditions of φ the inner factor was built with
    matrix::Any # on a distributed mesh: the assembled product, kept by PETSc outside the local matrix
end
ProductCache() = ProductCache(nothing, nothing, nothing, nothing)

"""
    outer * inner
    (outer * inner) → BCs

Product of two scalar operators acting on one field, e.g. `Laplacian{Linear}(κ) * Laplacian{Linear}(c)`
for ∇·(κ∇ ∇·(c∇φ)). Both factors are assembled with their own schemes and the term is

    A = A_outer V⁻¹ A_inner,    b = A_outer V⁻¹ b_inner + b_outer,

V the cell volumes, since assembled rows are volume integrals. The matrix couples every cell to the
neighbours of its neighbours (13 entries per interior row on quadrilaterals); the equation's sparsity
is widened when it is built. The product is an ordinary term: add Time, Si, sources or other terms.

The inner factor takes the conditions of φ. The outer factor acts on the intermediate field
(inner result per unit volume, e.g. ∇·(c∇φ)), whose conditions are attached with `→`: a simply
supported plate is `Biharmonic{Linear}(κ) → BCs.w` with `Dirichlet` 0 on both φ and w. Without `→`
the intermediate field has zero normal flux. Conditions that constrain ∂ₙφ (clamped walls) do not fit
this form; solve those as a coupled pair.

Serial and device (KernelAbstractions) assembly in scalar equations and `MonolithicSystem`s; on a
distributed mesh in `MonolithicSystem`s only, where PETSc multiplies the factors (`MatMatMult`). There the
product stays outside the local matrix, so `reference=` rows and `equilibrate` do not see it (equilibrate
refuses), and one bound product should appear in one block only (bind the template once per equation).
"""
struct OperatorProduct{O,I,B,C} <: AbstractOperator
    outer::O
    inner::I
    BCs::B   # conditions of the intermediate field
    cache::C # ProductCache once bound to a field
end
# kernels never receive the product itself (`_kernel_term`), so device copies keep the factors only
Adapt.adapt_structure(to, t::OperatorProduct) =
    OperatorProduct(adapt(to, t.outer), adapt(to, t.inner), t.BCs, t.cache)

Base.:*(outer::OperatorTemplate, inner::OperatorTemplate) = OperatorProduct(outer, inner, (), nothing)
Base.:*(outer::Operator, inner::Operator) = OperatorProduct(outer, inner, (), ProductCache())
(t::OperatorProduct{<:OperatorTemplate,<:OperatorTemplate})(phi) =
    OperatorProduct(t.outer(phi), t.inner(phi), t.BCs, ProductCache())

"""
    Biharmonic{T}(κ)

∇·(κ∇Δφ) as `Laplacian{T}(κ) * Laplacian{T}(1)`; see [`OperatorProduct`](@ref).
"""
struct Biharmonic{T} end
Biharmonic{T}(flux) where T = Laplacian{T}(flux) * Laplacian{T}(nothing)

# NONLINEAR WRAPPERS

struct NonlinearMap{Fun,Deriv}
    func::Fun
    derivative::Deriv
end
Adapt.@adapt_structure NonlinearMap

NonlinearMap(func::Function) = NonlinearMap{typeof(func),Nothing}(func, nothing)
NonlinearMap(func::Function, derivative::Function) =
    NonlinearMap{typeof(func),typeof(derivative)}(func, derivative)

@inline (map::NonlinearMap)(x) = map.func(x)

struct NonlinearOperator{O<:Operator, Fn} <: AbstractOperator
    op::O
    map::Fn
end
Adapt.@adapt_structure NonlinearOperator

struct NonlinearOperatorTemplate{O<:OperatorTemplate, Fn} <: AbstractOperator
    op::O
    map::Fn
end
Adapt.@adapt_structure NonlinearOperatorTemplate

@inline (t::NonlinearOperatorTemplate)(phi) = NonlinearOperator(t.op(phi), t.map)

struct AffineOperator{O<:Operator, J, C, R, Fn} <: AbstractOperator
    op::O
    jacobian::J
    offset::C
    reference::R
    map::Fn
end
Adapt.@adapt_structure AffineOperator

# Rebuild a term with its innermost `Operator` replaced by `f(op)`, keeping the PDE-layer wrappers
# (`NonlinearOperator`, `AffineOperator`); `fields` maps the extra fields an `AffineOperator` holds.
# Code that rebuilds terms (kernel forms, scheme or field rebinding) should go through this rather
# than `Operator(t.flux, t.phi, ...)`, which silently drops the wrappers of nonlinear terms.
map_operator(f, t::Operator; fields=identity) = f(t)
map_operator(f, t::NonlinearOperator; fields=identity) =
    NonlinearOperator(map_operator(f, t.op; fields), t.map)
map_operator(f, t::AffineOperator; fields=identity) = AffineOperator(
    map_operator(f, t.op; fields), fields(t.jacobian), fields(t.offset), fields(t.reference), t.map)

_get_flux(term::Operator) = term.flux
_get_flux(term::AffineOperator) = _get_flux(term.op)
_get_flux(term::NonlinearOperator) = _get_flux(term.op)
_get_flux(term) = nothing

# Type tag for nonlinear implicit source (linearised each outer iteration)
struct NonLinearSi{Fun}
    func::Fun
end
function Adapt.adapt_structure(to, itp::NonLinearSi{Fun}) where {Fun}
    NonLinearSi{Fun}(itp.func)
end

# ---------------------------------------------------------------------------
# GradDiv{T, I_ROW, J_COL}
#
# Implicit volumetric-coupling operator for linear elasticity.
# Discretises the (I_ROW, J_COL) block of the term (μ+λ) ∇(∇·U):
#
#   face coefficient = flux[fID] * e[J_COL] * Sf[I_ROW] / delta
#
# where flux stores the scalar (μ+λ) at each face, e is the unit cell-to-cell
# vector and Sf = area * normal is the signed face area vector.
#
# Use together with Laplacian{Linear}(mu, U_i) in a monolithic system so that
# the full Cauchy-stress stiffness is assembled block-coupled:
#
#   Laplacian(mu, U_i)     → diagonal block (i,i), non-orthogonal corrected
#   GradDiv{T,i,j}(α, U_j) → block (i,j), two-point (α = mu + lambda)
# ---------------------------------------------------------------------------
struct GradDiv{T,I,J} end
function Adapt.adapt_structure(to, itp::GradDiv{T,I,J}) where {T,I,J}
    GradDiv{T,I,J}()
end

GradDiv{T,I,J}(flux) where {T,I,J} = OperatorTemplate(flux, 1, GradDiv{T,I,J}())
GradDiv{T,I,J}(flux, phi) where {T,I,J} = Operator(flux, phi, 1, GradDiv{T,I,J}())

# ---------------------------------------------------------------------------
# ScalarGrad{T, I}
#
# Conservative Gauss FVM approximation of the I-th component of the
# volume-integrated gradient of a scalar field φ.
#
# Face coefficient = flux[fID] * (outward face area vector)[I],
# split by linear face interpolation.
#
# Typical use: pressure-gradient body force in momentum equations,
# chemical-potential gradient in phase-field, etc.
# In a MonolithicSystem, `phi` determines which column block is assembled.
# ---------------------------------------------------------------------------
struct ScalarGrad{T,I} end
function Adapt.adapt_structure(to, itp::ScalarGrad{T,I}) where {T,I}
    ScalarGrad{T,I}()
end

ScalarGrad{T,I}(flux) where {T,I} = OperatorTemplate(flux, 1, ScalarGrad{T,I}())
ScalarGrad{T,I}(flux, phi) where {T,I} = Operator(flux, phi, 1, ScalarGrad{T,I}())

# ---------------------------------------------------------------------------
# VectorDiv{T, J}
#
# Conservative Gauss FVM approximation of the J-th volume-integrated partial
# derivative ∂u_J/∂x_J, one component of the divergence of a vector field
# (u₁, u₂, …).
#
# Face coefficient = flux[fID] * (outward face area vector)[J],
# split by linear face interpolation.
#
# Typical use: ∇·u in continuity / pressure equations, incompressibility
# constraints, Biot volumetric strain coupling, etc.
# Sum VectorDiv{T,J} over J = 1…d to obtain the full divergence ∇·u.
# In a MonolithicSystem, `phi` (= u_J) determines which column block is used.
# ---------------------------------------------------------------------------
struct VectorDiv{T,J} end
function Adapt.adapt_structure(to, itp::VectorDiv{T,J}) where {T,J}
    VectorDiv{T,J}()
end

VectorDiv{T,J}(flux) where {T,J} = OperatorTemplate(flux, 1, VectorDiv{T,J}())
VectorDiv{T,J}(flux, phi) where {T,J} = Operator(flux, phi, 1, VectorDiv{T,J}())


# SOURCES

# Base Source
struct Src{F,S} <: AbstractSource
    field::F
    sign::S
    # type::T
end
Adapt.@adapt_structure Src

# Source types

struct Source end
Adapt.@adapt_structure Source
Source(f::Number) = Src(ConstantScalar(f), 1)
Source(f::T) where T = Src(f, 1)

# MODEL TYPE
struct Model{TN,SN,T,S}
    terms::T
    sources::S
end
# Adapt.@adapt_structure Model
function Adapt.adapt_structure(to, itp::Model{TN,SN,TT,SS}) where {TN,SN,TT,SS}
    terms = Adapt.adapt(to, itp.terms); T = typeof(terms)
    sources = Adapt.adapt(to, itp.sources); S = typeof(sources)
    Model{TN,SN,T,S}(terms, sources)
end
Model{TN,SN}(terms::T, sources::S) where {TN,SN,T,S} = begin
    Model{TN,SN,T,S}(terms, sources)
end

# Linear system matrix equation

# _build_A(backend::CPU, i, j, v, n) = sparsecsr(i, j, v, n, n)
# _build_opA(A::SparseMatricesCSR.SparseMatrixCSR) = LinearOperator(A)

_build_A(backend::CPU, i, j, v, n) = begin
    A = SparseXCSR(sparsecsr(i, j, v, n, n))
    backend.static ? first_touch(A) : A
end
_build_opA(A::SparseXCSR) = A

## ORIGINAL STRUCTURE PARAMETERISED FOR GPU
# phi and BCs are retained so a mathematical operator can be applied to several
# fields and boundary conditions. diag_nz and face_nz are the upstream assembly maps.
struct ScalarEquation{VTf<:AbstractVector, VTi<:AbstractVector, ASA<:AbstractSparseArray, OP, Fld, B} <: AbstractEquation
    A::ASA
    opA::OP
    b::VTf
    R::VTf
    Fx::VTf
    diag_nz::VTi  # nzval index of A[i,i]
    face_nz::VTi  # nzval index of A[owner, neighbour], indexed like mesh.cell_neighbours
    phi::Fld
    BCs::B
end
Adapt.@adapt_structure ScalarEquation

# Catch all function for fields that do not extend matrix
extend_matrix(mesh, BCs, i, j) = begin
    # mesh = field.mesh
    for BC ∈ BCs
        i, j = _extend_matrix(BC, mesh, i, j) # implemented in module Discretise for each BC
    end
    return i, j
end

# Catch all method for all non-constraint boundary conditions i.e. do not modify matrix
# Constraint-type BC that extend the sparse matrix should extend this method
_extend_matrix(BC, mesh, i, j) = begin
    return i, j
end

# Operator products couple each cell to the neighbours of its neighbours: the pattern of a product is
# the product of the patterns of its factors, each the connectivity with the entries its conditions add
function product_pattern(mesh, BCs_inner, BCs_outer)
    n = length(mesh.cells)
    ci, cj, _ = sparse_matrix_connectivity(mesh)
    factor(BCs) = begin
        r, c = extend_matrix(mesh, BCs, ci, cj)
        sparse(Int.(r), Int.(c), ones(length(r)), n, n)
    end
    P = factor(BCs_outer)*factor(BCs_inner)
    r, c, _ = findnz(P)
    TI = eltype(ci)
    return TI.(r), TI.(c)
end

# `terms` widens the pattern for the operator products among them (host mesh)
extend_products(mesh, BCs, terms, i, j) = begin
    for t in terms
        t isa OperatorProduct || continue
        pr, pc = product_pattern(mesh, BCs, t.BCs)
        i, j = [i; pr], [j; pc]
    end
    return i, j
end

ScalarEquation(phi::ScalarField, BCs, terms=()) = begin
    mesh = phi.mesh
    nCells = length(mesh.cells)
    Tf = _get_float(mesh)
    mesh_temp = adapt(CPU(), mesh) # WARNING: Temp solution

    i, j, v = sparse_matrix_connectivity(mesh_temp)

    i, j = extend_matrix(mesh, BCs, i, j)
    i, j = extend_products(mesh_temp, BCs, terms, i, j)
    _check_index_capacity(eltype(i), length(j) + 1, "the matrix entry count")
    v = zeros(Tf, length(j))
    backend = _get_backend(mesh)
    A = _build_A(backend, i, j, v, nCells)
    diag_nz, face_nz = nz_index_maps(mesh_temp, A, backend)
    ScalarEquation(
        A,

       _build_opA(A),

        KernelAbstractions.zeros(backend, Tf, nCells),
        KernelAbstractions.zeros(backend, Tf, nCells),
        KernelAbstractions.zeros(backend, Tf, nCells),
        diag_nz,
        face_nz,
        phi,
        BCs
        )
end

struct VectorEquation{VTf<:AbstractVector, VTi<:AbstractVector, ASA<:AbstractSparseArray, OP, Fld, B} <: AbstractEquation
    A0::ASA
    A::ASA
    opA::OP
    bx::VTf
    by::VTf
    bz::VTf
    R::VTf
    Fx::VTf
    diag_nz::VTi
    face_nz::VTi
    psi::Fld
    BCs::B
end
Adapt.@adapt_structure VectorEquation

VectorEquation(psi::VectorField, BCs) = begin
    mesh = psi.mesh
    nCells = length(mesh.cells)
    Tf = _get_float(mesh)
    mesh_temp = adapt(CPU(), mesh) # WARNING: Temp solution
    i, j, v = sparse_matrix_connectivity(mesh_temp) # This needs to be a kernel
    i, j = extend_matrix(mesh, BCs, i, j)
    _check_index_capacity(eltype(i), length(j) + 1, "the matrix entry count")
    v = zeros(Tf, length(j))
    backend = _get_backend(mesh)

    A = _build_A(backend, i, j, v, nCells)
    A0 = _build_A(backend, i, j, v, nCells)
    diag_nz, face_nz = nz_index_maps(mesh_temp, A, backend)
    VectorEquation(
        A0,
        A,
        _build_opA(A),

        KernelAbstractions.zeros(backend, Tf, nCells),
        KernelAbstractions.zeros(backend, Tf, nCells),
        KernelAbstractions.zeros(backend, Tf, nCells),
        KernelAbstractions.zeros(backend, Tf, nCells),
        KernelAbstractions.zeros(backend, Tf, nCells),
        diag_nz,
        face_nz,
        psi,
        BCs
        )
end

Base.show(io::IO, model_eqn::AbstractEquation) = begin
    output = "Equation storage ready!"
    print(io, output)
end

# Sparse matrix connectivity function definition
function sparse_matrix_connectivity(mesh::AbstractMesh)
    (; cells, cell_neighbours) = mesh
    nCells = length(cells)
    TI = _get_int(mesh)
    TF = _get_float(mesh)
    i = TI[]
    j = TI[]
    for cID = 1:nCells
        cell = cells[cID]
        push!(i, cID) # diagonal row index
        push!(j, cID) # diagonal column index
        for fi ∈ cell.faces_range
            neighbour = cell_neighbours[fi]
            push!(i, cID) # cell index (row)
            push!(j, neighbour) # neighbour index (column)
        end
    end
    v = zeros(TF, length(i))
    return i, j, v
end


# The CSR sparsity pattern is fixed for the life of an equation, so the nzval index of every
# coefficient the assembly writes can be resolved once instead of searched for on every call.
# Built on the host from a host mesh, then moved to the backend with the rest of the equation.
function nz_index_maps(mesh, A, backend)
    TI = _get_int(mesh)
    rowptr = _rowptr(A) |> Array
    colval = _colval(A) |> Array
    (; cells, cell_neighbours) = mesh
    diag_nz = KernelAbstractions.zeros(_active_backend(CPU()), TI, length(cells))
    face_nz = KernelAbstractions.zeros(_active_backend(CPU()), TI, length(cell_neighbours))
    for cID ∈ eachindex(cells)
        diag_nz[cID] = spindex(rowptr, colval, cID, cID)
        for fi ∈ cells[cID].faces_range
            face_nz[fi] = spindex(rowptr, colval, cID, cell_neighbours[fi])
        end
    end
    (adapt(backend, diag_nz), adapt(backend, face_nz))
end

# Sparse CSR format
function spindex(rowptr::AbstractArray{T}, colval, i, j) where T
    start_ind = rowptr[i]
    end_ind = rowptr[i+1] - one(T)

    ind = zero(T)
    for nzi in start_ind:end_ind
        if colval[nzi] == j
            ind = nzi
            break
        end
    end
    return ind
end

# Sparse CSC format
function spindex_csc(colptr::AbstractArray{T}, rowval, i, j) where T
    start_ind = colptr[j]
    end_ind = colptr[j+1] - one(T)

    ind = zero(T)
    for nzi in start_ind:end_ind
        if rowval[nzi] == i
            ind = nzi
            break
        end
    end
    return ind
end

struct PDEOperator{TL<:Tuple, TS<:Tuple, TB, SS}
    templates::TL     # Tuple of OperatorTemplate
    sources::TS       # Tuple of Src
    BCs::TB           # boundary conditions — makes this a complete BVP operator
    setup::SS         # solver settings
end

# Default constructor for empty BCs and setup
PDEOperator(templates, sources, BCs) = PDEOperator(templates, sources, BCs, nothing)

# Model equation type
struct ScalarModel end
Adapt.@adapt_structure ScalarModel

struct VectorModel end
Adapt.@adapt_structure VectorModel

# setup is unparameterised so ModelEquation{T,M,E,S,P} stays the upstream type.
# Production solvers leave it nothing and pass SolverSetup into solve_equation!.
# PDE scripts may store a SolverSetup here and call solve_equation!(eqn, config).
struct ModelEquation{T,M,E,S,P}
    type::T
    model::M
    equation::E
    solver::S
    preconditioner::P
    setup
end
ModelEquation(t, m, e, s, p) = ModelEquation(t, m, e, s, p, nothing)
Adapt.@adapt_structure ModelEquation
# Monolithic (block-coupled) system container
struct MonolithicSystem{E<:Vector{<:ModelEquation}, F}
    equations::E
    phi_list::F     # phi_list[i] is the self-field for equation i
    n_vars::Int
    n_cells::Int
    field_to_idx::Dict{UInt,Int}   # keyed by objectid(phi.values)
end

# Utility: atomic add into a CSR sparse matrix at position (i,j)
@inline function nzadd!(A::SparseMatricesCSR.SparseMatrixCSR, i::Integer, j::Integer, val)
    idx = spindex(A.rowptr, A.colval, i, j)
    A.nzval[idx] += val
end
