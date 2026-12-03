using ForwardDiff
using Enzyme
using Accessors

export linearize_physics, linearize_bcs

# DSL constructor overloads: three-argument form returns NonlinearOperator wrapper
# (extending constructors defined in ModelFramework)
ModelFramework.Laplacian{T}(flux, func::Function, phi) where T =
    NonlinearOperator(Operator(flux, phi, 1, Laplacian{T}()), NonlinearMap(func))

ModelFramework.Divergence{T}(flux, func::Function, phi) where T =
    NonlinearOperator(Operator(flux, phi, 1, Divergence{T}()), NonlinearMap(func))

ModelFramework.Laplacian{T}(flux, func::Function) where T =
    NonlinearOperatorTemplate(OperatorTemplate(flux, 1, Laplacian{T}()), NonlinearMap(func))

ModelFramework.Divergence{T}(flux, func::Function) where T =
    NonlinearOperatorTemplate(OperatorTemplate(flux, 1, Divergence{T}()), NonlinearMap(func))

ModelFramework.Laplacian{T}(flux, map::NonlinearMap, phi) where T =
    NonlinearOperator(Operator(flux, phi, 1, Laplacian{T}()), map)

ModelFramework.Divergence{T}(flux, map::NonlinearMap, phi) where T =
    NonlinearOperator(Operator(flux, phi, 1, Divergence{T}()), map)

ModelFramework.Laplacian{T}(flux, map::NonlinearMap) where T =
    NonlinearOperatorTemplate(OperatorTemplate(flux, 1, Laplacian{T}()), map)

ModelFramework.Divergence{T}(flux, map::NonlinearMap) where T =
    NonlinearOperatorTemplate(OperatorTemplate(flux, 1, Divergence{T}()), map)

# ── New PDEOperator DSL: NonLinearSi(func) → OperatorTemplate ─────────────────
# Field is deferred — bound later when L(phi) is called via OperatorTemplate.__call__.
# Enables:
#   L = (... + NonLinearSi(f) == ...) → BCs → solver
#   newton_solve!(L, C, config)
#
# Implementation note: the type tag NonLinearSi{T} is created with the inner
# parametric constructor NonLinearSi{T}(map) to avoid dispatching back through
# these outer constructor methods.
ModelFramework.NonLinearSi(func::Function) = begin
    map = NonlinearMap(func)
    OperatorTemplate(nothing, 1, NonLinearSi{typeof(map)}(map))
end

ModelFramework.NonLinearSi(func::Function, deriv::Function) = begin
    map = NonlinearMap(func, deriv)
    OperatorTemplate(nothing, 1, NonLinearSi{typeof(map)}(map))
end

# ── Old DSL (backward compatible): NonLinearSi(func, phi) → bound Operator ────
ModelFramework.NonLinearSi(func::Function, phi) = begin
    map = NonlinearMap(func)
    Operator(nothing, phi, 1, NonLinearSi{typeof(map)}(map))
end

ModelFramework.NonLinearSi(map::NonlinearMap, phi) =
    Operator(nothing, phi, 1, NonLinearSi{typeof(map)}(map))

# ---------------------------------------------------------------------------
# linearize_bcs: replace NonLinearRobin BCs with their Newton-linearised Robin
# ---------------------------------------------------------------------------
function linearize_bcs(BCs, phi::ScalarField; ad_backend=:forwarddiff)
    derivative = (map, value) -> _map_derivative(map, value, ad_backend)
    return Discretise.update_nonlinear_robin(BCs, phi; derivative=derivative)
end

function linearize_bcs(BCs::NamedTuple, phi::ScalarField; ad_backend=:forwarddiff)
    derivative = (map, value) -> _map_derivative(map, value, ad_backend)
    names = propertynames(BCs)
    updated = map(values(BCs)) do field_bcs
        field_bcs isa Tuple ?
            Discretise.update_nonlinear_robin(field_bcs, phi; derivative=derivative) :
            field_bcs
    end
    return NamedTuple{names}(updated)
end

@inline _map_value(map::NonlinearMap, value) = map.func(value)

# The AD backend is resolved on the host into a type, so the cell kernels below dispatch on it
# instead of branching on a Symbol (which device code cannot do)
struct ForwardDiffAD end
struct EnzymeAD end
_ad_backend(ad::Symbol) = ad === :forwarddiff ? ForwardDiffAD() : ad === :enzyme ? EnzymeAD() :
    error("Unsupported AD backend: $ad. Use :forwarddiff, :enzyme, or provide NonlinearMap(f, df).")

_map_derivative(map::NonlinearMap, value, ad_backend::Symbol) =
    _map_derivative(map, value, _ad_backend(ad_backend))
@inline _map_derivative(map::NonlinearMap{F,Nothing}, value, ::ForwardDiffAD) where {F} =
    ForwardDiff.derivative(map.func, value)
@inline _map_derivative(map::NonlinearMap{F,Nothing}, value, ::EnzymeAD) where {F} =
    Enzyme.autodiff(Enzyme.Reverse, map.func, Enzyme.Active, Enzyme.Active(value))[1][1]
@inline _map_derivative(map::NonlinearMap, value, ad) = map.derivative(value)

# Enzyme's reverse mode is not available inside device kernels; ForwardDiff duals and analytic
# derivatives are, so only Enzyme without an analytic derivative is restricted to the CPU
_check_device_ad(map, ad, backend) = nothing
_check_device_ad(map::NonlinearMap{F,Nothing}, ::EnzymeAD, backend) where {F} =
    backend isa CPU || error("ad_backend=:enzyme runs on the CPU only; use :forwarddiff or " *
        "NonlinearMap(f, df) on $(typeof(backend)).")

# Cell-wise Newton linearisation f(v) ≈ f(v0) + f'(v0)(v - v0). Ghost cells of a distributed mesh
# are evaluated from the (synchronised) ghost values of phi, so no extra halo exchange is needed.
@kernel function _linearise_operator!(jacobian, offset, reference, phi, map, ad)
    i = @index(Global)
    @inbounds begin
        v0 = phi[i]
        r0 = _map_value(map, v0)
        dv = _map_derivative(map, v0, ad)
        reference[i] = r0
        jacobian[i] = dv
        offset[i] = r0 - dv * v0
    end
end

@kernel function _linearise_source!(k_imp, s_exp, phi, map, ad, sign, susp)
    i = @index(Global)
    @inbounds begin
        v0 = phi[i]
        r0 = _map_value(map, v0)
        dv = _map_derivative(map, v0, ad)
        if !susp || sign * dv > 0
            k_imp[i] = dv
            s_exp[i] = -sign * (r0 - dv * v0)
        else
            k_imp[i] = zero(dv)
            s_exp[i] = -sign * r0
        end
    end
end

_linearise_launch(kernel, phi, args...) = begin
    backend = _get_backend(phi.mesh)
    kernel(backend)(args...; ndrange=length(phi.values))
    KernelAbstractions.synchronize(backend)
end

# ---------------------------------------------------------------------------
# linearize_physics: convert all NonlinearOperator terms into standard Operators
# using automatic differentiation.
#
# DESIGN NOTE — assembled Jacobian vs JFNK
# -----------------------------------------
# linearize_physics is an ASSEMBLED JACOBIAN pre-pass:
#   - one KernelAbstractions pass over all cells (CPU threads or GPU)
#   - calls ForwardDiff.derivative or Enzyme.autodiff per cell for each NonlinearOperator
#   - produces AffineOperator fields (jacobian, offset) used in the next discretise!/solve!
#   - required for: assembled J·δu = -R Newton, ILU/block preconditioners
#   - NOT required for: JFNK inner Krylov loop
#
# JFNK (Jacobian-Free Newton-Krylov) alternative (see examples/gpu_kernels/prototype_C_jvp.jl):
#   - inner loop uses FD-JVP: Jv ≈ (R(u+εv) - R(u)) / ε via full_residual! kernel
#   - outer Newton update uses R(u_k) directly from full_residual! (Prototype B)
#   - linearize_physics NOT called; sparse Jacobian never assembled
#   - GPU-compatible today: full_residual! is a @kernel, FD-JVP is two kernel launches
#   - preconditioner (optional): diagonal J_ii = Σ D_f_i (computable by a single kernel pass)
#
# GPU Newton roadmap:
#   1. CPU Newton (current):     linearize_physics + discretise! + solve_equation!
#   2. JFNK GPU (near-term):     full_residual! + fd_jvp! + matrix-free Krylov
#   3. GPU preconditioner:       diagonal precon kernel; no linearize_physics needed
#   4. Assembled GPU Jacobian:   requires Enzyme device-side AD or parallel sparse fill
# ---------------------------------------------------------------------------

"""
    linearize_physics(BCs, model_eqn, other_fields=[]; susp=false, ad_backend=:forwarddiff)

Pre-pass Newton linearisation for a single equation.
`other_fields` allows for cross-field dependencies in `NonLinearSi` terms.
Returns (new_bcs, linearised_model_eqn, cross_coupling_terms).
"""
function linearize_physics(BCs, model_eqn::ModelEquation, other_fields=[]; susp=false, ad_backend=:forwarddiff)
    phi = get_phi(model_eqn)
    all_vars = [phi, other_fields...]
    var_indices = Dict(objectid(v.values) => k for (k, v) in enumerate(all_vars))

    # 1. Linearise BCs (NonLinearRobin → Robin)
    new_bcs = linearize_bcs(BCs, phi; ad_backend=ad_backend)

    # 2. Linearise model terms
    extra_sources = []
    # Key: objectid of target field, Value: List of coupling operators
    cross_terms = Dict{UInt, Vector{AbstractOperator}}()

    new_terms = map(model_eqn.model.terms) do term
        # Case A: Non-linear Differential Operators (Wrapped in NonlinearOperator)
        if term isa NonlinearOperator
            # ... (Existing single-field logic)
            map = term.map
            inner_op = term.op
            term_phi = inner_op.phi
            mesh = term_phi.mesh
            ad = _ad_backend(ad_backend)
            _check_device_ad(map, ad, _get_backend(mesh))

            jacobian = ScalarField(mesh)
            offset = ScalarField(mesh)
            reference = ScalarField(mesh)
            _linearise_launch(_linearise_operator!, term_phi,
                jacobian.values, offset.values, reference.values, term_phi.values, map, ad)
            return AffineOperator(inner_op, jacobian, offset, reference, map)

        # Case B: Standard Non-linear Implicit Source (NonLinearSi)
        elseif hasproperty(term, :type) && typeof(term.type) <: NonLinearSi
            map = term.type.func
            term_phi = term.phi
            mesh = term_phi.mesh
            ad = _ad_backend(ad_backend)
            _check_device_ad(map, ad, _get_backend(mesh))

            k_imp = ScalarField(mesh)
            s_exp = ScalarField(mesh)
            _linearise_launch(_linearise_source!, term_phi,
                k_imp.values, s_exp.values, term_phi.values, map, ad, term.sign, susp)
            push!(extra_sources, Source(s_exp))
            return Operator(k_imp, term_phi, term.sign, Si())

        else
            return term
        end
    end

    # 3. Rebuild Model and Equation
    new_terms_tuple = Tuple(new_terms)
    new_sources = (model_eqn.model.sources..., extra_sources...)
    new_model = Model{length(new_terms_tuple), length(new_sources)}(new_terms_tuple, new_sources)

    return new_bcs, (@set model_eqn.model = new_model), cross_terms
end

function _with_bcs(model_eqn::ModelEquation, BCs)
    @set model_eqn.equation.BCs = BCs
end
