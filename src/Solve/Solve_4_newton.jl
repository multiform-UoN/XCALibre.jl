export newton_solve!, Newton, AbstractNewtonStep, FullStep, Damped, Backtracking
export Continuation, continuation_solve!

"""
    AbstractNewtonStep

Step-length rule of [`Newton`](@ref). A subtype implements `newton_step!(rule, try_step, rnorm)`:
`try_step(α)` moves the fields to `x + α δx` (from the same `x` on every call) and returns the
residual norm there, `rnorm` is the norm at `x`. It returns the norm of the last trial.
"""
abstract type AbstractNewtonStep end

"""
    FullStep()

Plain Newton step.
"""
struct FullStep <: AbstractNewtonStep end
newton_step!(::FullStep, try_step, rnorm) = try_step(1.0)

"""
    Damped(factor)

Constant fraction `factor` in (0, 1] of the Newton step.
"""
struct Damped <: AbstractNewtonStep
    factor::Float64
    Damped(factor) = 0 < factor <= 1 ? new(factor) : throw(ArgumentError("Damped factor must lie in (0, 1]"))
end
newton_step!(d::Damped, try_step, rnorm) = try_step(d.factor)

"""
    Backtracking(; shrink=0.5, decrease=1e-4, max_trials=10)

Start from the full step and shorten it until the residual norm falls below `(1 - decrease α)` times
the current one (also when it is not finite), at most `max_trials` times.
"""
@kwdef struct Backtracking <: AbstractNewtonStep
    shrink::Float64 = 0.5
    decrease::Float64 = 1e-4
    max_trials::Int = 10
end
function newton_step!(b::Backtracking, try_step, rnorm)
    α, trial = 1.0, try_step(1.0)
    for _ in 2:b.max_trials
        trial <= (1 - b.decrease*α)*rnorm && break
        α *= b.shrink
        trial = try_step(α)
    end
    return trial
end

"""
    Newton(; tol=1e-8, rtol=0.0, maxiter=20, step=FullStep(), susp=false, ad_backend=:forwarddiff, verbose=false)

Controls of [`newton_solve!`](@ref): stop when the residual norm is at most `max(tol, rtol ‖r₀‖)` or after
`maxiter` steps. `step` is `FullStep()`, `Damped(factor)`, `Backtracking()` or another
[`AbstractNewtonStep`](@ref). `susp` keeps negative source slopes explicit; `ad_backend`
(`:forwarddiff`, `:enzyme`) differentiates maps without an analytic derivative.
"""
@kwdef struct Newton{S<:AbstractNewtonStep}
    tol::Float64 = 1e-8
    rtol::Float64 = 0.0
    maxiter::Int = 20
    step::S = FullStep()
    susp::Bool = false
    ad_backend::Symbol = :forwarddiff
    verbose::Bool = false
end

"""
    newton_solve!(sys::MonolithicSystem, [bcs_list], config; newton=Newton(), kwargs...)
    newton_solve!(eqn::ModelEquation, config; kwargs...)
    newton_solve!(L::PDEOperator, phi, config; kwargs...)

Newton iterations on the assembled Jacobian of a coupled system or of one equation, on serial,
distributed and device meshes. `time`, `reference`, `preconditioner`, `use_preconditioner`,
`equilibrate`, `itmax`, `atol` and `rtol` are those of [`solve_monolithic!`](@ref).

A call is one time step: Time terms read the fields as they are on entry. CrankNicolson terms keep their
history in the equation, so build the system (or the scalar equation) once, before the time loop. Returns
`(converged, iterations, residuals, linear_iterations)`.
"""
newton_solve!(sys::MonolithicSystem, config; kwargs...) = newton_solve!(sys, nothing, config; kwargs...)
function newton_solve!(eqn::ModelEquation, config; kwargs...)
    eqn.type isa VectorModel && _check_history(eqn.model.terms) # split into new scalar equations here
    newton_solve!(MonolithicSystem([eqn], [get_phi(eqn)]), config; use_preconditioner=true, kwargs...)
end
newton_solve!(L::PDEOperator, phi, config; kwargs...) =
    (_check_history(L.templates); newton_solve!(L(phi), config; kwargs...))

_check_history(terms) = any(t -> Discretise._operator_type(t) isa Time{CrankNicolson}, terms) && throw(ArgumentError(
    "CrankNicolson keeps its history in the equation, which this call would rebuild every step; build a " *
    "MonolithicSystem once and pass that"))

function newton_solve!(
    sys::MonolithicSystem, bcs_list, config; newton=Newton(), time=nothing, reference=nothing,
    use_preconditioner=false, preconditioner=nothing, equilibrate=false, itmax=5000, atol=1e-12, rtol=1e-10
)
    mesh = sys.phi_list[1].mesh
    bcs_list = _bcs_list(sys, bcs_list)
    _check_newton_bcs(mesh, bcs_list)
    setup = _monolithic_setup(sys, config; preconditioner, use_preconditioner, itmax, atol, rtol)
    _sync_fields!(sys, config)
    previous = old_levels(sys)
    eqn = MonolithicEquation(sys, bcs_list)
    r = similar(eqn.b)

    # Linearise at the current fields and assemble. The linearised system A x = b holds at the
    # linearisation point up to the nonlinear residual, so r = A x - b is the exact residual and A the
    # Jacobian: boundary data enter b only.
    function residual_norm!()
        linear_sys, linear_bcs = _linearise(sys, bcs_list, newton)
        assemble_monolithic!(eqn, linear_sys, linear_bcs, config; time, previous)
        _foreach_reference(reference) do field, value, cellID
            apply_monolithic_reference!(eqn.A, eqn.b, sys, field, value, cellID)
        end
        mul!(r, eqn.A, extract_global_vector(sys))
        r .-= eqn.b
        return _owned_norm(r, sys)
    end

    solver = nothing
    linear_iterations = Int[]
    rnorm = residual_norm!()
    residuals = [rnorm]
    target = max(newton.tol, newton.rtol*rnorm)
    report() = newton.verbose && is_report_rank(mesh) &&
        @info "Newton iteration $(length(residuals))" residual=rnorm
    report()
    done() = isfinite(rnorm) && rnorm <= target
    while isfinite(rnorm) && !done() && length(linear_iterations) < newton.maxiter
        eqn.b .= .-r
        scale = equilibrate ? _equilibrate!(eqn, sys, config) : nothing
        isnothing(solver) && (solver = monolithic_solver(mesh, eqn, sys, setup, config))
        dx = fill!(similar(r), zero(eltype(r)))
        stats = monolithic_solve!(dx, solver, eqn, sys, setup, config)
        _warn_monolithic(setup, stats)
        push!(linear_iterations, stats.iterations)
        equilibrate && (dx .*= scale)

        x = extract_global_vector(sys)
        rnorm = newton_step!(newton.step, α -> begin
            set_fields!(sys, x)
            update_fields!(sys, dx, eltype(x)(α))
            _sync_fields!(sys, config)
            residual_norm!()
        end, rnorm)
        push!(residuals, rnorm)
        report()
    end
    return (converged=done(), iterations=length(residuals), residuals, linear_iterations)
end

# a NonLinearRobin patch is linearised about its average, which differs between ranks
_check_newton_bcs(mesh, bcs_list) = is_distributed_mesh(mesh) &&
    any(BC -> BC isa NonLinearRobin, Iterators.flatten(bcs_list)) && throw(ArgumentError(
        "NonLinearRobin is not supported on distributed meshes"))

# On a Laplacian, Extrapolated puts the owner value in b, so A is not the Jacobian of its (zero) flux;
# Zerogradient has the same flux, and the same coefficients in every other operator
_newton_bc(BC) = BC
_newton_bc(BC::Extrapolated) = Zerogradient(BC.ID, BC.value, BC.IDs_range)

function _linearise(sys, bcs_list, newton)
    (; susp, ad_backend) = newton
    linear = map(sys.equations, bcs_list) do eqn, BCs
        linear_bcs, linear_eqn, _ = linearize_physics(map(_newton_bc, BCs), eqn; susp, ad_backend)
        linear_eqn, linear_bcs
    end
    MonolithicSystem(first.(linear), sys.phi_list), last.(linear)
end

"""
    monolithic_residual!(r, sys::MonolithicSystem, bcs_list, config; newton=Newton(), time=nothing)

Nonlinear residual of `sys` at the current fields.
"""
function monolithic_residual!(r, sys::MonolithicSystem, bcs_list, config; newton=Newton(), time=nothing)
    linear_sys, linear_bcs = _linearise(sys, _bcs_list(sys, bcs_list), newton)
    A, b = assemble_monolithic_system(linear_sys, linear_bcs, config; time)
    mul!(r, A, extract_global_vector(sys))
    r .-= b
end

"""
    Continuation(; start=0.0, stop=1.0, step=0.1, min_step=1e-3, grow=1.5, shrink=0.5)

Path of a parameter λ from `start` to `stop` for [`continuation_solve!`](@ref). The increment starts at `step`,
grows by `grow` after a converged solve and shrinks by `shrink` after a failed one, down to `min_step`.
"""
@kwdef struct Continuation
    start::Float64 = 0.0
    stop::Float64 = 1.0
    step::Float64 = 0.1
    min_step::Float64 = 1e-3
    grow::Float64 = 1.5
    shrink::Float64 = 0.5
end

"""
    continuation_solve!(build, path::Continuation, config; newton=Newton(), kwargs...)

Newton solves along `path`, each starting from the last converged fields. `build(λ)` returns the
`MonolithicSystem` at λ, always on the same fields:

    continuation_solve!(Continuation(stop=10.0, step=1.0), config) do λ
        MonolithicSystem([L(λ)(T)], [T])
    end

Returns `(converged, parameter, solves)`; on failure the fields are those of the last converged λ.
"""
function continuation_solve!(build, path::Continuation, config; kwargs...)
    λ, Δ, solves = path.start, abs(path.step), 0
    target, direction = path.start, sign(path.stop - path.start)
    converged = false # at `path.start`
    while true
        sys = build(target)
        x = extract_global_vector(sys)
        result = newton_solve!(sys, config; kwargs...)
        solves += 1
        if result.converged
            converged && (Δ *= path.grow)
            converged, λ = true, target
            λ == path.stop && return (; converged=true, parameter=λ, solves)
        else
            set_fields!(sys, x)
            _sync_fields!(sys, config)
            Δ *= path.shrink
            (!converged || Δ < path.min_step) && return (; converged=false, parameter=λ, solves)
        end
        target = Δ >= abs(path.stop - λ) ? path.stop : λ + direction*Δ
    end
end
