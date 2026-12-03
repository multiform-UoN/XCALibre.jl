export NonLinearRobin

struct NonLinearRobinValue{M}
    map::M
end
Adapt.@adapt_structure NonLinearRobinValue

"""
    NonLinearRobin(name, f, [df])
    NonLinearRobin(name, map::NonlinearMap)

Nonlinear flux condition `∇φ·n = f(φ)` at the faces of a patch, with the derivative `df` from automatic
differentiation when it is not given. `newton_solve!` and `linearize_physics` linearise it face by face.

# Example
    NonLinearRobin(:wall, T -> -h*(T^4 - T0^4))
"""
struct NonLinearRobin{I,V,R<:UnitRange} <: AbstractBoundary
    ID::I
    value::V
    IDs_range::R
end
Adapt.@adapt_structure NonLinearRobin

NonLinearRobin(name::Symbol, map::NonlinearMap) = NonLinearRobin(name, NonLinearRobinValue(map), 0:0)
NonLinearRobin(name::Symbol, f::Function) = NonLinearRobin(name, NonlinearMap(f))
NonLinearRobin(name::Symbol, f::Function, derivative::Function) = NonLinearRobin(name, NonlinearMap(f, derivative))

adapt_value(value::NonLinearRobinValue, mesh) = value

@define_boundary NonLinearRobin Laplacian{Linear} begin
    error("NonLinearRobin must be linearised before assembly: use newton_solve! or linearize_physics.")
end

# Robin condition with its own coefficients on every face, a·φ + ∇φ·n = value: what a NonLinearRobin
# becomes once linearised
struct FaceRobin{I,V,R<:UnitRange} <: AbstractBoundary
    ID::I
    value::V # (a, value), one entry per face of the patch
    IDs_range::R
end
Adapt.@adapt_structure FaceRobin

@inline function (bc::FaceRobin)(
    term::Operator, colval, rowptr, nzval, cellID, zcellID, cells, faces, fID, i, component, time)
    a, value = @inbounds bc.value.a[i], bc.value.value[i]
    Robin(bc.ID, RobinValue(a, one(a), value), bc.IDs_range)(
        term, colval, rowptr, nzval, cellID, zcellID, cells, faces, fID, i, component, time)
end
