export →, PDEOperator

const TemplateProduct = OperatorProduct{<:OperatorTemplate,<:OperatorTemplate}
const BoundProduct = OperatorProduct{<:Operator,<:Operator}
const TemplateTerm = Union{OperatorTemplate,NonlinearOperatorTemplate,Time,TemplateProduct}

@inline _negate_template(t::OperatorTemplate) = @set t.sign = -t.sign
@inline _negate_template(t::Union{NonlinearOperatorTemplate,NonlinearOperator}) = @set t.op.sign = -t.op.sign
@inline _negate_template(t::OperatorProduct) = OperatorProduct(_negate_template(t.outer), t.inner,
    t.BCs, isnothing(t.cache) ? nothing : ProductCache())
# Pre-bound cross-field Operator: negate sign in-place
@inline _negate_template(t::Operator) = @set t.sign = -t.sign

Base.:+(a::TemplateTerm, b::TemplateTerm) = PDEOperator((a, b), (), (), nothing)

# Normalise the "time term must come first" invariant (see
# TODO.md, "Hidden operator-ordering rules") for raw,
# not-yet-composed TemplateTerm addition too, mirroring the PDEOperator+Time
# special case further below. Without these, `Laplacian(...) + Time(...)`
# would silently place the time term second, while `Time(...) + Laplacian(...)`
# happened to already be correct — an order-dependent footgun in the PDE
# operator DSL. These overloads make both orderings equivalent.
Base.:+(a::TemplateTerm, b::OperatorTemplate{F,S,T,P}) where {F,S,T<:Time,P} =
    PDEOperator((b, a), (), (), nothing)
Base.:+(a::OperatorTemplate{F,S,T,P}, b::TemplateTerm) where {F,S,T<:Time,P} =
    PDEOperator((a, b), (), (), nothing)
# Disambiguate the (unusual) case of adding two time terms directly: preserve
# argument order rather than raising a method ambiguity error.
Base.:+(a::OperatorTemplate{F1,S1,T1,P1}, b::OperatorTemplate{F2,S2,T2,P2}) where
    {F1,S1,T1<:Time,P1,F2,S2,T2<:Time,P2} = PDEOperator((a, b), (), (), nothing)

Base.:+(a::TemplateTerm, b::Union{Operator,BoundProduct}) = PDEOperator((a, b), (), (), nothing)
Base.:+(a::Union{Operator,BoundProduct}, b::TemplateTerm) = PDEOperator((a, b), (), (), nothing)
Base.:+(a::PDEOperator, b::OperatorTemplate{F,S,T,P}) where {F,S,T<:Time,P} =
    PDEOperator((b, a.templates...), a.sources, a.BCs, a.setup)
# Symmetric case: Time(...) + PDEOperator(...), same normalisation as above.
Base.:+(a::OperatorTemplate{F,S,T,P}, b::PDEOperator) where {F,S,T<:Time,P} =
    PDEOperator((a, b.templates...), b.sources, b.BCs, b.setup)
Base.:+(a::PDEOperator, b::TemplateTerm) = PDEOperator((a.templates..., b), a.sources, a.BCs, a.setup)
Base.:+(a::PDEOperator, b::Src) = PDEOperator(a.templates, (a.sources..., b), a.BCs, a.setup)

# Accept pre-bound Operator as a "frozen" term in a PDEOperator expression.
# These are cross-field coupling terms (ScalarGrad, VectorDiv, GradDiv off-diagonal)
# whose phi is already set and must not be rebound when the operator is applied.
Base.:+(a::PDEOperator, b::Union{Operator,BoundProduct}) = PDEOperator((a.templates..., b), a.sources, a.BCs, a.setup)
Base.:-(a::PDEOperator, b::Union{Operator,BoundProduct}) =
    PDEOperator((a.templates..., _negate_template(b)), a.sources, a.BCs, a.setup)

Base.:-(a::TemplateTerm) = PDEOperator((_negate_template(a),), (), (), nothing)

Base.:-(a::TemplateTerm, b::TemplateTerm) = PDEOperator((a, _negate_template(b)), (), (), nothing)
Base.:-(a::TemplateTerm, b::Union{Operator,BoundProduct}) = PDEOperator((a, _negate_template(b)), (), (), nothing)
Base.:-(a::Union{Operator,BoundProduct}, b::TemplateTerm) = PDEOperator((a, _negate_template(b)), (), (), nothing)

Base.:-(a::PDEOperator, b::TemplateTerm) =
    PDEOperator((a.templates..., _negate_template(b)), a.sources, a.BCs, a.setup)

Base.:(==)(L::PDEOperator, s::Src) = PDEOperator(L.templates, (s,), L.BCs, L.setup)
Base.:(==)(L::PDEOperator, s::Vector{<:Src}) = PDEOperator(L.templates, Tuple(s), L.BCs, L.setup)
Base.:(==)(t::TemplateTerm, s::Src) = PDEOperator((t,), (s,), (), nothing)
Base.:(==)(t::TemplateTerm, s::Vector{<:Src}) = PDEOperator((t,), Tuple(s), (), nothing)

# PDEOperator scalar multiplication — scales all fluxes and sources by s
@inline _scale_template(t::OperatorTemplate, s) = @set t.flux = ScaledFlux(t.flux, s)
@inline _scale_template(t::NonlinearOperatorTemplate, s) = @set t.op.flux = ScaledFlux(t.op.flux, s)
@inline _scale_template(t::Operator, s) = @set t.flux = ScaledFlux(t.flux, s)
@inline _scale_template(t::OperatorProduct, s) = OperatorProduct(_scale_template(t.outer, s), t.inner,
    t.BCs, isnothing(t.cache) ? nothing : ProductCache())
@inline _scale_source(src::Src, s) = @set src.field = ScaledFlux(src.field, s)

Base.:*(L::PDEOperator, s::Number) = PDEOperator(
    Tuple(map(t -> _scale_template(t, s), L.templates)),
    Tuple(map(src -> _scale_source(src, s), L.sources)),
    L.BCs, L.setup
)
Base.:*(s::Number, L::PDEOperator) = L * s

Base.:+(a::Operator, b::Operator) = [a, b]
Base.:+(a::Vector{<:AbstractOperator}, b::Operator) = [a..., b]
Base.:+(a::Vector{<:AbstractOperator}, b::NonlinearOperator) = [a..., b]
Base.:+(a::Operator, b::NonlinearOperator) = [a, b]
Base.:+(a::NonlinearOperator, b::Operator) = [a, b]
Base.:+(a::NonlinearOperator, b::NonlinearOperator) = [a, b]

Base.:-(a::Operator) = begin
    @reset a.sign = -1
    [a]
end
Base.:-(a::NonlinearOperator) = begin
    @reset a.op.sign = -1
    [a]
end
Base.:-(a::Operator, b::Operator) = begin
    @reset b.sign = -1
    [a, b]
end
Base.:-(a::Operator, b::NonlinearOperator) = begin
    @reset b.op.sign = -1
    [a, b]
end
Base.:-(a::NonlinearOperator, b::Operator) = begin
    @reset b.sign = -1
    [a, b]
end
Base.:-(a::NonlinearOperator, b::NonlinearOperator) = begin
    @reset b.op.sign = -1
    [a, b]
end
Base.:-(a::Vector{<:AbstractOperator}, b::Operator) = begin
    @reset b.sign = -1
    [a..., b]
end
Base.:-(a::Vector{<:AbstractOperator}, b::NonlinearOperator) = begin
    @reset b.op.sign = -1
    [a..., b]
end

Base.:+(a::Vector{<:AbstractOperator}, b::OperatorTemplate) = PDEOperator(Tuple(a), (b,), nothing, nothing)
Base.:+(a::Vector{<:AbstractOperator}, b::NonlinearOperatorTemplate) = PDEOperator(Tuple(a), (), (b,), nothing)

Base.:-(a::Vector{<:AbstractOperator}, b::OperatorTemplate) = begin
    @reset b.sign = -1
    PDEOperator(Tuple(a), (b,), nothing, nothing)
end

# products bound to a field, in equations built from operators (`Model`)
const _BoundTerm = Union{Operator,NonlinearOperator,BoundProduct}
Base.:+(a::TemplateProduct, b::Time) = PDEOperator((b, a), (), (), nothing)
Base.:+(a::BoundProduct, b::Time) = PDEOperator((b, a), (), (), nothing)
Base.:+(a::BoundProduct, b::OperatorTemplate{F,S,T,P}) where {F,S,T<:Time,P} =
    PDEOperator((b, a), (), (), nothing)
Base.:+(a::BoundProduct, b::Operator{F,P,S,T}) where {F,P,S,T<:Time} = [b, a]
Base.:+(a::_BoundTerm, b::BoundProduct) = [a, b]
Base.:+(a::BoundProduct, b::Union{Operator,NonlinearOperator}) = [a, b]
Base.:+(a::Vector{<:AbstractOperator}, b::BoundProduct) = [a..., b]
Base.:-(a::BoundProduct) = [_negate_template(a)]
Base.:-(a::_BoundTerm, b::BoundProduct) = [a, _negate_template(b)]
Base.:-(a::BoundProduct, b::Union{Operator,NonlinearOperator}) = [a, _negate_template(b)]
Base.:-(a::Vector{<:AbstractOperator}, b::BoundProduct) = [a..., _negate_template(b)]
Base.:(==)(a::BoundProduct, b::Src) = Model{1,1}((a,), (b,))
Base.:(==)(a::BoundProduct, b::Vector{<:Src}) = Model{1,length(b)}((a,), (b...,))

# conditions of the intermediate field of a product
(→)(t::OperatorProduct, BCs::Union{Tuple,AbstractVector}) =
    OperatorProduct(t.outer, t.inner, BCs, isnothing(t.cache) ? nothing : ProductCache())

# Source operations

Base.:+(a::Src, b::Src) = [a, b]
Base.:+(a::Vector{<:Src}, b::Src) = [a..., b]

Base.:-(a::Src) = begin
    @reset a.sign = -1
    [a]
end

Base.:-(a::Src, b::Src) = begin
    @reset b.sign = -1
    [a, b]
end
Base.:-(a::Vector{<:Src}, b::Src) = begin
    @reset b.sign = -1
    [a..., b]
end

# Equality operation for model wrapper

Base.:(==)(a::Operator, b::Src) = begin
    Model{1,1}((a,),(b,))
end
Base.:(==)(a::NonlinearOperator, b::Src) = begin
    Model{1,1}((a,),(b,))
end

Base.:(==)(a::Vector{<:AbstractOperator}, b::Src) = begin
    Model{length(a),1}((a...,),(b,))
end

Base.:(==)(a::Operator, b::Vector{<:Src}) = begin
    Model{1,length(b)}((a,),(b...,))
end
Base.:(==)(a::NonlinearOperator, b::Vector{<:Src}) = begin
    Model{1,length(b)}((a...,),(b...,))
end

Base.:(==)(a::Vector{<:AbstractOperator}, b::Vector{<:Src}) = begin
    Model{length(a), length(b)}((a...,),(b...,))
end

(→)(model::Model{TN,SN,T,S}, BCs::Tuple) where {TN,SN,T,S} = begin
    phi = _term_phi(model.terms[1]) # Heuristic: first term determines the field
    if typeof(phi) <: ScalarField
        ModelEquation(ScalarModel(), model, ScalarEquation(phi, BCs, model.terms), nothing, nothing, nothing)
    elseif typeof(phi) <: VectorField
        ModelEquation(VectorModel(), model, VectorEquation(phi, BCs), nothing, nothing, nothing)
    end
end

(→)(model::Model{TN,SN,T,S}, BCs::AbstractVector) where {TN,SN,T,S} = model → Tuple(BCs)

# PDE scripts chain boundaries onto an operator and keep the collection they passed.
# The boundary kernel converts a vector to a tuple when it unrolls the patches.
(→)(L::PDEOperator, BCs::Union{Tuple,AbstractVector}) =
    PDEOperator(L.templates, L.sources, BCs, L.setup)

# an equation built before its model gets the wider pattern of the model's products
_with_products(eqn, terms) = eqn
_with_products(eqn::ScalarEquation, terms) =
    any(t -> t isa OperatorProduct, terms) ? ScalarEquation(eqn.phi, eqn.BCs, terms) : eqn

(→)(model::Model{TN,SN,T,S}, eqn::AbstractEquation) where {TN,SN,T,S}= begin
    # To-do: Add runtime check to ensure both sides are consistent (for now document)
    if S.parameters[1].parameters[1] <: AbstractScalarField
        ModelEquation(ScalarModel(), model, _with_products(eqn, model.terms), nothing, nothing, nothing)
    elseif S.parameters[1].parameters[1] <: AbstractVectorField
        ModelEquation(VectorModel(), model, eqn, nothing, nothing, nothing)
    end
end

# ── PDEOperator Binding Logic ───────────────────────────────────────────────

@inline _bind_template(t, phi) = t(phi)
# Pre-bound Operator (cross-field coupling): phi is already set — ignore bind-time phi
@inline _bind_template(t::Operator, phi) = t
@inline _bind_template(t::BoundProduct, phi) = t
# Time tag: call constructor to create Operator
@inline _bind_template(t::Time{T}, phi) where T = Time{T}(phi)

@inline _bind_templates(::Tuple{}, phi) = ()
@inline _bind_templates(templates::Tuple, phi) =
    (_bind_template(first(templates), phi), _bind_templates(Base.tail(templates), phi)...)

# Applying PDEOperator to a field produces a ModelEquation (complete BVP)
function (L::PDEOperator)(phi::ScalarField)
    terms = _bind_templates(L.templates, phi)
    model = Model{length(L.templates), length(L.sources)}(
        terms,
        L.sources
    )
    # Note: L.BCs might be empty/nothing here if not yet set
    ModelEquation(ScalarModel(), model, ScalarEquation(phi, L.BCs, terms), nothing, nothing, L.setup)
end

function (L::PDEOperator)(phi::VectorField)
    terms = _bind_templates(L.templates, phi)
    model = Model{length(L.templates), length(L.sources)}(
        terms,
        L.sources
    )
    ModelEquation(VectorModel(), model, VectorEquation(phi, L.BCs), nothing, nothing, L.setup)
end
