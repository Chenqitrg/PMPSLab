# Random and uniform periodic MPS constructors.

function _check_matching_periods(P::AbstractVector, V::AbstractVector)::AbstractUnitRange
    length(P) == length(V) || throw(DimensionMismatch(
        "physical and virtual spaces must have the same length: " *
        "got $(length(P)) and $(length(V))"
    ))
    isempty(P) && throw(ArgumentError("a periodic MPS must contain at least one tensor"))
    Base.require_one_based_indexing(P, V)
    return eachindex(P)
end

_physical_space(d::Integer)::ElementarySpace = ℂ^d
function _physical_space(dimensions::Tuple{Vararg{Integer}})::Union{ElementarySpace,ProductSpace}
    isempty(dimensions) && throw(ArgumentError("at least one physical dimension is required"))
    return reduce(⊗, ℂ^d for d in dimensions)
end

function _mps_from_spaces(
        make_tensor::F,
        P::AbstractVector{<:Union{ElementarySpace,ProductSpace}},
        V::AbstractVector{<:ElementarySpace},
    )::PeriodicMPS where {F}
    tensors = [make_tensor(V[mod1(i - 1, length(V))] ⊗ P[i] ← V[i])
               for i in _check_matching_periods(P, V)]
    return PeriodicMPS(tensors)
end

"""
    rand([rng], PeriodicMPS, elt, N, d, D)
    rand([rng], PeriodicMPS, elt, N, physical_dimensions, D)
    rand([rng], PeriodicMPS, elt, N, P, V)
    rand([rng], PeriodicMPS, elt, P, V)

Generate a periodic MPS. An integer `d` creates one physical leg, while a tuple
such as `(d₁, d₂)` creates multiple physical legs. `P` may likewise be an
elementary or product space. The final form accepts periodic physical spaces
`P` and virtual spaces `V`. Both may be ordinary vectors or `PeriodicVector`s.
As in MPSKit, `V[i]` is the right virtual space of site `i`; the left space
is `V[i-1]`, wrapping periodically.
"""
function Random.rand(
        rng::Random.AbstractRNG, ::Type{PeriodicMPS}, elt::Type{<:Number},
        N::Integer, dimensions::Union{Integer,Tuple{Vararg{Integer}}}, D::Integer,
    )::PeriodicMPS
    return Random.rand(rng, PeriodicMPS, elt, N, _physical_space(dimensions), ℂ^D)
end

function Random.rand(
        rng::Random.AbstractRNG, ::Type{PeriodicMPS}, elt::Type{<:Number},
        N::Integer, P::Union{ElementarySpace,ProductSpace}, V::ElementarySpace,
    )::PeriodicMPS
    return Random.rand(rng, PeriodicMPS, elt, fill(P, N), fill(V, N))
end

function Random.rand(
        rng::Random.AbstractRNG, ::Type{PeriodicMPS}, elt::Type{<:Number},
        P::AbstractVector{<:Union{ElementarySpace,ProductSpace}},
        V::AbstractVector{<:ElementarySpace},
    )::PeriodicMPS
    make_tensor(space::TensorKit.TensorMapSpace)::AbstractTensorMap = Random.rand(rng, elt, space)
    return _mps_from_spaces(make_tensor, P, V)
end

Random.rand(::Type{PeriodicMPS}, elt::Type{<:Number}, N::Integer,
    dimensions::Union{Integer,Tuple{Vararg{Integer}}}, D::Integer,
)::PeriodicMPS = Random.rand(Random.default_rng(), PeriodicMPS, elt, N, dimensions, D)

Random.rand(::Type{PeriodicMPS}, elt::Type{<:Number}, N::Integer,
    P::Union{ElementarySpace,ProductSpace}, V::ElementarySpace,
)::PeriodicMPS = Random.rand(Random.default_rng(), PeriodicMPS, elt, N, P, V)

Random.rand(::Type{PeriodicMPS}, elt::Type{<:Number},
    P::AbstractVector{<:Union{ElementarySpace,ProductSpace}},
    V::AbstractVector{<:ElementarySpace},
)::PeriodicMPS = Random.rand(Random.default_rng(), PeriodicMPS, elt, P, V)

"""
    one_mps(elt, N, d, D) -> PeriodicMPS
    one_mps(elt, N, physical_dimensions, D) -> PeriodicMPS

Uniform periodic MPS whose tensors are all-ones matrices: physical space
`ℂ^d`, virtual space `ℂ^D`. A tuple such as `(d₁, d₂)` creates multiple
physical legs.

    one_mps(elt, N, P, V) -> PeriodicMPS

Same with an elementary or product physical space `P` and virtual space `V`.
Vectors of spaces are also accepted; `V[i]` specifies the right virtual space
of site `i`, as for `rand`.
"""
function one_mps(elt::Type{<:Number}, N::Integer,
        dimensions::Union{Integer,Tuple{Vararg{Integer}}}, D::Integer,
    )::PeriodicMPS
    return one_mps(elt, N, _physical_space(dimensions), ℂ^D)
end

function one_mps(elt::Type{<:Number}, N::Integer,
        P::Union{ElementarySpace,ProductSpace}, V::ElementarySpace,
    )::PeriodicMPS
    return one_mps(elt, fill(P, N), fill(V, N))
end

function one_mps(elt::Type{<:Number},
        P::AbstractVector{<:Union{ElementarySpace,ProductSpace}},
        V::AbstractVector{<:ElementarySpace},
    )::PeriodicMPS
    make_tensor(space::TensorKit.TensorMapSpace)::AbstractTensorMap = ones(elt, space)
    return _mps_from_spaces(make_tensor, P, V)
end
