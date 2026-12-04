# Collection of transfer matrices over one period.
struct PeriodicTransferMatrix{T<:MPSKit.AbstractTransferMatrix} <:
       PeriodicProductsLab.AbstractPeriodicProduct{T}
    matrices::MPSKit.PeriodicVector{T}
end

Base.length(v::PeriodicTransferMatrix) = length(v.matrices)
Base.parent(v::PeriodicTransferMatrix) = v.matrices
Base.eachindex(v::PeriodicTransferMatrix) = eachindex(parent(v))
Base.iterate(v::PeriodicTransferMatrix, state::S...) where {S} =
    iterate(parent(v), state...)
Base.getindex(v::PeriodicTransferMatrix, i::Int) = v.matrices[i]
function Base.setindex!(
        v::PeriodicTransferMatrix{T}, transfer::T, i::Int
    ) where {T<:MPSKit.AbstractTransferMatrix}
    return v.matrices[i] = transfer
end

function _transfer_period_length(
        bra::PeriodicMPS{<:TensorKit.AbstractTensorMap{E,S,M,1}},
        ket::PeriodicMPS{<:TensorKit.AbstractTensorMap{E,S,M,1}},
    ) where {E,S,M}
    length(bra) == length(ket) || throw(DimensionMismatch(
        "bra has $(length(bra)) sites but ket has $(length(ket)) sites"
    ))
    return length(bra)
end

function _transfer_period_length(
        target::PeriodicMPS{<:TensorKit.AbstractTensorMap{E,S,3,1}},
        approximation::PeriodicMPS{<:TensorKit.AbstractTensorMap{E,S,2,1}},
    ) where {E,S}
    length(approximation) == 2 * length(target) || throw(DimensionMismatch(
        "the target has $(length(target)) two-physical-leg tensors but the " *
        "approximation has $(length(approximation)) single-physical-leg " *
        "tensors (expected $(2 * length(target)))"
    ))
    return length(target)
end

_transfer_period_length(
        approximation::PeriodicMPS{<:TensorKit.AbstractTensorMap{E,S,2,1}},
        target::PeriodicMPS{<:TensorKit.AbstractTensorMap{E,S,3,1}},
    ) where {E,S} = _transfer_period_length(target, approximation)

"""
    transfer_at(mps::PeriodicMPS, site::Int)
    transfer_at(mps::PeriodicMPS, site::Int, trunc)
    transfer_at(bra::PeriodicMPS, ket::PeriodicMPS, site::Int)
    transfer_at(bra::PeriodicMPS, ket::PeriodicMPS, site::Int, trunc)

Construct the transfer matrix at `site`. A mixed target/approximation pair is
contracted over the two corresponding single-physical-leg approximation
tensors. Supplying `trunc` returns a [`TruncatedTransferMatrix`](@ref);
otherwise the result is dense.
"""
transfer_at(mps::PeriodicMPS, site::Int) = transfer_at(mps, mps, site)

transfer_at(bra::PeriodicMPS, ket::PeriodicMPS, site::Int) =
    DenseTransferMatrix(bra[site], ket[site])

transfer_at(
        target::PeriodicMPS{<:TensorKit.AbstractTensorMap{E,S,3,1}},
        approximation::PeriodicMPS{<:TensorKit.AbstractTensorMap{E,S,2,1}},
        site::Int,
    ) where {E,S} = DenseTransferMatrix(
        target[site], approximation[2site - 1], approximation[2site]
    )

transfer_at(
        approximation::PeriodicMPS{<:TensorKit.AbstractTensorMap{E,S,2,1}},
        target::PeriodicMPS{<:TensorKit.AbstractTensorMap{E,S,3,1}},
        site::Int,
    ) where {E,S} = DenseTransferMatrix(
        approximation[2site - 1], approximation[2site], target[site]
    )

transfer_at(
        mps::PeriodicMPS,
        site::Int,
        trunc::MPSKit.TruncationStrategy,
    ) = transfer_at(mps, mps, site, trunc)

transfer_at(
        bra::PeriodicMPS,
        ket::PeriodicMPS,
        site::Int,
        trunc::MPSKit.TruncationStrategy,
    ) = TruncatedTransferMatrix(bra[site], ket[site], trunc)

transfer_at(
        target::PeriodicMPS{<:TensorKit.AbstractTensorMap{E,S,3,1}},
        approximation::PeriodicMPS{<:TensorKit.AbstractTensorMap{E,S,2,1}},
        site::Int,
        trunc::MPSKit.TruncationStrategy,
    ) where {E,S} = TruncatedTransferMatrix(
        target[site], approximation[2site - 1], approximation[2site], trunc
    )

transfer_at(
        approximation::PeriodicMPS{<:TensorKit.AbstractTensorMap{E,S,2,1}},
        target::PeriodicMPS{<:TensorKit.AbstractTensorMap{E,S,3,1}},
        site::Int,
        trunc::MPSKit.TruncationStrategy,
    ) where {E,S} = TruncatedTransferMatrix(
        approximation[2site - 1], approximation[2site], target[site], trunc
    )

function PeriodicTransferMatrix(
        bra::PeriodicMPS, ket::PeriodicMPS,
        policy::Union{AbstractTransferPolicy,MPSKit.TruncationStrategy}=DenseTransferPolicy(),
    )::PeriodicTransferMatrix
    N = _transfer_period_length(bra, ket)
    matrices = [transfer_at(bra, ket, site, policy) for site in 1:N]
    return PeriodicTransferMatrix(MPSKit.PeriodicVector(matrices))
end

PeriodicTransferMatrix(mps::PeriodicMPS,
    policy::Union{AbstractTransferPolicy,MPSKit.TruncationStrategy}=DenseTransferPolicy(),
)::PeriodicTransferMatrix = PeriodicTransferMatrix(mps, mps, policy)

"""
    build_transfer_cache(bra::PeriodicMPS, ket::PeriodicMPS, [policy])
    build_transfer_cache(mps::PeriodicMPS, [policy])

Build a transfer-product cache using `PeriodicProductsLab.build_cache(N, getter)`.
No separate period-sized element collection is created. `policy` accepts a
transfer policy or a truncation strategy and defaults to `DenseTransferPolicy()`.
Custom policies implement only `transfer_at(bra, ket, site, policy)`.
"""
function build_transfer_cache(
        bra::PeriodicMPS, ket::PeriodicMPS,
        policy::Union{AbstractTransferPolicy,MPSKit.TruncationStrategy}=DenseTransferPolicy(),
    )::PeriodicProductsLab.PeriodicCache
    N = _transfer_period_length(bra, ket)
    product_element_at(site::Int)::MPSKit.AbstractTransferMatrix = transfer_at(bra, ket, site, policy)
    return PeriodicProductsLab.build_cache(N, product_element_at)
end

build_transfer_cache(mps::PeriodicMPS,
    policy::Union{AbstractTransferPolicy,MPSKit.TruncationStrategy}=DenseTransferPolicy(),
)::PeriodicProductsLab.PeriodicCache = build_transfer_cache(mps, mps, policy)

function _rebuild_transfer_cache!(
        rebuild!::F, cache::PeriodicProductsLab.PeriodicCache,
        bra::PeriodicMPS, ket::PeriodicMPS,
        policy::Union{AbstractTransferPolicy,MPSKit.TruncationStrategy},
    )::PeriodicProductsLab.PeriodicCache where {F}
    N = _transfer_period_length(bra, ket)
    N == length(cache) || throw(DimensionMismatch(
        "cache has $(length(cache)) sites but transfer product has $N"
    ))
    product_element_at(site::Int)::MPSKit.AbstractTransferMatrix = transfer_at(bra, ket, site, policy)
    return rebuild!(cache, product_element_at)
end

"""
    rebuild_left_transfer_cache!(cache, bra, ket, [policy])
    rebuild_right_transfer_cache!(cache, bra, ket, [policy])
    rebuild_transfer_cache!(cache, bra, ket, [policy])

Repair one or both cache directions using generated transfer factors. Valid
prefixes and suffixes are reused without materializing a `PeriodicTransferMatrix`.
Report changed sites with `invalidate!` or `advance!` first. Changing a policy
requires invalidating all affected sites, or building a new compatible cache.
"""
rebuild_left_transfer_cache!(cache::PeriodicProductsLab.PeriodicCache,
    bra::PeriodicMPS, ket::PeriodicMPS,
    policy::Union{AbstractTransferPolicy,MPSKit.TruncationStrategy}=DenseTransferPolicy(),
)::PeriodicProductsLab.PeriodicCache =
    _rebuild_transfer_cache!(PeriodicProductsLab.rebuild_left!, cache, bra, ket, policy)

rebuild_right_transfer_cache!(cache::PeriodicProductsLab.PeriodicCache,
    bra::PeriodicMPS, ket::PeriodicMPS,
    policy::Union{AbstractTransferPolicy,MPSKit.TruncationStrategy}=DenseTransferPolicy(),
)::PeriodicProductsLab.PeriodicCache =
    _rebuild_transfer_cache!(PeriodicProductsLab.rebuild_right!, cache, bra, ket, policy)

rebuild_transfer_cache!(cache::PeriodicProductsLab.PeriodicCache,
    bra::PeriodicMPS, ket::PeriodicMPS,
    policy::Union{AbstractTransferPolicy,MPSKit.TruncationStrategy}=DenseTransferPolicy(),
)::PeriodicProductsLab.PeriodicCache =
    _rebuild_transfer_cache!(PeriodicProductsLab.rebuild!, cache, bra, ket, policy)

# Full-period product E₁ * E₂ * ... * E_N
Base.:*(ptm::PeriodicTransferMatrix) = PeriodicProductsLab.range_product(ptm, eachindex(ptm))

expectation(ptm::PeriodicTransferMatrix) = LinearAlgebra.tr(TensorKit.TensorMap(*(ptm)))

"""
    expectation(bra::PeriodicMPS, ket::PeriodicMPS, [policy])
    expectation(mps::PeriodicMPS, [policy])

Contract transfer elements one site at a time without materializing a
`PeriodicTransferMatrix`. Each site transfer is constructed exactly once.
`policy` accepts a transfer policy or a truncation strategy; the default is dense.
"""
function expectation(
        bra::PeriodicMPS, ket::PeriodicMPS,
        policy::Union{AbstractTransferPolicy,MPSKit.TruncationStrategy}=DenseTransferPolicy(),
    )::Number
    N = _transfer_period_length(bra, ket)
    product = transfer_at(bra, ket, 1, policy)
    for site in 2:N
        product = product * transfer_at(bra, ket, site, policy)
    end
    return LinearAlgebra.tr(TensorKit.TensorMap(product))
end

expectation(mps::PeriodicMPS,
    policy::Union{AbstractTransferPolicy,MPSKit.TruncationStrategy}=DenseTransferPolicy(),
)::Number = expectation(mps, mps, policy)

TensorKit.dot(bra::PeriodicMPS, ket::PeriodicMPS)::Number = expectation(bra, ket)
