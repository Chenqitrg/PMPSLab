"""
Policy for site transfer representation. Implement
`transfer_at(bra, ket, site, policy)`; periodic products, expectation and cache
construction/rebuilding then use the common generated-factor adapters.
"""
abstract type AbstractTransferPolicy <: AI.Algorithm end

# ------------------------------------------------------------------------------
# Transfer representation policies
# ------------------------------------------------------------------------------

"""
    DenseTransferPolicy()

Construct exact, materialized [`DenseTransferMatrix`](@ref) values.
"""
Base.@kwdef struct DenseTransferPolicy <: AbstractTransferPolicy end

"""
    TruncatedTransferPolicy(; trunc=truncerror(rtol=1e-13))

Construct factored [`TruncatedTransferMatrix`](@ref) site values and apply
`trunc` again whenever transfer products are accumulated.
"""
Base.@kwdef struct TruncatedTransferPolicy{
        T<:MPSKit.TruncationStrategy
    } <: AbstractTransferPolicy
    trunc::T = TensorKit.truncerror(; rtol=1.0e-13)
end

transfer_at(
    mps::PeriodicMPS, site::Int, policy::AbstractTransferPolicy
)::MPSKit.AbstractTransferMatrix = transfer_at(mps, mps, site, policy)
transfer_at(
    bra::PeriodicMPS, ket::PeriodicMPS, site::Int, ::DenseTransferPolicy
)::DenseTransferMatrix = transfer_at(bra, ket, site)
transfer_at(
    bra::PeriodicMPS, ket::PeriodicMPS, site::Int,
    policy::TruncatedTransferPolicy,
)::TruncatedTransferMatrix = transfer_at(bra, ket, site, policy.trunc)
