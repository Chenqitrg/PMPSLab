import MPSKit

struct DirectTransferPolicy <: PMPSLab.AbstractTransferPolicy end

# Single-transfer consumers need only the four-argument operation; the common
# three-argument forwarding method must also accept downstream subtypes.
function PMPSLab.transfer_at(bra::PeriodicMPS, ket::PeriodicMPS, site::Int,
        ::DirectTransferPolicy,
    )::MPSKit.AbstractTransferMatrix
    return PMPSLab.transfer_at(bra, ket, site, PMPSLab.DenseTransferPolicy())
end

struct CountingTransferPolicy <: PMPSLab.AbstractTransferPolicy
    requested::Vector{Int}
end

function PMPSLab.transfer_at(bra::PeriodicMPS, ket::PeriodicMPS, site::Int,
        policy::CountingTransferPolicy,
    )::MPSKit.AbstractTransferMatrix
    push!(policy.requested, site)
    return transfer_at(bra, ket, site, DirectTransferPolicy())
end

@testset "A site-transfer policy supplies all periodic consumers" begin
    mps = rand(Xoshiro(112), PeriodicMPS, ComplexF64, 4, 2, 2)
    target = contract_pairs(mps)
    policy = CountingTransferPolicy(Int[])
    for (bra, ket) in ((mps, mps), (target, mps), (mps, target))
        empty!(policy.requested)
        @test expectation(bra, ket, policy) ≈ expectation(bra, ket)
        @test policy.requested == collect(1:PMPSLab._transfer_period_length(bra, ket))
        @test expectation(PeriodicTransferMatrix(bra, ket, policy)) ≈ expectation(bra, ket)
        cache = build_transfer_cache(bra, ket, policy)
        @test TensorMap(environment(cache, 1)) ≈ TensorMap(environment(build_transfer_cache(bra, ket), 1))
        empty!(policy.requested)
        @test rebuild_transfer_cache!(cache, bra, ket, policy) === cache
        @test isempty(policy.requested)
    end
    cache = build_transfer_cache(mps, policy)
    before = copy(TensorMap(environment(cache, 1)))
    mps[2] = 2 * mps[2]
    invalidate!(cache, 2)
    empty!(policy.requested)
    @test rebuild_left_transfer_cache!(cache, mps, mps, policy) === cache
    @test_throws StaleCacheError environment(cache, 1)
    @test rebuild_right_transfer_cache!(cache, mps, mps, policy) === cache
    @test policy.requested == [2, 3, 2]
    @test TensorMap(environment(cache, 1)) ≈ 4 * before
    @test expectation(mps, policy) ≈ expectation(mps)
    @test_throws DimensionMismatch rebuild_transfer_cache!(cache, target, target, policy)
end

@testset "Domain transfer policies inherit single-MPS forwarding" begin
    mps = rand(PeriodicMPS, ComplexF64, 4, 2, 1)
    @test dense(transfer_at(mps, 1, DirectTransferPolicy())) ≈
          dense(transfer_at(mps, mps, 1, DenseTransferPolicy()))
end

@testset "transfer keyword construction preserves truncation" begin
    for original in (DenseTransferPolicy(), TruncatedTransferPolicy(), TruncatedTransferPolicy(trunc=truncrank(3)))
        rebuilt = original isa DenseTransferPolicy ? typeof(original)() :
            typeof(original)(; trunc=deepcopy(original.trunc))
        @test typeof(rebuilt) === typeof(original)
        if original isa TruncatedTransferPolicy
            @test rebuilt.trunc == original.trunc
        end
    end
end
