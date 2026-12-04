using Test, PMPSLab, Random, TensorKit
using MPSKit: PeriodicVector, left_virtualspace, right_virtualspace
include("site_space_test.jl")
include("mps_test.jl")
include("mps_gauge_test.jl")
include("consistency_test.jl")
include("dense_single_physical_leg_test.jl")
include("contract_pairs_test.jl")
include("dense_two_physical_legs_test.jl")

@testset "datatype ownership and retired helpers" begin
    @test parentmodule(PeriodicMPS) === PMPSLab
    @test parentmodule(ALSSplit) === PMPSLab
    @test !isdefined(PMPSLab, :start_run)
    @test !isdefined(PMPSLab, :build_cache)
    @test !isdefined(PMPSLab, :one_mps2)
    @test !isdefined(PMPSLab, :pair_contraction)
    @test !isdefined(PMPSLab, :diff_norm)
end

include("gauge/runtests.jl")
include("environments/runtests.jl")

module TransferTests
include("transfers/runtests.jl")
end

module OptimizationTests
include("optimization/runtests.jl")
end
