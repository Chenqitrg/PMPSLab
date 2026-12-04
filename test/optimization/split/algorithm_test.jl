using PMPSLab: RandomInitialization, IdentityInitialization, SVDInitialization, GaugeInitialization, SplitEnvironmentPolicy, CostTolerance, CostConvergence
using TensorKit: MatrixAlgebraKit
@testset "split — SVDInitialization, circular sweep, exact solve" begin
    B0 = rand(PeriodicMPS, ComplexF64, 4, 2, 2)
    A = contract_pairs(B0)
    algorithm = ALSSplit(;
        initialization=SVDInitialization(; trunc=TruncationStrategy()),
        sweep=CircularSweep(; max_sweeps=1),
        solver=CholeskySolve(),
    )
    B1 = split(A, algorithm).mps

    @test length(B1) == 4
    @test assertconsistency(B1) === nothing
    @test scalartype(B1[1]) == ComplexF64
    @test dense(B1) ≈ dense(A) rtol=1e-6
end

@testset "split — exact B0 stays unchanged after full sweep" begin
    B0 = rand(PeriodicMPS, ComplexF64, 4, 2, 2)
    A = contract_pairs(B0)
    algorithm, ctx = test_split_state(A, deepcopy(B0))
    for st in LatticeIteratorLab.sweep_states(CircularSweep(; max_sweeps=1), 4)
        update!(algorithm, ctx, st)
    end
    @test squared_distance(ctx.iterate, B0) ≈ 0 atol=1e-10
end

@testset "split — RandomInitialization + Z2 spaces, zigzag sweep" begin
    V = Z2Space(0 => 2, 1 => 1)
    P = Z2Space(0 => 2)
    mpsA = rand(PeriodicMPS, ComplexF64, 2, P ⊗ P, V)
    algorithm = ALSSplit(;
        initialization=RandomInitialization(; virtual_spaces=fill(V, 4)),
        sweep=ZigzagSweep(; max_sweeps=1),
        solver=LUSolve(),
    )
    B1 = split(mpsA, algorithm).mps

    @test length(B1) == 4
    @test assertconsistency(B1) === nothing
    @test scalartype(B1[1]) == ComplexF64
end

@testset "update! — exact periodic cost descends for both sweep orders" begin
    Random.seed!(1234)
    mpsA = rand(PeriodicMPS, ComplexF64, 2, (2, 2), 2)
    initialization = SVDInitialization(; trunc=TruncationStrategy(maxrank=1))

    for sweep in (
            CircularSweep(; max_sweeps=2),
            ZigzagSweep(; max_sweeps=2),
        )
        algorithm, ctx = test_split_state(mpsA, initial_approximation(mpsA, initialization); solver=LUSolve())
        previous_cost = squared_distance(mpsA, ctx.iterate)

        for st in LatticeIteratorLab.sweep_states(sweep, length(ctx.iterate))
            _, local_cost = update!(algorithm, ctx, st)
            exact_cost = squared_distance(mpsA, ctx.iterate)
            @test local_cost ≈ exact_cost rtol=1e-9 atol=1e-9
            @test exact_cost <= previous_cost + 1e-9 * max(previous_cost, 1.0)
            previous_cost = exact_cost
        end
    end
end

@testset "split — sweep progress log" begin
    Random.seed!(4321)
    mpsA = rand(PeriodicMPS, ComplexF64, 2, (2, 2), 2)
    nsweeps = 3
    algorithm = ALSSplit(;
        initialization=SVDInitialization(; trunc=TruncationStrategy(maxrank=1)),
        sweep=CircularSweep(; max_sweeps=nsweeps),
        solver=LUSolve(),
    )
    result, updates = collect_split(mpsA, algorithm)
    mpsB = result.mps
    sweep_costs = getfield.(updates[4:4:end], :local_cost)

    @test length(updates) == 4nsweeps
    @test length(sweep_costs) == nsweeps
    @test all(diff(sweep_costs) .<= 1e-9 .* max.(sweep_costs[1:(end - 1)], 1.0))
    @test sweep_costs[end] ≈ squared_distance(mpsA, mpsB) rtol=1e-10 atol=1e-10
    @test all(event.duration >= 0 for event in updates)
end
