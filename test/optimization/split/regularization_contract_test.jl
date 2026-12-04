using JLD2
using LinearAlgebra: norm
import MPSKit

# A stateless regularizer shares Nothing buffers with ordinary ALS, but must
# still receive its own local solve and reporting semantics.
struct ScaledRidge <: PMPSLab.AbstractRegularization
    strength::Float64
end

PMPSLab.initialize_regularization(::ScaledRidge, ::PeriodicMPS, ::Number)::Nothing = nothing
PMPSLab.regularization_scale(::ScaledRidge, ::PMPSLab.SplitState)::Float64 = 2.0
PMPSLab.update_regularization!(::ScaledRidge, ::Nothing, ::PMPSLab.SplitState, ::Int)::Nothing = nothing
PMPSLab.restore_regularization(::ScaledRidge, ::Nothing, ::PeriodicMPS, ::Number)::Nothing = nothing

function PMPSLab.regularized_solution(
        policy::ScaledRidge, ::Nothing, solver::TensorLinearSolveLab.AbstractSolve,
        ::PMPSLab.SplitState, ::Int, initial::AbstractTensorMap,
        environment::MPSKit.AbstractTransferMatrix, rhs::AbstractTensorMap,
    )::AbstractTensorMap
    return PMPSLab._solve_split_norm(solver, initial, environment, rhs; shift=policy.strength)
end

@testset "Regularization dispatches on policy without owning configuration" begin
    Random.seed!(819)
    target = rand(PeriodicMPS, ComplexF64, 2, (2, 2), 1)
    problem = PMPSLab.SplitProblem(target)
    plain = ALSSplit(sweep=CircularSweep(max_sweeps=2), solver=CholeskySolve())
    algorithm = @set plain.regularization = ScaledRidge(0.5)
    algorithm = @set algorithm.error_measure = :exact
    state = @inferred AI.initialize_state(problem, algorithm)
    baseline = AI.initialize_state(problem, plain; iterate=state.iterate)
    position = first(state.pending_iteration)
    tensor, _ = PMPSLab._solve_local_update(algorithm, state, position)
    unregularized, _ = PMPSLab._solve_local_update(plain, baseline, position)
    @test norm(tensor) < norm(unregularized)
    @test !isapprox(tensor, unregularized)

    AI.increment!(state)
    AI.step!(problem, algorithm, state)
    @test state.progress.cost_scale == 2.0
    @test isnothing(state.progress.penalty)
    mktempdir(function check_regularization_restart(path::String)::Nothing
        file = joinpath(path, "checkpoint.jld2")
        jldsave(file; snapshot=PMPSLab.snapshot(state))
        saved = load(file, "snapshot")
        # Resumption selects its algorithm explicitly; neither equality nor a
        # policy identity is needed to use the same compatible numerical data.
        changed = @set algorithm.regularization = ScaledRidge(0.75)
        expected = AI.solve_loop!(problem, changed, state)
        actual = AI.solve(problem, changed; snapshot=saved)
        @test actual.progress.completed_updates == 8
        @test dense(actual.mps) ≈ dense(expected.iterate)
        @test actual.progress.exact_error ≈ squared_distance(target, actual.mps) / 2
        return nothing
    end)
end
