using PMPSLab: CostConvergence
@testset "NoStopping uses native state through resume, reset and groups" begin
    target = rand(Xoshiro(113), PeriodicMPS, ComplexF64, 2, (2, 2), 1)
    rule = PMPSLab.NoStopping()
    algorithm = ALSSplit(sweep=CircularSweep(max_sweeps=1), solver=CholeskySolve())
    problem = PMPSLab.SplitProblem(target)
    run = AI.initialize_state(problem, algorithm)
    @test run.stopping_criterion_state isa AI.DefaultStoppingCriterionState
    @test !AI.is_finished!(problem, algorithm, run)
    AI.increment!(run)
    AI.step!(problem, algorithm, run)
    restored = restore_split(PMPSLab.snapshot(run), target, algorithm)
    @test restored.stopping_criterion_state !== run.stopping_criterion_state
    invalid = PMPSLab.snapshot(run)
    invalid.stopping_criterion_state.at_iteration = 2
    @test_throws ArgumentError restore_split(invalid, target, algorithm)
    result = run_split!(algorithm, restored)
    @test result.progress.completed_updates == 4
    @test !result.progress.converged
    @test restored.stopping_criterion_state.at_iteration == 4
    @test occursin("4 site updates", AI.get_reason(rule, restored.stopping_criterion_state))
    @test occursin("reached", summary(rule, restored.stopping_criterion_state))
    finished = restore_split(PMPSLab.snapshot(restored), target, algorithm)
    @test AI.is_finished!(problem, algorithm, finished)
    AI.initialize_state!(problem, algorithm, rule, finished.stopping_criterion_state)
    @test !AI.is_active(rule, finished.stopping_criterion_state)
    grouped = ALSSplit(sweep=algorithm.sweep, solver=algorithm.solver,
        stopping_criterion=rule | AI.StopAfterIteration(2))
    grouped_run = AI.initialize_state(problem, grouped)
    @test run_split!(grouped, grouped_run).progress.completed_updates == 2
    @test !grouped_run.progress.converged
end

@testset "Convergence counters survive restart without retaining history" begin
    Random.seed!(307)
    target = rand(PeriodicMPS, ComplexF64, 2, (2, 2), 1)
    for sweep in (CircularSweep(max_sweeps=8), ZigzagSweep(max_sweeps=8))
        algorithm = ALSSplit(; sweep, solver=CholeskySolve(),
            stopping_criterion=CostConvergence(atol=1e-10, rtol=0, min_sweeps=4, consecutive_sweeps=2))
        problem = PMPSLab.SplitProblem(target)
        run = AI.initialize_state(problem, algorithm)
        while run.progress.completed_sweeps < 2
            @test !AI.is_finished!(problem, algorithm, run)
            AI.increment!(run)
            AI.step!(problem, algorithm, run)
        end
        # Save before checking this sweep's cost, then process that check on restoration.
        saved = PMPSLab.snapshot(run)
        restored = restore_split(saved, target, algorithm)
        expected = run_split!(algorithm, run)
        actual = run_split!(algorithm, restored)
        @test actual.progress.converged
        @test actual.progress.completed_sweeps == expected.progress.completed_sweeps == 4
        @test restored.stopping_criterion_state.stable_comparisons == run.stopping_criterion_state.stable_comparisons
        @test dense(actual.mps) ≈ dense(expected.mps)
        finished = restore_split(PMPSLab.snapshot(restored), target, algorithm)
        @test AI.is_finished!(problem, algorithm, finished)
        @test run_split!(algorithm, finished).progress === actual.progress
    end
end
