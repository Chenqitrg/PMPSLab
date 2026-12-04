# Measure only at completed sweep boundaries; never repeat a stale exact error.
function _exact_error(algorithm::ALSSplit, run::SplitState, sweep_completed::Bool)::Union{Nothing,Float64}
    if sweep_completed && algorithm.error_measure === :exact
        return Float64(squared_distance(run.target, run.iterate) / regularization_scale(algorithm.regularization, run))
    end
    return nothing
end

# Commit the numerical update before A.I. checks stopping on its next loop pass.
# A failing stopping rule therefore cannot hide a completed tensor update.
function _finish_update!(
        algorithm::ALSSplit, run::SplitState,
        position::LatticeIteratorLab.SweepState,
        following::SplitPendingIteration,
        local_cost::Real,
        started::Float64,
    )::SplitProgress
    sweep_completed = LatticeIteratorLab.completes_sweep(position, following)
    exact_error = _exact_error(algorithm, run, sweep_completed)
    run.pending_iteration = following
    run.progress = SplitProgress(;
        completed_updates=run.progress.completed_updates + 1,
        completed_sweeps=run.progress.completed_sweeps + Int(sweep_completed),
        site=position.site,
        sweep=position.completed_sweeps + 1,
        direction=position isa LatticeIteratorLab.SweepState{LatticeIteratorLab.Forward} ? "forward" : "backward",
        local_cost,
        exact_error,
        sweep_completed,
        duration=time() - started,
        penalty=regularization_penalty(algorithm.regularization, run),
        cost_scale=regularization_scale(algorithm.regularization, run),
    )
    return run.progress
end

"""Perform one site update. The A.I. driver checks stopping and increments first."""
function AI.step!(problem::SplitProblem, algorithm::ALSSplit, run::SplitState)::SplitState
    problem.target === run.target ||
        throw(ArgumentError("target must match the numerical caches"))
    isnothing(run.pending_iteration) && throw(ArgumentError("split has no pending update"))
    position, cursor = run.pending_iteration
    following = iterate(run.sweep, cursor)
    started = time()

    _, local_cost = update!(algorithm, run, position)
    _finish_update!(algorithm, run, position, following, local_cost, started)
    return run
end
