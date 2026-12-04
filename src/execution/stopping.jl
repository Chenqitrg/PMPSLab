# Native stopping methods are loaded after ALSSplit and SplitState are defined.
const _CostCriterion = Union{CostTolerance,CostConvergence}

# Each criterion owns its history, including when nested in an A.I. criterion group.
mutable struct CostStoppingState <: AI.StoppingCriterionState
    at_iteration::Int
    last_error::Union{Nothing,Float64}
    stable_comparisons::Int
    last_sweep::Int
end

function AI.initialize_state(
        ::SplitProblem, ::ALSSplit, ::_CostCriterion,
    )::CostStoppingState
    return CostStoppingState(-1, nothing, 0, 0)
end

function AI.initialize_state!(
        ::SplitProblem, ::ALSSplit, ::_CostCriterion, state::CostStoppingState,
    )::CostStoppingState
    state.at_iteration = -1
    state.last_error = nothing
    state.stable_comparisons = 0
    state.last_sweep = 0
    return state
end

AI.indicates_convergence(::Type{CostTolerance})::Bool = true
AI.indicates_convergence(::Type{CostConvergence})::Bool = true

function AI.is_finished!(
        ::SplitProblem, algorithm::ALSSplit, state::SplitState,
        criterion::_CostCriterion, history::CostStoppingState,
    )::Bool
    AI.is_active(criterion, history) && return true
    progress = state.progress
    if progress.sweep_completed && progress.completed_sweeps > history.last_sweep
        current = algorithm.error_measure === :exact ? progress.exact_error : progress.local_cost
        converged, stable = check_convergence(
            criterion, history.last_error, current, progress.completed_sweeps, history.stable_comparisons,
        )
        history.last_error = current
        history.last_sweep = progress.completed_sweeps
        history.stable_comparisons = stable
        converged && (history.at_iteration = state.iteration)
    end
    return AI.is_active(criterion, history)
end

function AI.is_finished!(
        ::SplitProblem, ::ALSSplit, state::SplitState,
        criterion::NoStopping, history::AI.DefaultStoppingCriterionState,
    )::Bool
    isnothing(state.pending_iteration) && (history.at_iteration = state.iteration)
    return AI.is_active(criterion, history)
end

AI.is_finished(::SplitProblem, ::ALSSplit, ::SplitState,
    criterion::_CostCriterion, history::CostStoppingState)::Bool = AI.is_active(criterion, history)

function AI.get_reason(criterion::_CostCriterion, history::CostStoppingState)::Union{Nothing,String}
    AI.is_active(criterion, history) || return nothing
    return "Cost converged after $(history.last_sweep) sweeps.\n"
end

function AI.get_reason(criterion::NoStopping, history::AI.DefaultStoppingCriterionState)::Union{Nothing,String}
    AI.is_active(criterion, history) || return nothing
    return "Completed the configured traversal after $(history.at_iteration) site updates.\n"
end

function Base.summary(io::IO, criterion::_CostCriterion, history::CostStoppingState)::Nothing
    print(io, nameof(typeof(criterion)), ": ", AI.is_active(criterion, history) ? "reached" : "not reached")
    return nothing
end

AI.is_finished(::SplitProblem, ::ALSSplit, ::SplitState,
    criterion::NoStopping, history::AI.DefaultStoppingCriterionState,
)::Bool = AI.is_active(criterion, history)

function Base.summary(io::IO, criterion::NoStopping, history::AI.DefaultStoppingCriterionState)::Nothing
    print(io, "NoStopping: ", AI.is_active(criterion, history) ? "reached" : "not reached")
    return nothing
end
