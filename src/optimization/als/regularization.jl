# Both arrays are in normalized units and have exactly the MPS tensor spaces.
struct NuclearNormState{T<:AbstractTensorMap}
    auxiliary::Vector{T}
    dual::Vector{T}
end

"""Allocate policy-specific numerical buffers; these must not retain the algorithm."""
initialize_regularization(::NoRegularization, mps::PeriodicMPS, squared_norm::Number)::Nothing = nothing
function initialize_regularization(::NuclearNorm, mps::PeriodicMPS, squared_norm::Number)::NuclearNormState
    _validate_nnr_norm(squared_norm)
    return NuclearNormState([zero(t) for t in mps], [zero(t) for t in mps])
end

function _validate_nnr_norm(squared_norm::Number)
    C = real(squared_norm)
    isfinite(C) && C > 0 || throw(ArgumentError("NNR requires a finite, nonzero target norm"))
    return nothing
end

"""Positive divisor for reported reconstruction errors; defaults to original tensor units."""
regularization_scale(::AbstractRegularization, ::SplitState)::Float64 = 1.0
regularization_scale(::NuclearNorm, state::SplitState)::Real = real(state.target_squared_norm)

"""Optional scalar penalty reported in progress; defaults to nothing."""
regularization_penalty(::AbstractRegularization, ::SplitState)::Nothing = nothing

# Normalized target A/s^2 and approximation B/s, where C=<A|A> and s=C^(1/(2n)).
# Scaling the local equation is equivalent and avoids copying the whole target.
function _site_scale(state::SplitState)::Real
    C = real(state.target_squared_norm)
    return C^(one(C) / (2length(state.iterate)))
end

# Numerical kernels and progress use the same penalty rounded to tensor precision.
function regularization_penalty(policy::NuclearNorm, state::SplitState)::Real
    xi = _penalty(policy, state.progress.completed_sweeps)
    R = real(scalartype(state.iterate[1]))
    value = R(xi)
    isfinite(value) && value > 0 || throw(ArgumentError(
        "NNR penalty must be finite and positive in tensor precision $R; got $xi"))
    return value
end

"""Solve the site equation without mutating the iterate, caches or regularization buffers."""
function regularized_solution(
        ::NoRegularization, ::Nothing, solver::TensorLinearSolveLab.AbstractSolve,
        state::SplitState, site::Int,
        initial::AbstractTensorMap, environment::MPSKit.AbstractTransferMatrix,
        rhs::AbstractTensorMap,
    )::AbstractTensorMap
    return _solve_split_norm(solver, initial, environment, rhs)
end

function regularized_solution(
        policy::NuclearNorm, buffers::NuclearNormState, solver::TensorLinearSolveLab.AbstractSolve,
        state::SplitState, site::Int,
        initial::AbstractTensorMap, environment::MPSKit.AbstractTransferMatrix,
        rhs::AbstractTensorMap,
    )::AbstractTensorMap
    C = real(state.target_squared_norm)
    s = _site_scale(state)
    xi = regularization_penalty(policy, state)
    auxiliary = transpose(buffers.auxiliary[site], ((2,), (1, 3)))
    dual = transpose(buffers.dual[site], ((2,), (1, 3)))
    normalized_rhs = (s / C) * rhs + xi * auxiliary + dual
    normalized_solution = _solve_split_norm(
        solver, initial / s, environment, normalized_rhs;
        scale=s^2 / C, shift=xi,
    )
    return s * normalized_solution
end

# Work through TensorKit's sector blocks, without assuming a flat storage layout.
function _soft_threshold(tensor::AbstractTensorMap, threshold::Real)
    U, S, V, _ = svd_trunc(tensor, MPSKit.DefaultAlgorithm(; trunc=MPSKit.TruncationStrategy()))
    for (_, block) in blocks(S)
        block.diag .= max.(block.diag .- threshold, zero(eltype(block)))
    end
    return U * S * V
end

# Isolate the inserted bond: (L,P)|R at odd sites, L|(P,R) at even sites.
function _threshold_pair_bond(tensor::AbstractTensorMap, site::Int, threshold::Real)
    if isodd(site)
        return _soft_threshold(tensor, threshold)
    end
    return repartition(_soft_threshold(repartition(tensor, 1, 2), threshold), 2, 1)
end

"""Update only policy buffers after the site tensor and transfer caches have been committed."""
update_regularization!(::NoRegularization, ::Nothing, state::SplitState, site::Int)::Nothing = nothing
function update_regularization!(policy::NuclearNorm, buffers::NuclearNormState, state::SplitState, site::Int)::Nothing
    xi = regularization_penalty(policy, state)
    normalized = state.iterate[site] / _site_scale(state)
    auxiliary = _threshold_pair_bond(normalized - buffers.dual[site] / xi, site, xi)
    buffers.auxiliary[site] = auxiliary
    buffers.dual[site] += xi * (auxiliary - normalized)
    return nothing
end
