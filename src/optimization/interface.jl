"""Algorithm solving a SplitProblem through A.I. The split convenience entry point expects (mps, progress); no ALS workspace layout is required."""
abstract type AbstractSplit <: AI.Algorithm end

"""Read-only target for a split. The algorithm supplies its initialization policy."""
struct SplitProblem{T<:PeriodicMPS} <: AI.Problem
    target::T
end
