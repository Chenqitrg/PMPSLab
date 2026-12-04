using PMPSLab: GaugeInitialization, NuclearNorm, CostConvergence
using JLD2

struct DirectInitialization <: PMPSLab.AbstractInitialization end

struct IdentityGauge <: PMPSLab.AbstractGaugeFix end
PMPSLab.gaugefix!(mps::PeriodicMPS, ::IdentityGauge)::PeriodicMPS = mps

# A split algorithm can use the public convenience entry point without adopting
# ALSSplit's numerical state or its cache layout.
struct InitialGuessSplit <: PMPSLab.AbstractSplit end
function AI.solve(problem::PMPSLab.SplitProblem, ::InitialGuessSplit;
        iterate::Union{Nothing,PeriodicMPS}=nothing, copy_initial::Bool=true,
    )::NamedTuple{(:mps,:progress)}
    mps = isnothing(iterate) ? initial_approximation(problem.target, DirectInitialization()) :
        (copy_initial ? deepcopy(iterate) : iterate)
    return (mps=mps, progress=PMPSLab.SplitProgress())
end

function PMPSLab.initial_approximation(target::PeriodicMPS, ::DirectInitialization)::PeriodicMPS
    return PMPSLab.initial_approximation(target, PMPSLab.SVDInitialization())
end

@testset "Domain initialization strategies use the native A.I. lifecycle" begin
    target = rand(PeriodicMPS, ComplexF64, 2, (2, 2), 1)
    problem = PMPSLab.SplitProblem(target)
    algorithm = ALSSplit(initialization=DirectInitialization(),
        sweep=CircularSweep(max_sweeps=1), solver=CholeskySolve())
    state = @inferred AI.initialize_state(problem, algorithm)
    @test state.iteration == 0
    @test dense(state.iterate) ≈ dense(target)
    AI.increment!(state)
    AI.step!(problem, algorithm, state)
    @test state.progress.completed_updates == 1
    @test AI.solve_loop!(problem, algorithm, state) === state
    @test state.iteration == state.progress.completed_updates == 4
    @test dense(AI.finalize_state!(problem, algorithm, state).mps) ≈ dense(target)
end

@testset "Domain families constrain roles and support independent implementations" begin
    target = rand(PeriodicMPS, ComplexF64, 2, (2, 2), 1)
    initialization = GaugeInitialization(initialization=DirectInitialization(), gauge_fix=IdentityGauge())
    @test dense(initial_approximation(target, initialization)) ≈ dense(target)
    initial = split(target, InitialGuessSplit()).mps
    @test dense(initial) ≈ dense(target)
    @test split(target, initial, InitialGuessSplit(); copy_initial=false).mps === initial
    @test_throws MethodError PMPSLab.SplitEnvironmentPolicy(normal=DirectInitialization())
    @test_throws MethodError GaugeInitialization(gauge_fix=DirectInitialization())
    @test_throws TypeError ALSSplit(initialization=PMPSLab.DenseTransferPolicy(),
        sweep=CircularSweep(max_sweeps=1), solver=CholeskySolve())
    @test_throws TypeError ALSSplit(regularization=DirectInitialization(),
        sweep=CircularSweep(max_sweeps=1), solver=CholeskySolve())
end

@testset "Execution and restart use the explicitly supplied algorithm" begin
    target = rand(PeriodicMPS, ComplexF64, 2, (2, 2), 1)
    problem = PMPSLab.SplitProblem(target)
    algorithm = ALSSplit(sweep=CircularSweep(max_sweeps=1), solver=CholeskySolve())
    state = AI.initialize_state(problem, algorithm)
    exact = @set algorithm.error_measure = :exact
    saved = PMPSLab.snapshot(state)
    AI.solve_loop!(problem, exact, state)
    @test !isnothing(state.progress.exact_error)
    resumed = AI.solve(problem, exact; snapshot=saved)
    @test resumed.progress.completed_updates == 4
    @test resumed.progress.exact_error ≈ state.progress.exact_error atol=1e-12
    @test dense(resumed.mps) ≈ dense(state.iterate)
end

@testset "Nested algorithms support typed A.I. collections and storage" begin
    algorithms = AI.Algorithm[
        PMPSLab.ProjectorGaugeFix(), PMPSLab.GaugeInitialization(),
        PMPSLab.DenseTransferPolicy(), PMPSLab.NuclearNorm(), PMPSLab.GeometricDecay(),
    ]
    mktempdir(function check_algorithm_storage(path::String)::Nothing
        file = joinpath(path, "algorithms.jld2")
        jldsave(file; algorithms)
        restored = load(file, "algorithms")
        @test eltype(restored) === AI.Algorithm
        @test typeof.(restored) == typeof.(algorithms)
        @test restored[5].factor == algorithms[5].factor
        return nothing
    end)
end

@testset "Keyword constructors preserve nested algorithms and validation" begin
    original = ALSSplit(initialization=GaugeInitialization(), solver=CholeskySolve(),
        sweep=CircularSweep(max_sweeps=4), regularization=NuclearNorm(),
        stopping_criterion=CostConvergence())
    rebuilt = typeof(original)(;
        initialization=deepcopy(original.initialization), solver=original.solver,
        sweep=original.sweep, regularization=original.regularization,
        stopping_criterion=original.stopping_criterion,
    )
    @test rebuilt.sweep.max_sweeps == original.sweep.max_sweeps
    @test rebuilt.regularization.schedule.factor == original.regularization.schedule.factor
    @test_throws UndefKeywordError ALSSplit()
    @test_throws ArgumentError ALSSplit(; sweep=original.sweep, solver=original.solver,
        error_measure=:invalid)
    changed = @set original.regularization.schedule.factor = 0.6
    @test changed.regularization.schedule.factor == 0.6
    @test original.regularization.schedule.factor == 0.8
    @test_throws ArgumentError (@set original.regularization.schedule.factor = 1.1)
end

@testset "Native A.I. criteria survive Julia configuration storage" begin
    original = ALSSplit(sweep=CircularSweep(max_sweeps=4), solver=CholeskySolve(),
        stopping_criterion=AI.StopWhenAny(CostConvergence(), AI.StopAfterIteration(12)))
    mktempdir(function check_storage(path::String)::Nothing
        file = joinpath(path, "algorithm.jld2")
        jldsave(file; algorithm=original)
        restored = load(file, "algorithm")
        @test typeof(restored) === typeof(original)
        @test restored.sweep.max_sweeps == original.sweep.max_sweeps
        @test restored.stopping_criterion.criteria[2].max_iterations == 12
        return nothing
    end)
end
