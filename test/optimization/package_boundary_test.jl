@testset "PMPS owns numerical state and implements A.I." begin
    @test parentmodule(PeriodicMPS) === PMPSLab
    @test parentmodule(PMPSLab.SplitSnapshot) === PMPSLab
    @test ALSSplit <: AI.Algorithm
    @test PMPSLab.SplitState <: AI.State
    @test PMPSLab.split === Base.split
    @test !isdefined(PMPSLab, :ExperimentLab)
    @test !isdefined(PMPSLab, :algorithm_steps)
    @test !isdefined(PMPSLab, :start_run)
end

@testset "nested sweep and solver policies use native A.I." begin
    @test LatticeIteratorLab.AbstractUpdate <: AI.Algorithm
    @test LatticeIteratorLab.AbstractSweep <: LatticeIteratorLab.AbstractUpdate
    @test TensorLinearSolveLab.AbstractSolve <: AI.Algorithm
    @test TensorLinearSolveLab.DenseSolve <: TensorLinearSolveLab.AbstractSolve
    @test CircularSweep(max_sweeps=1) isa AI.Algorithm
    @test CholeskySolve() isa AI.Algorithm
    loaded = Set(pkg.name for pkg in keys(Base.loaded_modules))
    @test !("ExperimentLab" in loaded)
    @test !("Configurations" in loaded)
end
