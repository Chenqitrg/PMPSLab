# Run from PMPSLab: julia --project=. examples/gauge/07_configuration_tree.jl
import PMPSLab
import AlgorithmsInterface as AI
using TensorKit: truncrank
using Test: @test

config = PMPSLab.ProjectorGaugeFix(tol=1e-13, trunc=truncrank(8))
# A.I. owns algorithm display; its tree-display extension shows these fields.
display(config)
@test config isa AI.Algorithm
@test config.tol == 1e-13
nothing
