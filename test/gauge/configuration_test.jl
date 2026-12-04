using TensorKit: MatrixAlgebraKit

@testset "projector keyword construction preserves truncation" begin
    for original in (ProjectorGaugeFix(), ProjectorGaugeFix(tol=1e-13, trunc=truncrank(4)))
        rebuilt = typeof(original)(;
            tol=original.tol, maxiter=original.maxiter, trunc=deepcopy(original.trunc),
            orthogonalization_algorithm=original.orthogonalization_algorithm,
        )
        @test rebuilt.trunc == original.trunc
        @test rebuilt.tol == original.tol
    end
end
