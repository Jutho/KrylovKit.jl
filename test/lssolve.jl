# Test LSMR complete
@testset "LSMR small problem ($mode)" for mode in (:vector, :inplace, :outplace, :mixed)
    scalartypes = mode === :vector ? (Float32, Float64, ComplexF32, ComplexF64) :
        (ComplexF64,)
    @testset for T in scalartypes
        A = rand(T, (2 * n, n))
        U, S, V = svd(A)
        invS = 1 ./ S
        S[end] = 0 # make rank deficient
        invS[end] = 0 # choose minimal norm solution
        A = U * Diagonal(S) * V'

        b = rand(T, 2 * n)
        tol = tol = 10 * n * eps(real(T))
        x, info = @constinferred lssolve(
            wrapop(A, Val(mode)), wrapvec(b, Val(mode));
            maxiter = 3, krylovdim = 1, verbosity = SILENT_LEVEL
        ) # no reorthogonalization
        r = b - A * unwrapvec(x)
        @test unwrapvec(info.residual) ≈ r
        @test info.normres ≈ norm(A' * r)
        @test info.converged == 0
        @test_logs lssolve(
            wrapop(A, Val(mode)), wrapvec(b, Val(mode)); maxiter = 3,
            verbosity = SILENT_LEVEL
        )
        @test_logs (:warn,) lssolve(
            wrapop(A, Val(mode)), wrapvec(b, Val(mode)); maxiter = 3,
            verbosity = WARN_LEVEL
        )
        @test_logs (:info,) (:warn,) lssolve(
            wrapop(A, Val(mode)), wrapvec(b, Val(mode));
            maxiter = 3, verbosity = STARTSTOP_LEVEL
        )

        alg = LSMR(; maxiter = n, tol = tol, verbosity = SILENT_LEVEL, krylovdim = n)
        # reorthogonalisation is essential here to converge in exactly n iterations
        x, info = @constinferred lssolve(wrapop(A, Val(mode)), wrapvec(b, Val(mode)), alg)

        @test info.converged > 0
        @test abs(inner(V[:, end], unwrapvec(x))) < alg.tol
        @test unwrapvec(x) ≈ V * Diagonal(invS) * U' * b
        @test_logs lssolve(wrapop(A, Val(mode)), wrapvec(b, Val(mode)), alg)
        alg = LSMR(; maxiter = 2 * n, tol = tol, verbosity = WARN_LEVEL)
        @test_logs lssolve(wrapop(A, Val(mode)), wrapvec(b, Val(mode)), alg)
        alg = LSMR(; maxiter = 2 * n, tol = tol, verbosity = STARTSTOP_LEVEL)
        @test_logs (:info,) (:info,) lssolve(
            wrapop(A, Val(mode)), wrapvec(b, Val(mode)),
            alg
        )
        alg = LSMR(; maxiter = 2 * n, tol = tol, verbosity = EACHITERATION_LEVEL)
        @test_logs min_level = Logging.Warn lssolve(
            wrapop(A, Val(mode)),
            wrapvec(b, Val(mode)),
            alg
        )

        λ = rand(real(T))
        alg = LSMR(; maxiter = n, tol = tol, verbosity = SILENT_LEVEL, krylovdim = n)
        # reorthogonalisation is essential here to converge in exactly n iterations
        x, info = @constinferred lssolve(
            wrapop(A, Val(mode)), wrapvec(b, Val(mode)), alg,
            λ
        )

        r = b - A * unwrapvec(x)
        @test info.converged > 0
        @test A' * r ≈ λ^2 * unwrapvec(x) atol = 2 * tol

        if mode == :vector && T <: Complex
            A = rand(T, (2 * n, n)) .- one(T) / 2
            B = rand(T, (2 * n, n)) .- one(T) / 2
            f = buildrealmap(A, B)
            # the effective linear problem has twice the size, so 4n x 2n
            alg = LSMR(; maxiter = 2 * n, tol = tol, verbosity = SILENT_LEVEL, krylovdim = 2 * n)
            xr, infor = @constinferred reallssolve(f, b, alg)
            @test infor.converged > 0
            y = (A * xr + B * conj(xr))
            @test b ≈ y + infor.residual
            @test (A' * b + conj(B' * b)) ≈ (A' * y + conj(B' * y))
        end
    end
end
@testset "LSMR large problem ($mode)" for mode in (:vector, :inplace, :outplace, :mixed)
    scalartypes = mode === :vector ? (Float64, ComplexF64) : (ComplexF64,)
    @testset for T in scalartypes
        A = rand(T, (2 * N, N)) .- (one(T) / 2)
        b = rand(T, 2 * N) .- (one(T) / 2)

        tol = 10 * N * eps(real(T))
        x, info = @constinferred lssolve(
            wrapop(A, Val(mode)), wrapvec(b, Val(mode));
            maxiter = N, tol = tol, verbosity = SILENT_LEVEL,
            krylovdim = 5
        )

        r = b - A * unwrapvec(x)
        @test info.converged > 0
        @test norm(A' * r) < 5 * tol # there seems to be some loss of precision in the computation of the convergence measure

        if mode == :vector && T <: Complex
            A = rand(T, (2 * N, N)) .- one(T) / 2
            B = rand(T, (2 * N, N)) .- one(T) / 2
            f = buildrealmap(A, B)
            alg = LSMR(; maxiter = N, tol = tol, verbosity = SILENT_LEVEL, krylovdim = 5)
            xr, infor = @constinferred reallssolve(f, b, alg)
            @test infor.converged > 0
            y = (A * xr + B * conj(xr))
            @test b ≈ y + infor.residual
            @test (A' * b + conj(B' * b)) ≈ (A' * y + conj(B' * y))
        end
    end
end
@testset "LSMR with Aᴴb = 0 ($mode)" for mode in (:vector, :inplace, :outplace, :mixed)
    scalartypes = mode === :vector ? (Float32, Float64, ComplexF32, ComplexF64) :
        (ComplexF64,)
    @testset for T in scalartypes
        # the last n rows of A vanish, so both b = 0 and b supported on them give Aᴴb = 0
        A = vcat(rand(T, (n, n)), zeros(T, (n, n)))
        for b in (zeros(T, 2 * n), vcat(zeros(T, n), rand(T, n))), tol in (0, 1.0e-8)
            for λ in (0, rand(real(T)))
                x, info = @constinferred lssolve(
                    wrapop(A, Val(mode)), wrapvec(b, Val(mode)),
                    LSMR(; tol, verbosity = SILENT_LEVEL), λ
                )
                @test iszero(unwrapvec(x))
                @test unwrapvec(info.residual) == b
                @test info.converged == 1
                @test info.numops == 1
            end
        end
    end
end

mutable struct _SkipPushOp
    k::Int
    skip_until::Int
end
(_op::_SkipPushOp)(x, ::Val{false}) = ((_op.k += 1) <= _op.skip_until ? [1.0, 1.0e-8, 0.0] : [x[1], 1.0, 0.0])
(_op::_SkipPushOp)(x, ::Val{true}) = [x[1], x[2], x[3]]

@testset "LSMR ring-buffer indexing after skipped basis push" begin
    # When an iteration skips pushing to V (α <= tol or β <= tol) before termination,
    # subsequent reorthogonalization and insertion must index by length(V), not numiter.
    x, info = lssolve(
        _SkipPushOp(0, 1), [1.0e12, 0.0, 0.0],
        LSMR(; krylovdim = 4, maxiter = 10, tol = 1.0e-6, orth = ClassicalGramSchmidt(), verbosity = SILENT_LEVEL),
    )
    @test info.converged == 1 && all(isfinite, x)
    # Also verify a second skip-push case with krylovdim = 3
    x2, info2 = lssolve(
        _SkipPushOp(0, 3), [1.0e12, 0.0, 0.0],
        LSMR(; krylovdim = 3, maxiter = 10, tol = 1.0e-6, orth = ClassicalGramSchmidt(), verbosity = SILENT_LEVEL),
    )
    @test info2.converged == 1 && all(isfinite, x2)
end
