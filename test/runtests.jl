using KrylovKit
using ParallelTestRunner

const init_code = quote
    using Random
    Random.seed!(76543210)

    using Test, TestExtras, Logging
    using LinearAlgebra, SparseArrays
    using KrylovKit
    using KrylovKit: SILENT_LEVEL, WARN_LEVEL, STARTSTOP_LEVEL, EACHITERATION_LEVEL
    using VectorInterface

    include($(joinpath(@__DIR__, "testsetup.jl")))
    using .TestSetup

    # Parameters
    # ----------
    const n = 10
    const N = 100

    const η₀ = 0.75 # seems to be necessary to get sufficient convergence for GKL iteration with Float32 precision
    const cgs = ClassicalGramSchmidt()
    const mgs = ModifiedGramSchmidt()
    const cgs2 = ClassicalGramSchmidt2()
    const mgs2 = ModifiedGramSchmidt2()
    const cgsr = ClassicalGramSchmidtIR(η₀)
    const mgsr = ModifiedGramSchmidtIR(η₀)
end

testsuite = find_tests(@__DIR__)
delete!(testsuite, "testsetup")

runtests(KrylovKit, ARGS; testsuite, init_code)
