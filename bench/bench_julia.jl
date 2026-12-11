# Julia side of bench/bench_vs_julia.py. Mirrors StreamSampling.jl's
# benchmark/benchmark_comparison_stream.jl: a stream of 10^8 - 1 elements of
# unknown length (Iterators.filter), so itsample uses a reservoir.
#
#   julia --project=<env with StreamSampling + BenchmarkTools> bench/bench_julia.jl [samples] [sizes...]
#
# Prints one line per case: JSON {"alg", "n", "ms"} (median wall time).
using StreamSampling, BenchmarkTools, Random

samples = length(ARGS) >= 1 ? parse(Int, ARGS[1]) : 5
sizes = length(ARGS) >= 2 ? parse.(Int, ARGS[2:end]) : [10^4, 10^5, 10^6, 10^7]

rng = Xoshiro(42)
stream = Iterators.filter(x -> x != 1, 1:10^8)
w(el) = Float64(el)

algs = (("L", AlgL(), false), ("RSWRSKIP", AlgRSWRSKIP(), false),
        ("AExpJ", AlgAExpJ(), true), ("WRSWRSKIP", AlgWRSWRSKIP(), true))

for (name, m, weighted) in algs, n in sizes
    b = weighted ?
        @benchmark(itsample($rng, $stream, $w, $n, $m), evals = 1, samples = samples, seconds = 600) :
        @benchmark(itsample($rng, $stream, $n, $m), evals = 1, samples = samples, seconds = 600)
    println("{\"alg\": \"$name\", \"n\": $n, \"ms\": $(median(b.times) / 1e6)}")
    flush(stdout)
end
