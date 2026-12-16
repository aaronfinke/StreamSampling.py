# `merge` / `merge!` leave samplers in a wrong state: fitting after a merge gives biased samples

**Package:** StreamSampling.jl v0.7.0 (commit `297d909`)
**Julia:** 1.13.4
**Affected:** `merge` and `merge!` for `AlgRSWRSKIP` (single and multi) and `AlgWRSWRSKIP` (multi)

## Summary

A merged sampler returns a correct sample right away. But if you keep calling `fit!` on it, the sample stops being uniform (or weight-proportional). In one case, `fit!` throws an error. There are two causes:

1. **The skip state is summed.** `merge`/`merge!` set the merged sampler's `skip_k` to the sum of the inputs' `skip_k` (and `skip_w` to the sum of their `skip_w`). That number has the wrong distribution for the next replacement in the merged stream. Elements fitted after the merge are taken too rarely.
2. **Merging before `n` elements have been seen.** If the inputs together have seen fewer than `n` elements, `merge!` fills all `n` slots of `value` but leaves `seen_k < n`. The next `fit!` is then still in the fill phase:
   - `AlgRSWRSKIP` overwrites slot `seen_k + 1` of the already-resampled reservoir, which biases the result.
   - `AlgWRSWRSKIP` throws a `DimensionMismatch`, because `merge!` emptied `weights` and the fill-phase resample then gets weight and value vectors of different lengths.

A sample read straight after a merge is correct; `merge_tests.jl` only checks that case, so these bugs slip through.

## Reproduction

Self-contained; needs `StreamSampling`, `HypothesisTests`, `Random`.

```julia
using StreamSampling, Random, HypothesisTests

# 1a. Single-element RSWRSKIP: merge!, then keep fitting.
#     Exact: the value is uniform over 1:10, so P(value in 7:10) = 0.4.
rng = Xoshiro(3)
counts = zeros(Int, 10)
for _ in 1:10^5
    s1 = ReservoirSampler{Int}(rng, AlgRSWRSKIP()); s2 = ReservoirSampler{Int}(rng, AlgRSWRSKIP())
    for x in 1:3; fit!(s1, x); end
    for x in 4:6; fit!(s2, x); end
    merge!(s1, s2)
    for x in 7:10; fit!(s1, x); end
    counts[value(s1)] += 1
end
println("1a  pvalue = ", pvalue(ChisqTest(counts, fill(0.1, 10))),
        "   P(value in 7:10) = ", sum(counts[7:10]) / 10^5, "  (exact 0.4)")

# 1b. Multi-element RSWRSKIP (n = 2): merge!, then keep fitting.
#     Exact: two iid uniform draws from 1:10, so P(both in 7:10) = 0.16.
rng = Xoshiro(1)
res = zeros(Int, 10, 10)
for _ in 1:10^5
    s1 = ReservoirSampler{Int}(rng, 2, AlgRSWRSKIP()); s2 = ReservoirSampler{Int}(rng, 2, AlgRSWRSKIP())
    for x in 1:3; fit!(s1, x); end
    for x in 4:6; fit!(s2, x); end
    merge!(s1, s2)
    for x in 7:10; fit!(s1, x); end
    res[shuffle!(rng, value(s1))...] += 1
end
println("1b  pvalue = ", pvalue(ChisqTest(vec(res), fill(1/100, 100))),
        "   P(both in 7:10) = ", sum(res[7:10, 7:10]) / 10^5, "  (exact 0.16)")

# 2a. RSWRSKIP (n = 3), merged before n elements were seen, then keep fitting.
#     Exact: three iid uniform draws from 1:10, so P(1 in sample) = 1 - 0.9^3 = 0.271.
rng = Xoshiro(2)
res = Dict{NTuple{3,Int},Int}()
for _ in 1:10^5
    s1 = ReservoirSampler{Int}(rng, 3, AlgRSWRSKIP()); s2 = ReservoirSampler{Int}(rng, 3, AlgRSWRSKIP())
    fit!(s1, 1); fit!(s2, 2)
    merge!(s1, s2)
    for x in 3:10; fit!(s1, x); end
    k = Tuple(sort(value(s1))); res[k] = get(res, k, 0) + 1
end
exact = Dict{NTuple{3,Int},Float64}()
for a in 1:10, b in 1:10, c in 1:10
    k = Tuple(sort([a, b, c])); exact[k] = get(exact, k, 0.0) + 1/1000
end
ks = collect(keys(exact))
println("2a  pvalue = ", pvalue(ChisqTest([get(res, k, 0) for k in ks], [exact[k] for k in ks])),
        "   P(1 in sample) = ", sum(v for (k, v) in res if 1 in k) / 10^5, "  (exact 0.271)")

# 2b. WRSWRSKIP, same scenario: throws.
s1 = ReservoirSampler{Int}(3, AlgWRSWRSKIP()); s2 = ReservoirSampler{Int}(3, AlgWRSWRSKIP())
fit!(s1, 1, 1.0); fit!(s2, 2, 1.0)
merge!(s1, s2)
for x in 3:10; fit!(s1, x, 1.0); end   # DimensionMismatch: Inconsistent lengths.
```

Output:

```
1a  pvalue = 0.0   P(value in 7:10) = 0.20984  (exact 0.4)
1b  pvalue = 0.0   P(both in 7:10) = 0.13806  (exact 0.16)
2a  pvalue = 0.0   P(1 in sample) = 0.34598  (exact 0.271)
ERROR: DimensionMismatch: Inconsistent lengths.
```

Cases 1a and 1b show elements fitted after the merge being under-sampled. Case 2a shows early elements being over-sampled.

## Cause

Cause 1 is the summed skip state:

- `UnweightedSamplingSingle.jl`: `merge` returns `s1.skip_k + s2.skip_k`, and `merge!` does `s1.skip_k += s2.skip_k`.
- `UnweightedSamplingMulti.jl`: `merge` and `merge!` use `skip_k = sum(skip_k)`.
- `WeightedSamplingMulti.jl`: `merge` and `merge!` use `skip_w = sum(skip_w)`.

Every one of these skips is a fresh random draw that depends only on the sampler's current state: `seen_k` (or the total weight `state`) and `n`. For example, the multi-element RSWRSKIP skip is `ceil(seen_k / q) - 1` with `q = exp(-randexp/n)`. After a merge, the correct skip is a fresh draw from the *merged* `seen_k` / `state`. The sum of the inputs' skips is a different random variable. It is roughly `k` times larger for `k` inputs, which is why later elements enter too rarely.

Cause 2 is merging before `n` elements have been seen. `merge!` sets `seen_k = sum(seen_k) < n` while `value` holds `n` resampled elements. For WRSWRSKIP it also calls `empty!(s1.weights)`. The fill-phase branch of `_fit!` (`seen_k <= n`) then writes into an already-full reservoir. For WRSWRSKIP, `weights` no longer has the length `value` has, so the fill-phase resample fails.

## Suggested fix

1. After a merge, draw a fresh skip from the merged state instead of summing:

   ```julia
   # single RSWRSKIP (merge and merge!)
   s.skip_k = ceil(Int, s.seen_k / rand(s.rng))
   # multi RSWRSKIP / WRSWRSKIP (merge and merge!): reuse the existing helper
   s = recompute_skip!(s, s.n)
   ```

2. If the inputs together have seen fewer than `n` elements, every input is still in its fill phase. Their elements and weights are all still stored, so the merge can be exact: collect each input's first `nobs(s)` values (and weights), empty the target, and `fit!` them again. Otherwise, keep the current multinomial reduction.

Both fixes are implemented and tested in a C/Python port (`streamsampling`, `tests/test_merge.py::test_fit_after_merge` and `test_merge_during_fill_then_fit`). With them, case 1b gives p = 0.39 and P(both in 7:10) = 0.1595, and case 2a matches the exact distribution.
