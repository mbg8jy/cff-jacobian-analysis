# Generalized observable-contribution comparisons

For every configuration, the point-level diagnostic CSV was used to recompute the kinematic mean for each `(observable, CFF, baseline)` combination and then the equal-weight mean over the 15 nonempty baselines. No older full-subset contribution table entered the calculation.

Each source was validated to contain 180 kinematic points, all 31 nonempty observable subsets, all eight CFF components, one row per point/subset/CFF combination, finite positive error and strength values, and 200 replicas. The three configurations use the same kinematic grid.

The entrywise comparison is

```text
absolute percent change = 100 * abs(varied - baseline) / abs(baseline)
```

The reported median is taken over all 40 observable-CFF entries, separately for xi and eta. A sign change uses the strict numerical sign of the unrounded double-averaged entry.

| Variation | Metric | Median abs. change | Mean abs. change | Maximum abs. change | Negative entries (baseline -> varied) | Sign changes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| perturbed KM15 truth | xi | 2.881% | 5.202% | 32.916% | 4 -> 4 | 0 |
| perturbed KM15 truth | eta | 1.849% | 10.079% | 239.188% | 0 -> 0 | 0 |
| experimental-like uncertainty and sparsity | xi | 36.504% | 44.279% | 229.732% | 4 -> 7 | 3 |
| experimental-like uncertainty and sparsity | eta | 7.359% | 12.575% | 45.850% | 0 -> 0 | 0 |

## Sign-changing entries

| Variation | Metric | Observable | CFF | Baseline | Varied |
| --- | --- | --- | --- | ---: | ---: |
| experimental-like uncertainty and sparsity | xi | BSA | ImEtilde | 0.0456964788045 | -0.059283128436 |
| experimental-like uncertainty and sparsity | xi | BCA | ReE | 0.0880451541627 | -0.0247465697947 |
| experimental-like uncertainty and sparsity | xi | DSA | ImHtilde | 0.133996008036 | -0.0324603018223 |
