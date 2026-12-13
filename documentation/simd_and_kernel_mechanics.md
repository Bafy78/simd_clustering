# ⚙️ SIMD and kernel mechanics

## 🧠 SIMD vocabulary and data shapes

The project uses EVE vectors as the common SIMD abstraction:

* `wide_f` is a SIMD vector of `float` used by the Lloyd/GMM/K-Means++ paths.
* `wide_i` is a SIMD vector of `int` with the same cardinality as `wide_f`.
* HDBSCAN is intentionally double-only and uses its own `hdbscan_wide` / `hdbscan_wide_i` aliases for `double` stage-boundary computations.
* `cardinal` / `simd_cardinal()` is the number of scalar values processed by one SIMD vector.

The Lloyd, GMM, and K-Means++ kernels use `float` deliberately, which gives twice as many scalar lanes per vector register as `double`, an extra advantage to SIMD.

The most important idea is that SIMD lanes almost always represent **different samples**. A single SIMD register therefore contains the same dimension for several samples at once:

```
wide_f x_d

lane:    0    1    2    3    ...
sample: s0   s1   s2   s3    ...
value: x0d  x1d  x2d  x3d    ...
```

The word **score** is used deliberately: K-Means scores are assignment distances up to an irrelevant sample-only constant, while GMM scores are weighted log probabilities.

### Static-dimensional samples

The static-dimensional path stores samples as:

```c++
eve::algo::soa_vector<kumi::tuple<float, ..., float>>
```

A SIMD load returns a Kumi tuple whose fields are `wide_f`s. For a 3-dimensional dataset, a loaded sample block looks conceptually like:

```c++
(
  [ x0 x1 x2 x3 ... ],
  [ y0 y1 y2 y3 ... ],
  [ z0 z1 z2 z3 ... ]
)
```

Dimensions are compile-time tuple fields, which allows the compiler to generate very efficient per-dimension code.

### Dynamic-dimensional samples

The dynamic-dimensional path stores samples as dimension-major columns: `samples[d][n]`, with a padded stride.

Conceptually:

```
dimension 0 -> [ d0(s0) d0(s1) d0(s2) d0(s3) ... ]
dimension 1 -> [ d1(s0) d1(s1) d1(s2) d1(s3) ... ]
dimension 2 -> [ d2(s0) d2(s1) d2(s2) d2(s3) ... ]
...
```

This keeps each dimension contiguous in memory, allowing a kernel to load `samples[d][n : n + SIMD_WIDTH]` as a single SIMD vector while streaming over dimensions.

### Centroids and means

Centroids and GMM means are stored per cluster rather than per SIMD lane.

A kernel therefore combines:

```
sample SIMD vector:
[ s0  s1  s2  s3 ... ]

cluster value:
c

broadcast(c):
[ c   c   c   c  ... ]
```

or, in the dynamic assignment backends, several cluster values packed into a layout optimized for the inner loop.

The overall pattern is therefore:

```
SIMD lanes  -> different samples
dimensions  -> streamed or tuple fields
clusters    -> scanned, tiled, or tile-packed
```

Most of the kernel design choices described later are different ways of exploiting this structure while maximizing data reuse and minimizing register pressure.

## 🏛️ Static-D Kumi backends

The static-D kernels all use the same basic shape:

1. load a SIMD batch of Kumi samples;
2. loop over clusters or candidates;
3. compute one SIMD score vector;
4. update SIMD accumulators, best scores, or reductions lane-wise.

### K-Means assignment

The static-D K-Means assignment backend compares every SIMD sample batch against every centroid.

For each centroid, it computes a SIMD score with one FMA chain over the Kumi fields. The current best score and best cluster index are kept as SIMD vectors. After all centroids have been scanned, the best index vector is stored to the assignment array.

This is a simple and direct shape: samples are vectorized, dimensions are unrolled by the compile-time tuple, and centroids are scanned sequentially.

### Static GMM scoring

The score is a weighted log probability instead of a K-Means assignment score.

The spherical covariance model keeps one variance/precision value per cluster. Its sample cache only needs the squared norm $||x||²$, and its second-order accumulator is one weighted norm sum per cluster. This is the lightest GMM covariance path: scoring and accumulation scale as $\mathcal{O}(KD)$ per SIMD sample batch, with very little per-cluster accumulator state.

The diagonal covariance model keeps one variance/precision value per cluster and dimension. Its sample cache stores the per-dimension squares $x_d²$, and its second-order accumulator stores one weighted square sum per cluster and dimension. It has the same $\mathcal{O}(KD)$ scoring and accumulation shape as the spherical model, but with more coefficient data and more accumulator pressure.

The full covariance model precomputes per-component constants, linear terms, and lower-triangular quadratic terms. The SIMD sample cache stores lower-triangular $x_i * x_j$ products, and the accumulator stores lower-triangular weighted raw
second moments. This keeps the generic static-D EM interface but increases cache and register pressure as $D²$.

After scoring, responsibilities and sufficient statistics are accumulated as SIMD vectors, then reduced later into scalar parameters.

### Greedy K-Means++

Its distance kernel computes squared distances from a SIMD sample batch to a candidate centroid. That is used in two places:

* updating the permanent nearest-centroid distance array;
* evaluating the total cost of a trial candidate.

## 🌊 Dynamic-D K-Means assignment kernels

The dynamic-D assignment kernels are more specialized because dimensions are not tuple fields. They stream dimensions from `samples[d][n]` and use an assignment-specific centroid pack.

The motivation is register pressure in the static-D path: loading one SIMD sample batch materializes one SIMD register per dimension. As `D` grows, the loaded sample tuple itself consumes more registers, before accounting for score accumulators, constants, temporaries, masks, and best-score state. Past some point, the compiler may have to spill.

The streamed dynamic-D shape avoids keeping the whole sample tuple live:

```c++
for d in D:
    x = samples[d][n : n + SIMD_WIDTH]
    update several centroid scores using x
```

At any point, the kernel mostly needs the currently loaded sample-dimension vector or vectors, plus the score accumulators it deliberately chooses to keep live. The freed registers can then be spent on keeping several centroid scores and/or several sample vectors live to improve reuse.

Both dynamic kernels precompute centroid norm constants and store centroid coefficients in a layout designed for the inner loop. The goal is to reuse each loaded sample dimension across several centroid scores before moving to the next dimension.

### Centroid-tiled kernel

The centroid-tiled kernel stores centroid coefficients dimension-major: `centroid_pack[d][k]`

For one SIMD sample block, it keeps several centroid score vectors live at the same time. For each dimension, it loads one SIMD sample vector and applies it to all currently active centroid scores.

`K_TILE` is the compile-time centroid tile width. Increasing `K_TILE` means the kernel updates more centroid scores for each loaded sample dimension, improving sample-load reuse and reducing loop overhead. The cost is that each extra centroid score is another live SIMD accumulator.

In the centroid-tiled backend, `centroid_tiles_at_once()` is effectively a multiplier on `K_TILE`:

```c++
total live centroid scores =
    K_TILE * centroid_tiles_at_once<K_TILE>()
```

So if `K_TILE = 4` and `centroid_tiles_at_once()` returns `3`, the generated grouped kernel keeps 12 centroid score vectors live.

The multiplier is chosen automatically from the available SIMD register count. The backend estimates how many centroid tile accumulators can be kept live without exhausting registers, and uses that to decide how many tiles to group together. This improves reuse by applying each loaded sample dimension to several centroid tiles before moving to the next dimension.

This backend is mainly a tiled dot-product scanner: one sample SIMD block, several centroid accumulators, dimensions streamed in the outer inner loop.

### Micro-GEMM kernel

The micro-GEMM kernel packs centroids by tile: `centroid_pack[tile][d][k_in_tile]`

It processes `N_VECTORS` SIMD sample vectors against `K_TILE` centroid columns. Conceptually, this is a small matrix multiplication between a block of samples and a block of centroids, but the score matrix is never materialized:

```text
N_VECTORS sample vectors
against
K_TILE centroid columns
```

For each dimension, the kernel loads `N_VECTORS` SIMD sample vectors and scans the centroid columns in the tile. Each loaded sample vector is reused across the centroid columns in the tile, while each centroid coefficient is reused across the `N_VECTORS` sample vectors.

Therefore, `K_TILE` increases sample-load reuse, and `N_VECTORS` increases centroid-coefficient reuse. Both also expose more independent work, but both increase register pressure because the live score count is roughly:

```c++
N_VECTORS * K_TILE
```

plus the currently loaded sample-dimension vectors. If either knob is too large, the kernel can recreate the same register-pressure problem the dynamic path was trying to avoid.

### Memory access in large dimensions

The samples are dimension-major, so a kernel that streams every dimension for a few sample vectors reads `D` arrays at once. When `D` is large and the samples are outside the cache, these reads are slow. Above `D = 32`, the micro-GEMM and K-Means++ kernels read a longer run of each array, by the two traversals of [`traversal.hpp`](../cpp/include/k_means/dynamic_d/traversal.hpp):

- Micro-GEMM copies blocks of 256 samples into a buffer where the `N_VECTORS` sample vectors of a group are contiguous. Every centroid tile then reads this buffer, so the cost of the copy decreases as `K` grows.
- K-Means++ works on blocks of 512 samples. It adds 16 dimensions to the partial distances of the whole block before it reads the next 16 dimensions. It has few candidates per sample, so a copy would cost more than these partial distances.

The layout of the samples does not change, and the register kernels are the same in every dimension. The block sizes were chosen on an Intel i7-9700K with AVX2. The centroid-tiled, GMM, and `std::simd` kernels do not use these traversals.

### Auto Lloyd dispatch

The `lloyd_auto` C++ case dispatches between the static-D Lloyd implementation and the dynamic-D micro-GEMM implementation.  The dispatch rule is based on benchmark performance over a relatively dense `(K, N, D)` grid measured on one development machine:

```text
use dynamic-D micro-GEMM when D >= threshold(K, N)
otherwise use static-D
```

The threshold model is small and lives next to the dispatch policy in [`./cpp/include/k_means/lloyd_dispatch.hpp`](.././cpp/include/k_means/lloyd_dispatch.hpp), not inside either kernel backend.  This keeps both implementations available as independent baselines while making the auto case the production-style choice.

When the auto case selects dynamic-D micro-GEMM, it keeps `K_TILE` unchanged and chooses `N_VECTORS` from the available SIMD register count: `1` for 8 registers, `2` for 16 registers, and `4` for 32 registers.

Because the fitted threshold currently comes from a single machine, it should be treated as an empirical dispatch heuristic rather than a portable performance law.  Future benchmark sweeps across multiple machines can either retune the constants toward a machine-independent middle ground, or add architecture-specific threshold constants if different CPU families show materially different scaling behavior.


## 🌊 Dynamic-D GMM micro-GEMM kernel

The dynamic-D GMM backend follows the same streamed sample layout as dynamic Lloyd, but the GMM E-step has an extra constraint: it needs every component score for each sample block so it can compute log-sum-exp normalization and responsibilities. Lloyd can keep only the best centroid; GMM cannot.

The spherical and diagonal dynamic-D GMM policies therefore use a block-local score scratch rather than a global `N × K` responsibility matrix:

```text
for N_VECTORS SIMD sample vectors:
    score all K components into local score_scratch
    compute max score and denominator with log-sum-exp
    convert scores to responsibilities
    immediately accumulate Nk, sum_x, and covariance statistics
```

The coefficient layout is tile-major, matching the Lloyd micro-GEMM idea:

```text
packed[tile][dimension][component_in_tile]
```

For spherical covariance, the packed coefficient is `precision[k] * mean[k,d]`, and the sample block also caches `||x||²`. For diagonal covariance, two packed coefficient arrays are used:

```text
linear[k,d]    = mean[k,d] * precision[k,d]
quadratic[k,d] = -0.5 * precision[k,d]
```

This keeps the important reuse pattern from dynamic Lloyd: each loaded sample dimension is reused across `K_TILE` components, and each packed coefficient is reused across `N_VECTORS` SIMD sample vectors. The extra GMM cost is the block-local score scratch, the exponential/log normalization, and the responsibility-weighted sufficient-statistic accumulation.

## 🌲 Static-D and dynamic-D HDBSCAN

Only the distance HDBSCAN stage depends on the sample  representation. The static-D distance kernel loads a compile-time Kumi sample tuple, while the dynamic-D kernel streams dimension-major `double` columns:

```text
for each reference sample:
    for each SIMD sample packet:
        squared_distance = 0
        for d in D:
            squared_distance += (samples[d][packet] - samples[d][reference])²
```

## ⚖️ Kernel comparison

| Kernel family | SIMD lanes mean | Cluster loop shape | Reuse strategy | Main tunables |
| ------------- | --------------- | ------------------ | -------------- | ------------- |
| [Static-D K-Means](../cpp/include/k_means/static_d/backend.hpp) | samples | scan all centroids | tuple fields are compile-time dimensions | None |
| [Static-D GMM](../cpp/include/gmm/static_d/em.hpp) | samples | scan all components | precomputed score constants / terms | covariance type |
| [Static-D K-Means++](../cpp/include/k_means/static_d/greedy_pp.hpp) | samples | scan one local-trial candidate at a time | tuple fields are compile-time dimensions; reuse current min-distance array | `num_local_trials` |
| [Dynamic-D K-Means++](../cpp/include/k_means/dynamic_d/greedy_pp.hpp) | samples | scan local-trial candidate tiles | reuse sample dimension loads across `LOCAL_TRIAL_TILE`; reuse candidates across `N_VECTORS` sample vectors | `N_VECTORS`, `LOCAL_TRIAL_TILE`, `num_local_trials` |
| [Dynamic centroid-tiled](../cpp/include/k_means/dynamic_d/assignment_centroid_tiled.hpp) | samples | scan grouped centroid tiles | reuse one sample dimension across several centroid scores | `K_TILE` |
| [Dynamic micro-GEMM](../cpp/include/k_means/dynamic_d/assignment_micro_gemm.hpp) | samples | scan centroid tiles | reuse sample vectors across `K_TILE`; reuse coefficients across `N_VECTORS` | `N_VECTORS`, `K_TILE` |
| [Dynamic-D GMM micro-GEMM](../cpp/include/gmm/dynamic_d/em.hpp) | samples | scan component tiles | same micro-GEMM reuse, plus block-local score scratch for log-sum-exp and fused sufficient statistics | `GMM_N_GROUP`, `GMM_K_TILE`, covariance type |
| [Static-D HDBSCAN distance](../cpp/include/hdbscan/static_d/distance.hpp) | samples | one reference row at a time | compile-time tuple fields | None |
| [Dynamic-D HDBSCAN distance](../cpp/include/hdbscan/dynamic_d/distance.hpp) | samples | one reference row at a time | streamed runtime dimensions with constant SIMD accumulator pressure | None |
