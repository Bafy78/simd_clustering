# 🚀 Run and reproduce

This document is the operational guide for reproducing the benchmark artifacts. All commands below assume they are run from the repository root.

## 🧰 1. Install system prerequisites

The C++ compile command is defined in [`python/benchmark_pipeline/cpp_cases.py`](../python/benchmark_pipeline/cpp_cases.py). By default it expects:

- a C++20 compiler named `g++-14` on `PATH`;
- an x86-64-like target where `-march=native` is appropriate;
- [EVE](https://github.com/jfalcou/eve) headers at `../eve/include`, relative to the repository root;
- [nanobench](https://github.com/martinus/nanobench) headers at `../nanobench/src/include`, relative to the repository root.

A typical workspace layout is:

```text
workspace/
├── clustering/
├── eve/
│   └── include/
└── nanobench/
    └── src/
        └── include/
```

The code compiles against EVE at commit `748f7dca94dd22efb083fc5a64449bf4b4c29336`. Its API and its code generation change between revisions, and the timings change with them. These commands clone EVE at that commit next to the repository:

```bash
git clone https://github.com/jfalcou/eve ../eve
git -C ../eve checkout 748f7dca94dd22efb083fc5a64449bf4b4c29336
```

Three environment variables change the compile command:

- `CXX` is the compiler, `g++-14` by default.
- `CXX_MARCH` is the value of `-march`, `native` by default.
- `CXXFLAGS` is a list of flags added to the command.

On an AVX-512 machine, EVE uses 32-byte registers unless `CXXFLAGS` has `-DEVE_AVX512_ENABLE_ZMM`, which selects the 64-byte ones. If the headers are in other directories, update the include paths in `cpp_compile_command()`.

Optional dependencies are only needed for the forensic scripts described in [Profiling and forensic tools](architecture_and_artifacts.md#profiling-and-forensic-tools):

- `valgrind` and `callgrind_annotate` for Callgrind profiling;
- `kcachegrind` if you want to inspect raw Callgrind files interactively;
- `rg` / ripgrep for spill detection.

## 🐍 2. Create the Python environment

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The requirements file covers the Python benchmark runners, dataset generation, postprocessing, reporting helpers, and notebook dependencies.

## 📝 3. Review or adjust the benchmark configuration

The sweep is controlled by `default_config()` in [`python/benchmark_pipeline/config.py`](../python/benchmark_pipeline/config.py).

Synthetic sweeps are specified by `test_Ds`, `test_Ns`, and `test_Ks`; configured real-dataset cases live in `real_datasets` with explicit dataset keys, shapes, and source metadata.

Use `exclusion_rules` when a D/N/K point should not be run for one or more phases or stages. Each rule is a `BenchmarkExclusionRule` with a user-facing `reason`; `phase_keys` and `stage_keys` can narrow the skip. The orchestrator writes the resolved skips to `datasets/benchmark_exclusions.json`, and postprocessing carries those messages into `benchmark_summary.json`.

Cachegrind is controlled by `run_cachegrind`, `cachegrind_I1`, `cachegrind_D1`, `cachegrind_LL`, and `cachegrind_exclusion_rules`. Cachegrind-specific exclusions skip only profiling runs; they do not remove the normal timing tasks.

The runner executes the phases described in [Main supported algorithmic phases](architecture_and_artifacts.md#main-supported-algorithmic-phases). For the methodology behind the generated inputs, measured regions, repetition model, exclusions, and speedup intervals, see the [Benchmark methodology](benchmark_methodology.md).

## 🚀 4. Run the benchmark sweep

```bash
python python/benchmark_orchestrator.py
```

The orchestrator prepares the datasets directory, compiles each pure dynamic C++ case once, compiles static-D cases for each configured dimension, then executes the configured task graph for each configured dataset/`(D, N, K)` case. When `run_cachegrind` is enabled, it also compiles the Callgrind entry points for each needed C++ case/dimension and runs one Cachegrind pass for each non-excluded `dataset/D/N/K × phase × stage × C++ case × parameterization` target.

Raw timing and metrics files are written under `datasets/`. Temporary binary input files are created during each configuration run and removed by the normal orchestrator. Running the orchestrator deletes the existing datasets directory before starting.

### Campaign of the ICCS paper

[`python/iccs_campaign.py`](../python/iccs_campaign.py) runs K-Means and K-Means++ alone, with the two EVE versions, the regular C++ versions, and scikit-learn. It sets the compiler and the flags, and it refuses to run on uncommitted code.

```bash
taskset -c 2 python python/iccs_campaign.py run main
python python/postprocess_benchmarks.py \
  --data-dir datasets_iccs_main \
  --output datasets_iccs_main/benchmark_summary.json
python python/iccs_campaign.py check datasets_iccs_main/benchmark_summary.json
```

The regular versions contain no SIMD type, and they differ by their loops:

- `lloyd_scalar` and `pp_scalar` run over the coordinates in their innermost loop. This loop is a sum of `float`, which g++ does not reorder, so it stays scalar.
- `lloyd_interchanged` and `pp_interchanged` run over a block of 256 samples in their innermost loop, which g++ vectorizes.
- `lloyd_tiled` scores a group of samples against 5 centroids at a time, with the tile, the group, and the memory traversal of `lloyd_dynamic`. Its centering and its final inertia are also loops that g++ vectorizes, whereas the two other Lloyd versions leave them scalar. The difference with `lloyd_dynamic` is therefore the one between SIMD types and the vectorizer.
- `pp_tiled` computes the distances of a group of samples to 5 trial candidates at a time, with the tile, the group, and the memory traversal of `pp_dynamic`.

Its output directory is kept between two runs, so the same command resumes an interrupted campaign. The directory records the code, the compiler, and the state of the machine in `campaign.json`, and a campaign whose code or flags have changed cannot be resumed.

Three shorter runs complete it:

- `run avx2` compiles Lloyd for AVX2, without `lloyd_scalar`.
- `run repeat` times a few configurations again to measure the drift of the machine.
- `run remainder` times 25 and 27 centroids at N = 100000. `lloyd_dynamic` and `lloyd_tiled` process their centroids 5 at a time, so 27 leaves two of them. `check` then prints the ratio of the times per centroid and iteration. Compare it with the ratio of the other Lloyd versions, which have no such tile: the number of iterations can differ between the two values of K, and this changes the ratio of every version.

## 🧹 5. Postprocess benchmark outputs

The postprocessor defaults to reading `./datasets` and writing `./datasets/benchmark_summary.json`, so the normal command is:

```bash
python python/postprocess_benchmarks.py
```

Override the paths only when using non-default locations:

```bash
python python/postprocess_benchmarks.py \
  --data-dir path/to/datasets \
  --output path/to/benchmark_summary.json
```

Bootstrap and confidence-interval parameters can also be overridden when needed:

```bash
python python/postprocess_benchmarks.py \
  --bootstrap-iterations 1000 \
  --ci-level 0.95 \
  --bootstrap-seed 12345
```

The summary-generation and parity responsibilities are described in [Postprocessing and summary output](scikit_parity_and_validation.md#postprocessing-and-summary-output). The resulting `benchmark_summary.json` is the canonical input for reporting.

## 🔗 6. Optional: concatenate benchmark summaries

When a benchmark sweep stops partway through, either intentionally or because the pipeline failed, you can still combine a previous summary with the newly postprocessed partial summary. This is useful when you want the notebook and reporting helpers to see one `benchmark_summary.json` and therefore draw the full set of available results in single graphs.

```bash
python python/concatenate_benchmark_summaries.py \
  --low-priority datasets/benchmark_summary.previous.json \
  --high-priority datasets/benchmark_summary.partial.json \
  --output datasets/benchmark_summary.json
```

The merge preserves non-overlapping data and only replaces exact duplicate `configuration × phase × stage × variant × parameterization` entries with the high-priority file. Schema-version differences are reported as warnings, but the tool still attempts a best-effort merge because older summaries may simply be missing newer fields.

## 📓 7. Open the notebook report

```bash
jupyter notebook benchmark_analysis.ipynb
```

The notebook expects to be launched from the repository root and reads `datasets/benchmark_summary.json` through the reporting helpers. To use a different postprocessed artifact, change the benchmark summary JSON path in the first cell.

## 🔬 8. Optional forensic tools

These tools are useful for ad-hoc runs outside the full configured sweep. Their purpose is summarized in [Profiling and forensic tools](architecture_and_artifacts.md#profiling-and-forensic-tools).

### Cachegrind

### Callgrind

```bash
python python/callgrind_alg.py \
  --cpp-case lloyd_static \
  --D 3 \
  --N 15000 \
  --K 10
```

Outputs are written to `callgrind_results/`.

The cache model can be misleading if Valgrind guesses it incorrectly, especially from a VM or WSL. Prefer passing the real cache model explicitly:

```bash
  --I1 32768,8,64 \
  --D1 32768,8,64 \
  --LL 16777216,16,64
```

Callgrind defaults to `-march=x86-64-v3` (AVX-2), instead of using `-march=native` by default like the rest, as valgrind in general doesn't support AVX512. You can change that in [`python/benchmark_pipeline/cpp_cases.py`](../python/benchmark_pipeline/cpp_cases.py).

### Spill detector

```bash
python python/spill_detector.py
```

Outputs are written to `spill_detector_results/`.

### Diagonal GMM parity explainer

```bash
python python/explain_gmm_diag_scikit_parity.py --force
```

Outputs are written to `diagnostics_results/`

### Order sensitivity of scikit-learn Lloyd

```bash
python python/lloyd_order_sensitivity.py deliverables/latest_results/lloyd_order_sensitivity.csv --processes 3
```

The run takes about 90 minutes on an Intel i7-9700K and up to 10 GB of memory. An interrupted run resumes from the configurations already in the CSV file. See [Sensitivity of scikit-learn to the order of the samples](scikit_parity_and_validation.md#sensitivity-of-scikit-learn-to-the-order-of-the-samples).

## 🚑 Troubleshooting

### `g++-14: command not found`

Install GCC 14, or set `CXX` to the name of another compiler.

### Missing EVE or nanobench headers

Place EVE and nanobench in the expected sibling directories or update the include paths in `cpp_compile_command()`.


### Postprocessing produces no parity records

Postprocessing computes stage parity only for configurations that have the required C++ and Python metrics files. See [Validation layers](scikit_parity_and_validation.md#validation-layers) and [How to interpret failures](scikit_parity_and_validation.md#how-to-interpret-failures) before treating a missing or failed parity record as a timing result.

### Timings are unstable across runs or machines

The reproducibility limits are methodological rather than operational. See [Interpretation limits](benchmark_methodology.md#interpretation-limits) for the intended interpretation of timing differences.
