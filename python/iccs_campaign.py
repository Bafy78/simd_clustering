"""Run and check the timing campaign of the ICCS paper, K-Means and K-Means++ alone.

Usage: python python/iccs_campaign.py run {main,avx2,repeat,remainder} [--smoke]
       python python/iccs_campaign.py check SUMMARY.json [--against OTHER.json]

  main       both EVE versions, the regular versions, and scikit-learn over the sweep of the paper
  avx2       Lloyd compiled for AVX2, without the regular version in its original loop order
  repeat     a few configurations of main, to run after it and compare with it
  remainder  the versions of main with 25 centroids, then 27, which is no multiple of the tile of 5

Each run has its own datasets_iccs_<run> directory. A run that is interrupted resumes from the
configurations already measured, as long as the code, EVE, and the compile commands are the same.
"""

import argparse
import fcntl
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
from collections import Counter
from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from typing import Any

from benchmark_orchestrator import (
    _iter_config_cases,
    cpp_cases_for_dimension,
    write_benchmark_exclusion_manifest,
)
from benchmark_pipeline.config import BenchmarkConfig, default_config
from benchmark_pipeline.cpp_cases import cpp_compile_command, get_cpp_case
from benchmark_pipeline.paths import REPO_ROOT
from benchmark_pipeline.runner import compile_cpp_binaries, execute_pipeline
from benchmark_pipeline.tasks import BenchmarkCase

EVE_REVISION = "748f7dca94dd22efb083fc5a64449bf4b4c29336"
MIN_SAMPLES = 4_096
LONG_FIT_SAMPLES = 800_000
CENSUS = "USCensus1990"

BUILD_ENVIRONMENT = {
    "main": {"CXX": "g++-15", "CXXFLAGS": "-DEVE_AVX512_ENABLE_ZMM"},
    "avx2": {"CXX": "g++-15", "CXX_MARCH": "x86-64-v3", "CXXFLAGS": "-mtune=znver5"},
}
BUILD_ENVIRONMENT["repeat"] = BUILD_ENVIRONMENT["main"]
BUILD_ENVIRONMENT["remainder"] = BUILD_ENVIRONMENT["main"]


def campaign_config(run: str, smoke: bool) -> BenchmarkConfig:
    """The sweep of a run, without the regular version in its original loop order."""
    default = default_config()
    options = replace(
        default.pipeline,
        cpp_soa_cases=("soa_static", "soa_dynamic"),
        cpp_pp_cases=("pp_static", "pp_dynamic", "pp_interchanged", "pp_tiled"),
        cpp_lloyd_cases=("lloyd_static", "lloyd_dynamic", "lloyd_interchanged", "lloyd_tiled"),
        cpp_gmm_cases=(), run_python_gmm=False,
        cpp_hdbscan_cases=(), run_python_hdbscan=False,
        run_cachegrind=False,
    )
    config = replace(
        default,
        test_Ns=[N for N in default.test_Ns if N >= MIN_SAMPLES],
        real_datasets=tuple(d for d in default.real_datasets if d.key == CENSUS),
        pipeline=options,
        datasets_dir=str(REPO_ROOT / f"datasets_iccs_{run}{'_smoke' if smoke else ''}"),
    )

    if run == "avx2":
        config = replace(
            config, test_Ns=[100_000, 300_000], real_datasets=(),
            pipeline=replace(options, cpp_soa_cases=(), cpp_pp_cases=(), run_python_pp=False))
    elif run == "repeat":
        config = replace(config, test_Ds=[3, 12, 90], test_Ns=[100_000, 2_000_000], test_Ks=[25],
                         real_datasets=())
    elif run == "remainder":
        config = replace(config, test_Ns=[100_000], test_Ks=[25, 27], real_datasets=())

    if smoke:
        config = replace(
            config, test_Ds=[3, 30], test_Ns=[min(config.test_Ns)], test_Ks=[10],
            real_datasets=(),
            pipeline=replace(config.pipeline, timing_processes=2, timing_values=2,
                             timing_min_time=0.01))
    return config


def regular_config(config: BenchmarkConfig, case: BenchmarkCase) -> BenchmarkConfig:
    """The original loop order on one configuration, with fewer timings when a fit is long."""
    options = replace(
        config.pipeline, cpp_soa_cases=(), cpp_pp_cases=("pp_scalar",),
        cpp_lloyd_cases=("lloyd_scalar",), run_python_pp=False, run_python_lloyd=False)
    if case.N >= LONG_FIT_SAMPLES:
        options = replace(options, timing_processes=4, timing_values=2)
    return replace(config, pipeline=options)


def output(*command: str, cwd: Path = REPO_ROOT) -> str:
    result = subprocess.run(command, capture_output=True, text=True, cwd=cwd)
    return result.stdout.strip() if result.returncode == 0 else ""


def read(path: str) -> str:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return ""


def source_hash(*roots: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(p for root in roots for p in root.rglob("*")
                       if p.suffix in {".hpp", ".cpp", ".h", ".py"}):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def identity(run: str) -> dict[str, Any]:
    """What has to stay the same for two sessions to belong to one run."""
    workspace = REPO_ROOT.parent
    return {
        "host": platform.node(),
        "revision": output("git", "rev-parse", "HEAD"),
        "sources": source_hash(REPO_ROOT / "cpp", REPO_ROOT / "python"),
        "eve_revision": output("git", "rev-parse", "HEAD", cwd=workspace / "eve"),
        "eve_sources": source_hash(workspace / "eve" / "include"),
        "nanobench_sources": source_hash(workspace / "nanobench" / "src" / "include"),
        "compiler": output(os.environ["CXX"], "--version"),
        "command": cpp_compile_command(D=3, cpp_case="lloyd_static", mode="nanobench"),
        "packages": output(sys.executable, "-m", "pip", "freeze").splitlines(),
        "run": run,
    }


def machine() -> dict[str, Any]:
    """The state of the machine at the start of a session."""
    cpu = min(os.sched_getaffinity(0))
    frequency = f"/sys/devices/system/cpu/cpu{cpu}/cpufreq"
    return {
        "date": output("date", "--iso-8601=seconds"),
        "kernel": platform.release(),
        "cpu": output("lscpu"),
        "affinity": sorted(os.sched_getaffinity(0)),
        "smt": read("/sys/devices/system/cpu/smt/active"),
        "governor": read(f"{frequency}/scaling_governor"),
        "driver": read(f"{frequency}/scaling_driver"),
        "maximum_frequency": read(f"{frequency}/scaling_max_freq"),
        "boost": read("/sys/devices/system/cpu/cpufreq/boost"),
        "memory": output("free", "-h"),
        "load": os.getloadavg(),
    }


def open_session(run: str, datasets_dir: Path) -> None:
    """Record the session, and refuse to mix two builds in one directory."""
    path = datasets_dir / "campaign.json"
    current = identity(run)
    record = json.loads(path.read_text()) if path.exists() else {**current, "sessions": []}
    changed = [key for key in current if record.get(key) != current[key]]
    if changed:
        sys.exit(f"{datasets_dir} was started with a different value of: {', '.join(changed)}. "
                 "Move it away to start the run again.")
    record["sessions"].append(machine())
    path.write_text(json.dumps(record, indent=2) + "\n")


def require_clean_build() -> None:
    if output("git", "status", "--porcelain", "--", "cpp", "python"):
        sys.exit("cpp/ or python/ has uncommitted changes, and the run could not name its code.")
    if output("git", "rev-parse", "HEAD", cwd=REPO_ROOT.parent / "eve") != EVE_REVISION:
        sys.exit(f"../eve is not at {EVE_REVISION}.")


def remove_partial_results(case: BenchmarkCase, group: str, datasets_dir: Path) -> None:
    """pyperf refuses to overwrite the file that an interrupted configuration leaves."""
    for path in datasets_dir.glob(f"*_{case.case_id}.json"):
        if ("_scalar_" in path.name) == (group == "regular"):
            path.unlink()


def compile_cases(D: int | None, cpp_cases: Iterable[str], datasets_dir: Path) -> None:
    compile_cpp_binaries(
        D, (c for c in cpp_cases if get_cpp_case(c).is_runtime_dimensional == (D is None)),
        datasets_dir=datasets_dir)


def run_campaign(run: str, smoke: bool) -> None:
    for name, value in BUILD_ENVIRONMENT[run].items():
        os.environ.setdefault(name, value)
    if not smoke:
        require_clean_build()

    config = campaign_config(run, smoke)
    datasets_dir = Path(config.datasets_dir)
    done_dir = datasets_dir / "done"
    done_dir.mkdir(parents=True, exist_ok=True)
    lock = (datasets_dir / "lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(f"Another process is running in {datasets_dir}.")
    open_session(run, datasets_dir)
    write_benchmark_exclusion_manifest(config, datasets_dir)

    cases = list(_iter_config_cases(config))
    groups = [("main", lambda case: config)]
    if run != "avx2":
        groups.append(("regular", lambda case: regular_config(config, case)))
    pending = [(case, group, select(case)) for case in cases for group, select in groups
               if not (done_dir / f"{group}_{case.case_id}").exists()]

    def targets(D: int) -> set[str]:
        return {name for case, _, c in pending if case.D == D
                for name in cpp_cases_for_dimension(c, D, [case])}

    dimensions = sorted({case.D for case, _, _ in pending})
    compile_cases(None, {name for D in dimensions for name in targets(D)}, datasets_dir)

    finished = len(cases) * len(groups) - len(pending)
    for D in dimensions:
        compile_cases(D, targets(D), datasets_dir)
        for case, group, selected in pending:
            if case.D != D:
                continue
            remove_partial_results(case, group, datasets_dir)
            execute_pipeline(case, selected.pipeline, datasets_dir=datasets_dir,
                             exclusion_rules=config.exclusion_rules)
            (done_dir / f"{group}_{case.case_id}").touch()
            finished += 1
            print(f"=== {finished}/{len(cases) * len(groups)} ===", flush=True)


def records(path: Path) -> list[dict[str, Any]]:
    """One record per configuration, phase, and version, scikit-learn included."""
    rows = []
    for config in json.loads(path.read_text())["configs"]:
        for phase in config["phases"].values():
            if phase["phase_key"] not in {"lloyd", "pp"}:
                continue
            for variant in phase["stages"]["Full"]["variants"].values():
                block = variant["parameterizations"]["Default"]
                reference = block.get("comparisons", {}).get("reference", {})
                timings = {variant["variant_key"]: block["languages"]["C++"]}
                if reference:
                    timings["reference"] = reference["timing"]
                for version, timing in timings.items():
                    rows.append({
                        "case": (config["dataset"], config["dimensions"], config["samples"],
                                 config["clusters"]),
                        "phase": phase["phase_key"],
                        "version": version,
                        "time": timing["time_s"]["median"],
                        "iterations": timing["algorithm_iterations"],
                        "timings": (timing["timing_process_count"], timing["timing_value_count"]),
                        "parity": (reference.get("parity") or {}).get("status")
                        if version != "reference" else None,
                    })
    return rows


def check(summary: Path, against: Path | None) -> None:
    artifacts = json.loads(summary.read_text())["compile_artifacts"]["records"]
    builds = {(a["compiler_version"].splitlines()[0], a["architecture"],
               " ".join(f for f in a["compile_command"] if f.startswith(("-O", "-m", "-DNDEBUG",
                                                                          "-DEVE"))))
              for a in artifacts}
    print("Builds, one expected:", *sorted(builds), sep="\n  ")

    rows = records(summary)
    versions = sorted({(r["phase"], r["version"]) for r in rows})
    print("\nConfigurations, (processes, values), and parity by version:")
    for phase, version in versions:
        kept = {r["case"]: r for r in rows if (r["phase"], r["version"]) == (phase, version)}
        timings = Counter(r["timings"] for r in kept.values())
        parity = Counter(r["parity"] for r in kept.values() if r["parity"])
        print(f"  {phase:6} {version:12} {len(kept):4}  {dict(timings)}  {dict(parity)}")

    fits = {(r["case"], r["version"]): r["iterations"] for r in rows if r["phase"] == "lloyd"}
    tails = [(case, n, fits.get((case, "reference"))) for (case, version), n in fits.items()
             if version == "static" and case[2] == 15_000]
    print(f"\nStatic-D Lloyd at N = 15000: {sum(n == m for _, n, m in tails)} of {len(tails)} "
          "with the iteration count of scikit-learn")

    centroid_times = {(r["case"], r["phase"], r["version"]):
                      r["time"] / r["iterations"] / r["case"][3] for r in rows}
    remainders: dict[tuple[str, str], list[float]] = {}
    for ((dataset, D, N, K), *version), time in centroid_times.items():
        whole = centroid_times.get(((dataset, D, N, 25), *version))
        if K == 27 and whole:
            remainders.setdefault(tuple(version), []).append(time / whole)
    if remainders:
        print("\nTime per centroid and iteration, K = 27 over K = 25, median [minimum, maximum]:")
        for (phase, version), values in sorted(remainders.items()):
            print(f"  {phase:6} {version:12} {statistics.median(values):.3f} "
                  f"[{min(values):.3f}, {max(values):.3f}]")

    if against:
        other = {(r["case"], r["phase"], r["version"]): r for r in records(against)}
        print(f"\nTime per iteration over that of {against.name}, median [minimum, maximum]:")
        for phase, version in versions:
            ratios = []
            for r in rows:
                old = other.get((r["case"], phase, version))
                if old and (r["phase"], r["version"]) == (phase, version):
                    ratios.append(r["time"] / r["iterations"] * old["iterations"] / old["time"])
            if ratios:
                print(f"  {phase:6} {version:12} {statistics.median(ratios):.3f} "
                      f"[{min(ratios):.3f}, {max(ratios):.3f}]")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("run", choices=BUILD_ENVIRONMENT)
    run.add_argument("--smoke", action="store_true",
                     help="two small configurations with two timings, uncommitted code accepted")
    checks = commands.add_parser("check")
    checks.add_argument("summary", type=Path)
    checks.add_argument("--against", type=Path)
    args = parser.parse_args()

    if args.command == "run":
        run_campaign(args.run, args.smoke)
    else:
        check(args.summary, args.against)


if __name__ == "__main__":
    main()
