import os
import shlex
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from benchmark_metadata import (
    FULL_STAGE_KEY,
    HDBSCAN_DISTANCE_STAGE_KEY,
    HDBSCAN_LINKAGE_STAGE_KEY,
    HDBSCAN_MST_STAGE_KEY,
    HDBSCAN_SELECT_STAGE_KEY,
)
from benchmark_pipeline.gmm_covariance import SUPPORTED_GMM_COVARIANCE_TYPES
from benchmark_pipeline.paths import BIN_DIR, repo_path


@dataclass(frozen=True)
class CppCase:
    name: str
    case_struct: str
    case_header: str
    needs_init: bool
    needs_metrics: bool
    needs_clusters_arg: bool
    phase_key: str
    variant_key: str
    display_name: str
    dimension_binding: Literal["compile_time", "runtime"] = "compile_time"
    stage_keys: tuple[str, ...] = (FULL_STAGE_KEY,)
    needs_gmm_init: bool = False
    needs_covariance_type_arg: bool = False
    supported_gmm_covariance_types: tuple[str, ...] = ()

    def supports_stage(self, stage_key: str) -> bool:
        return stage_key in self.stage_keys

    @property
    def is_runtime_dimensional(self) -> bool:
        return self.dimension_binding == "runtime"


CPP_CASES: dict[str, CppCase] = {
    "lloyd_static": CppCase(
        name="lloyd_static",
        case_struct="static_lloyd_case",
        case_header="cases/static_lloyd_case.hpp",
        needs_init=True,
        needs_metrics=True,
        needs_clusters_arg=True,
        phase_key="lloyd",
        variant_key="static",
        display_name="Lloyd static C++",
    ),
    "lloyd_dynamic": CppCase(
        name="lloyd_dynamic",
        case_struct="dynamic_lloyd_case",
        case_header="cases/dynamic_lloyd_case.hpp",
        needs_init=True,
        needs_metrics=True,
        needs_clusters_arg=True,
        phase_key="lloyd",
        variant_key="dynamic",
        display_name="Lloyd dynamic C++",
        dimension_binding="runtime",
    ),
    "lloyd_scalar": CppCase(
        name="lloyd_scalar",
        case_struct="scalar_lloyd_case",
        case_header="cases/scalar_lloyd_case.hpp",
        needs_init=True,
        needs_metrics=True,
        needs_clusters_arg=True,
        phase_key="lloyd",
        variant_key="scalar",
        display_name="Lloyd scalar C++",
        dimension_binding="runtime",
    ),
    "lloyd_interchanged": CppCase(
        name="lloyd_interchanged",
        case_struct="interchanged_lloyd_case",
        case_header="cases/interchanged_lloyd_case.hpp",
        needs_init=True,
        needs_metrics=True,
        needs_clusters_arg=True,
        phase_key="lloyd",
        variant_key="interchanged",
        display_name="Lloyd interchanged C++",
        dimension_binding="runtime",
    ),
    "lloyd_tiled": CppCase(
        name="lloyd_tiled",
        case_struct="tiled_lloyd_case",
        case_header="cases/tiled_lloyd_case.hpp",
        needs_init=True,
        needs_metrics=True,
        needs_clusters_arg=True,
        phase_key="lloyd",
        variant_key="tiled",
        display_name="Lloyd tiled C++",
        dimension_binding="runtime",
    ),
    "lloyd_stdsimd": CppCase(
        name="lloyd_stdsimd",
        case_struct="stdsimd_lloyd_case",
        case_header="cases/stdsimd_lloyd_case.hpp",
        needs_init=True,
        needs_metrics=True,
        needs_clusters_arg=True,
        phase_key="lloyd",
        variant_key="stdsimd",
        display_name="Lloyd std::simd C++",
        dimension_binding="runtime",
    ),
    "lloyd_stdsimdflat": CppCase(
        name="lloyd_stdsimdflat",
        case_struct="stdsimd_flat_lloyd_case",
        case_header="cases/stdsimd_flat_lloyd_case.hpp",
        needs_init=True,
        needs_metrics=True,
        needs_clusters_arg=True,
        phase_key="lloyd",
        variant_key="stdsimdflat",
        display_name="Lloyd std::simd flatten C++",
        dimension_binding="runtime",
    ),
    "lloyd_auto": CppCase(
        name="lloyd_auto",
        case_struct="auto_lloyd_case",
        case_header="cases/auto_lloyd_case.hpp",
        needs_init=True,
        needs_metrics=True,
        needs_clusters_arg=True,
        phase_key="lloyd",
        variant_key="auto",
        display_name="Lloyd auto C++",
    ),
    "gmm_static": CppCase(
        name="gmm_static",
        case_struct="static_gmm_case",
        case_header="cases/static_gmm_case.hpp",
        needs_init=False,
        needs_metrics=True,
        needs_clusters_arg=True,
        phase_key="gmm",
        variant_key="static",
        display_name="GMM static C++",
        needs_gmm_init=True,
        needs_covariance_type_arg=True,
        supported_gmm_covariance_types=SUPPORTED_GMM_COVARIANCE_TYPES,
    ),
    "gmm_dynamic": CppCase(
        name="gmm_dynamic",
        case_struct="dynamic_gmm_case",
        case_header="cases/dynamic_gmm_case.hpp",
        needs_init=False,
        needs_metrics=True,
        needs_clusters_arg=True,
        phase_key="gmm",
        variant_key="dynamic",
        display_name="GMM dynamic C++",
        dimension_binding="runtime",
        needs_gmm_init=True,
        needs_covariance_type_arg=True,
        supported_gmm_covariance_types=SUPPORTED_GMM_COVARIANCE_TYPES,
    ),
    "pp_static": CppCase(
        name="pp_static",
        case_struct="static_pp_case",
        case_header="cases/static_pp_case.hpp",
        needs_init=False,
        needs_metrics=False,
        needs_clusters_arg=True,
        phase_key="pp",
        variant_key="static",
        display_name="K-Means++ static C++",
    ),
    "pp_dynamic": CppCase(
        name="pp_dynamic",
        case_struct="dynamic_pp_case",
        case_header="cases/dynamic_pp_case.hpp",
        needs_init=False,
        needs_metrics=False,
        needs_clusters_arg=True,
        phase_key="pp",
        variant_key="dynamic",
        display_name="K-Means++ dynamic C++",
        dimension_binding="runtime",
    ),
    "pp_scalar": CppCase(
        name="pp_scalar",
        case_struct="scalar_pp_case",
        case_header="cases/scalar_pp_case.hpp",
        needs_init=False,
        needs_metrics=False,
        needs_clusters_arg=True,
        phase_key="pp",
        variant_key="scalar",
        display_name="K-Means++ scalar C++",
        dimension_binding="runtime",
    ),
    "pp_interchanged": CppCase(
        name="pp_interchanged",
        case_struct="interchanged_pp_case",
        case_header="cases/interchanged_pp_case.hpp",
        needs_init=False,
        needs_metrics=False,
        needs_clusters_arg=True,
        phase_key="pp",
        variant_key="interchanged",
        display_name="K-Means++ interchanged C++",
        dimension_binding="runtime",
    ),
    "pp_tiled": CppCase(
        name="pp_tiled",
        case_struct="tiled_pp_case",
        case_header="cases/tiled_pp_case.hpp",
        needs_init=False,
        needs_metrics=False,
        needs_clusters_arg=True,
        phase_key="pp",
        variant_key="tiled",
        display_name="K-Means++ tiled C++",
        dimension_binding="runtime",
    ),
    "pp_stdsimd": CppCase(
        name="pp_stdsimd",
        case_struct="stdsimd_pp_case",
        case_header="cases/stdsimd_pp_case.hpp",
        needs_init=False,
        needs_metrics=False,
        needs_clusters_arg=True,
        phase_key="pp",
        variant_key="stdsimd",
        display_name="K-Means++ std::simd C++",
        dimension_binding="runtime",
    ),
    "pp_stdsimdflat": CppCase(
        name="pp_stdsimdflat",
        case_struct="stdsimd_flat_pp_case",
        case_header="cases/stdsimd_flat_pp_case.hpp",
        needs_init=False,
        needs_metrics=False,
        needs_clusters_arg=True,
        phase_key="pp",
        variant_key="stdsimdflat",
        display_name="K-Means++ std::simd flatten C++",
        dimension_binding="runtime",
    ),
    "soa_static": CppCase(
        name="soa_static",
        case_struct="static_soa_case",
        case_header="cases/static_soa_case.hpp",
        needs_init=False,
        needs_metrics=False,
        needs_clusters_arg=False,
        phase_key="soa",
        variant_key="static",
        display_name="AoS to static SoA C++",
    ),
    "soa_dynamic": CppCase(
        name="soa_dynamic",
        case_struct="dynamic_soa_case",
        case_header="cases/dynamic_soa_case.hpp",
        needs_init=False,
        needs_metrics=False,
        needs_clusters_arg=False,
        phase_key="soa",
        variant_key="dynamic",
        display_name="AoS to dynamic SoA C++",
        dimension_binding="runtime",
    ),
    "hdbscan_static": CppCase(
        name="hdbscan_static",
        case_struct="static_hdbscan_case",
        case_header="cases/static_hdbscan_case.hpp",
        needs_init=False,
        needs_metrics=True,
        needs_clusters_arg=False,
        phase_key="hdbscan",
        variant_key="static",
        display_name="HDBSCAN static C++",
        stage_keys=(
            HDBSCAN_DISTANCE_STAGE_KEY,
            HDBSCAN_MST_STAGE_KEY,
            HDBSCAN_LINKAGE_STAGE_KEY,
            HDBSCAN_SELECT_STAGE_KEY,
            FULL_STAGE_KEY,
        ),
    ),
    "hdbscan_dynamic": CppCase(
        name="hdbscan_dynamic",
        case_struct="dynamic_hdbscan_case",
        case_header="cases/dynamic_hdbscan_case.hpp",
        needs_init=False,
        needs_metrics=True,
        needs_clusters_arg=False,
        phase_key="hdbscan",
        variant_key="dynamic",
        display_name="HDBSCAN dynamic C++",
        dimension_binding="runtime",
        stage_keys=(
            HDBSCAN_DISTANCE_STAGE_KEY,
            HDBSCAN_MST_STAGE_KEY,
            HDBSCAN_LINKAGE_STAGE_KEY,
            HDBSCAN_SELECT_STAGE_KEY,
            FULL_STAGE_KEY,
        ),
    ),
}


def get_cpp_case(cpp_case: str) -> CppCase:
    try:
        return CPP_CASES[cpp_case]
    except KeyError as exc:
        valid = ", ".join(sorted(CPP_CASES))
        raise ValueError(
            f"Unknown C++ benchmark case '{cpp_case}'. Valid cases: {valid}"
        ) from exc


def nanobench_binary_path(cpp_case: str) -> str:
    cpp_case_def = get_cpp_case(cpp_case)
    return str(BIN_DIR / f"bench_{cpp_case_def.name}.bin")


def _compiled_dimension_label(cpp_case: str, D: int | None) -> str:
    cpp_case_def = get_cpp_case(cpp_case)
    if cpp_case_def.is_runtime_dimensional:
        if D is not None:
            raise ValueError(
                f"Runtime-dimensional C++ case {cpp_case!r} must not have a compiled D."
            )
        return "runtimeD"

    if D is None or D <= 0:
        raise ValueError(
            f"Compile-time C++ case {cpp_case!r} requires a positive compiled D."
        )
    return f"{D}D"


def callgrind_binary_path(cpp_case: str, D: int | None) -> Path:
    cpp_case_def = get_cpp_case(cpp_case)
    dimension_label = _compiled_dimension_label(cpp_case, D)
    return BIN_DIR / (
        f"profile_{cpp_case_def.name}_callgrind_{dimension_label}.bin"
    )


def spill_detector_assembly_path(
    cpp_case: str,
    D: int | None,
    out_dir: str | Path | None = None,
    gmm_covariance_type: str | None = None,
) -> Path:
    cpp_case_def = get_cpp_case(cpp_case)
    root = (
        Path(out_dir)
        if out_dir is not None
        else Path(repo_path("spill_detector_results"))
    )
    covariance_suffix = (
        f".{gmm_covariance_type}"
        if cpp_case_def.needs_gmm_init and gmm_covariance_type
        else ""
    )
    dimension_label = _compiled_dimension_label(cpp_case, D)
    return root / (
        f"asm.{cpp_case_def.name}{covariance_suffix}.{dimension_label}.s"
    )


def cpp_compile_command(
    D: int | None,
    cpp_case: str,
    mode: str,
    output: str | Path | None = None,
    extra_defines: list[str] | None = None,
) -> list[str]:
    if mode == "nanobench":
        src = repo_path("cpp", "benchmarks", "nanobench_main.cpp")
        out = str(output) if output is not None else nanobench_binary_path(cpp_case)
    elif mode == "callgrind":
        src = repo_path("cpp", "benchmarks", "callgrind_main.cpp")
        out = (
            str(output)
            if output is not None
            else str(callgrind_binary_path(cpp_case, D))
        )
    elif mode == "assembly":
        src = repo_path("cpp", "benchmarks", "spill_detector_main.cpp")
        out = (
            str(output)
            if output is not None
            else str(spill_detector_assembly_path(cpp_case, D))
        )
    else:
        raise ValueError(f"Unknown C++ benchmark mode '{mode}'")

    cpp_case_def = get_cpp_case(cpp_case)
    _compiled_dimension_label(cpp_case, D)

    return [
        os.environ.get("CXX", "g++-14"),
        "-O3",
        *(["-g"] if mode == "callgrind" else []),
        *(["-S", "-masm=intel"] if mode == "assembly" else []),
        (
            "-march=x86-64-v3"
            if mode == "callgrind"
            else f"-march={os.environ.get('CXX_MARCH', 'native')}"
        ),
        *shlex.split(os.environ.get("CXXFLAGS", "")),
        "-std=c++20",
        "-DNDEBUG",
        "-I../eve/include",
        "-I../nanobench/src/include",
        *(
            []
            if cpp_case_def.is_runtime_dimensional
            else [f"-DTUPLE_SIZE={D}"]
        ),
        "-DKMEANS_N_GROUP=2",
        "-DKMEANS_K_TILE=5",
        "-DKMEANS_PP_N_VECTORS=2",
        "-DKMEANS_PP_LOCAL_TRIAL_TILE=5",
        "-DGMM_N_GROUP=2",
        "-DGMM_K_TILE=5",
        f'-DBENCH_CASE_HEADER="{cpp_case_def.case_header}"',
        f"-DBENCH_CASE={cpp_case_def.case_struct}",
        *(extra_defines or []),
        src,
        "-o",
        out,
    ]
