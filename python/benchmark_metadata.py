"""Shared benchmark artifact keys and display labels."""

NO_PARAMS = "default"
REFERENCE_VARIANT = "reference"
SKLEARN_BRUTE_REFERENCE = "sklearn_brute"
HDBSCAN_CONTRIB_REFERENCE = "hdbscan_contrib"
SKLEARN_DEFAULT_REFERENCE = "sklearn_default"
HDBSCAN_DEFAULT_REFERENCE = "hdbscan_default"
HDBSCAN_TREE_REFERENCE_KEYS = (SKLEARN_DEFAULT_REFERENCE, HDBSCAN_DEFAULT_REFERENCE)

LANGUAGE_CPP_KEY = "cpp"
LANGUAGE_PY_KEY = "py"

FULL_STAGE_KEY = "full"

HDBSCAN_DISTANCE_STAGE_KEY = "distance"
HDBSCAN_MST_STAGE_KEY = "mst"
HDBSCAN_LINKAGE_STAGE_KEY = "linkage"
HDBSCAN_SELECT_STAGE_KEY = "select"
HDBSCAN_STAGE_KEYS = (
    HDBSCAN_DISTANCE_STAGE_KEY,
    HDBSCAN_MST_STAGE_KEY,
    HDBSCAN_LINKAGE_STAGE_KEY,
    HDBSCAN_SELECT_STAGE_KEY,
    FULL_STAGE_KEY,
)

PHASE_DISPLAY_NAMES = {
    "soa": "AoS to SoA Tax",
    "pp": "K-Means++ Initialization",
    "lloyd": "Lloyd Algorithm",
    "gmm": "GaussianMixture EM",
    "hdbscan": "HDBSCAN",
}
PHASE_KEYS = tuple(PHASE_DISPLAY_NAMES)

STAGE_DISPLAY_NAMES = {
    FULL_STAGE_KEY: "Full",
    HDBSCAN_DISTANCE_STAGE_KEY: "Distance Matrix",
    HDBSCAN_MST_STAGE_KEY: "Minimum Spanning Tree",
    HDBSCAN_LINKAGE_STAGE_KEY: "Single Linkage Tree",
    HDBSCAN_SELECT_STAGE_KEY: "Cluster Selection",
}

PHASE_STAGE_KEYS = {
    phase_key: (FULL_STAGE_KEY,)
    for phase_key in PHASE_KEYS
}
PHASE_STAGE_KEYS["hdbscan"] = HDBSCAN_STAGE_KEYS

REFERENCE_KEYS_BY_PHASE = {
    "soa": (),
    "pp": (REFERENCE_VARIANT,),
    "lloyd": (REFERENCE_VARIANT,),
    "gmm": (REFERENCE_VARIANT,),
    "hdbscan": (
        SKLEARN_BRUTE_REFERENCE,
        HDBSCAN_CONTRIB_REFERENCE,
        *HDBSCAN_TREE_REFERENCE_KEYS,
    ),
}
PRIMARY_REFERENCE_KEY_BY_PHASE = {
    "pp": REFERENCE_VARIANT,
    "lloyd": REFERENCE_VARIANT,
    "gmm": REFERENCE_VARIANT,
    "hdbscan": SKLEARN_BRUTE_REFERENCE,
}
REFERENCE_DISPLAY_NAMES = {
    REFERENCE_VARIANT: "Reference",
    SKLEARN_BRUTE_REFERENCE: "sklearn brute",
    HDBSCAN_CONTRIB_REFERENCE: "hdbscan contrib",
    SKLEARN_DEFAULT_REFERENCE: "sklearn default",
    HDBSCAN_DEFAULT_REFERENCE: "hdbscan default",
}

LANGUAGE_DISPLAY_NAMES = {
    LANGUAGE_CPP_KEY: "C++",
    LANGUAGE_PY_KEY: "Python",
}

REPORTING_LANGUAGE_DISPLAY_NAMES = {
    LANGUAGE_CPP_KEY: "C++ (EVE)",
    LANGUAGE_PY_KEY: "Python",
}

VARIANT_DISPLAY_NAMES = {
    "static": "Static",
    "dynamic": "Dynamic",
    "auto": "Auto",
    "scalar": "Scalar",
    "interchanged": "Interchanged",
    "tiled": "Tiled",
    "stdsimd": "std::simd",
    "stdsimdflat": "std::simd flatten",
    REFERENCE_VARIANT: "Reference",
    SKLEARN_BRUTE_REFERENCE: "sklearn brute",
    HDBSCAN_CONTRIB_REFERENCE: "hdbscan contrib",
    SKLEARN_DEFAULT_REFERENCE: "sklearn default",
    HDBSCAN_DEFAULT_REFERENCE: "hdbscan default",
}


DEFAULT_DATASET_KEY = "blobs"


def format_config_id(
    D: int,
    N: int,
    K: int,
    dataset: str = DEFAULT_DATASET_KEY,
) -> str:
    return f"{dataset}_{D}D_{N}N_{K}K"


def display_name(key: str) -> str:
    return key.replace("_", " ").title()


def phase_display_name(phase_key: str) -> str:
    return PHASE_DISPLAY_NAMES[phase_key]


def fallback_phase_display_name(phase_key: str) -> str:
    return PHASE_DISPLAY_NAMES.get(phase_key, display_name(phase_key))


def stage_display_name(stage_key: str) -> str:
    return STAGE_DISPLAY_NAMES.get(stage_key, display_name(stage_key))


def phase_stage_keys(phase_key: str) -> tuple[str, ...]:
    return PHASE_STAGE_KEYS.get(phase_key, (FULL_STAGE_KEY,))


def all_stage_keys() -> tuple[str, ...]:
    keys: list[str] = []
    for stage_keys in PHASE_STAGE_KEYS.values():
        for stage_key in stage_keys:
            if stage_key not in keys:
                keys.append(stage_key)
    return tuple(keys)


def reference_keys_for_phase(phase_key: str) -> tuple[str, ...]:
    return REFERENCE_KEYS_BY_PHASE.get(phase_key, (REFERENCE_VARIANT,))


def hdbscan_reference_stage_keys(reference_key: str) -> tuple[str, ...]:
    """Return the stages a reference can run: tree-based fits only have the full one."""
    if reference_key in HDBSCAN_TREE_REFERENCE_KEYS:
        return (FULL_STAGE_KEY,)
    return HDBSCAN_STAGE_KEYS


def primary_reference_key_for_phase(phase_key: str) -> str | None:
    return PRIMARY_REFERENCE_KEY_BY_PHASE.get(phase_key)


def is_reference_variant(phase_key: str, variant_key: str) -> bool:
    return variant_key in reference_keys_for_phase(phase_key)


def reference_display_name(reference_key: str) -> str:
    return REFERENCE_DISPLAY_NAMES.get(reference_key, display_name(reference_key))


def language_display_name(language_key: str) -> str:
    return LANGUAGE_DISPLAY_NAMES[language_key]


def reporting_language_display_name(language_key: str) -> str:
    return REPORTING_LANGUAGE_DISPLAY_NAMES[language_key]


def variant_display_name(variant_key: str) -> str:
    return VARIANT_DISPLAY_NAMES.get(variant_key, display_name(variant_key))


def params_display_name(params_key: str) -> str:
    if params_key == NO_PARAMS:
        return "Default"
    return display_name(params_key)
