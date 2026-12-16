"""Deterministic projection settings and dataset-scoped study records."""

from datetime import datetime
import hashlib
import json
import math
from numbers import Integral
from pathlib import Path
import re
import struct

import numpy as np

from pepspace.datasets.dataset import validate_embeddings
from pepspace.projections.runtime import QUALITY_METRIC, evaluation_neighbors


DEFAULT_NEIGHBORS = 5
DEFAULT_MIN_DIST = 0.005527128631029834
DEFAULT_METRIC = "cosine"
DEFAULT_SEED = 42
DEFAULT_DENS_LAMBDA = 2.0
DEFAULT_DENS_FRAC = 0.3
DEFAULT_DENS_VAR_SHIFT = 0.1
STUDY_METHODS = ("UMAP", "densMAP")
STUDY_DIMENSIONS = range(2, 9)
STUDY_SCHEMA_VERSION = 1
STUDY_LIBRARY_NAMES = ("numpy", "umap-learn", "numba", "scikit-learn", "pynndescent", "scipy", "optuna")
QUALITY_OUTPUT_METRIC = "euclidean"


def _integer(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer.")
    try:
        converted = int(value)
        if float(value) != converted:
            raise ValueError
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be an integer.") from error
    return converted


def _number(value, name, *, minimum, maximum=None, strict_minimum=False):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a finite number.")
    try:
        converted = float(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a finite number.") from error
    valid_minimum = converted > minimum if strict_minimum else converted >= minimum
    if not math.isfinite(converted) or not valid_minimum or (maximum is not None and converted > maximum):
        operator = ">" if strict_minimum else ">="
        limit = f" and <= {maximum}" if maximum is not None else ""
        raise ValueError(f"{name} must be finite, {operator} {minimum}{limit}.")
    return converted


def _method(value):
    token = str(value).strip().split()
    methods = {method.casefold(): method for method in STUDY_METHODS}
    if not token or token[0].casefold() not in methods:
        raise ValueError("Projection method must be UMAP or densMAP.")
    return methods[token[0].casefold()]


def load_optuna_parameters(path):
    """Read an optional optimization file with an actionable malformed-file error."""
    path = Path(path)
    if not path.exists():
        return {}
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
        parameters = document["best_params"]
        if not isinstance(parameters, dict):
            raise ValueError("best_params must be an object")
    except (OSError, UnicodeError, ValueError, KeyError, TypeError) as error:
        raise ValueError(f"Could not read projection settings from {path.name}: {error}") from error
    return parameters


def embedding_fingerprint(X):
    """Return SHA-256 of a validated matrix's shape and row-ordered float32 bytes.

    The shape is two little-endian unsigned 64-bit integers, followed by the
    C-contiguous, little-endian IEEE 754 float32 data. NPY headers, filenames,
    array storage layout, and values beyond float32 precision are excluded.
    """
    canonical = np.ascontiguousarray(validate_embeddings(X), dtype="<f4")
    digest = hashlib.sha256(struct.pack("<QQ", *canonical.shape))
    digest.update(memoryview(canonical).cast("B"))
    return digest.hexdigest()


def study_method(value):
    method = _method(value)
    if str(value).strip().casefold() != method.casefold():
        raise ValueError("Study method must be UMAP or densMAP.")
    return method


def _study_dimension(value):
    dimension = _integer(value, "n_components")
    if dimension not in STUDY_DIMENSIONS:
        raise ValueError("Study dimensions must be between 2 and 8.")
    return dimension


def _sha256(value, name):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(f"{name} must be a lowercase SHA-256 digest.")
    return value


def study_path(results_dir, fingerprint, method, dimension, *, veltri):
    """Locate a study within the bundled Veltri or custom dataset namespace."""
    fingerprint = _sha256(fingerprint, "Embedding fingerprint")
    method, dimension = study_method(method), _study_dimension(dimension)
    kind = "veltri" if veltri else "custom"
    return Path(results_dir) / "studies" / kind / fingerprint / f"{method.lower()}_{dimension}d.json"


def study_search_space(sample_count, method):
    """Return the independent study's sampled parameters and inclusive bounds."""
    upper_neighbors = min(50, sample_count - 1)
    space = {
        "n_neighbors": {"type": "int", "low": min(5, upper_neighbors), "high": upper_neighbors},
        "min_dist": {"type": "float", "low": 0.0, "high": 1.0},
    }
    if method == "densMAP":
        space["dens_lambda"] = {"type": "float", "low": 0.1, "high": 0.3}
    return space


def study_fit_arguments(sample_count, dimension, parameters):
    """Build the UMAP constructor arguments used for a new study and its replay."""
    settings = projection_arguments(projection_defaults(sample_count, parameters))
    arguments = {
        "n_neighbors": settings["n_neighbors"],
        "min_dist": settings["min_dist"],
        "n_components": dimension,
        "metric": settings["metric"],
        "output_metric": QUALITY_OUTPUT_METRIC,
        "random_state": settings["seed"],
        "spread": 1.0,
        "init": "random" if sample_count <= dimension + 1 else "spectral",
        "densmap": settings["method"] == "densMAP",
    }
    if arguments["densmap"]:
        arguments.update({name: settings[name] for name in ("dens_lambda", "dens_frac", "dens_var_shift")})
    return arguments


def _read_study_document(path):
    def reject_nonfinite(value):
        raise ValueError(f"JSON contains the nonfinite value {value}.")

    document = json.loads(path.read_text(encoding="utf-8"), parse_constant=reject_nonfinite)
    if not isinstance(document, dict):
        raise ValueError("Study content must be an object.")
    return document


def _require_metadata(metadata, expected):
    for name, value in expected.items():
        if name not in metadata or type(metadata[name]) is not type(value) or metadata[name] != value:
            raise ValueError(f"{name} must match {value!r}.")


def _require_text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string.")


def _validate_dataset_metadata(dataset, X, fingerprint, veltri):
    if not isinstance(dataset, dict):
        raise ValueError("dataset must be an object.")
    _require_metadata(dataset, {
        "kind": "veltri" if veltri else "custom",
        "fingerprint": fingerprint,
        "embedding_shape": list(X.shape),
    })
    _sha256(dataset["file_sha256"], "Embedding file SHA-256")
    _require_text(dataset["source"], "Embedding source")
    manifest = dataset["manifest"]
    if manifest is None:
        return
    if not isinstance(manifest, dict):
        raise ValueError("manifest must be an object or null.")
    _require_text(manifest["source"], "Manifest source")
    _sha256(manifest["file_sha256"], "Manifest SHA-256")
    _require_metadata(manifest, {"shape": list(X.shape)})
    association = manifest["association"]
    if association == "file_sha256":
        _require_metadata(manifest, {"embeddings_sha256": dataset["file_sha256"]})
    elif association != "bundled Veltri manifest" or not veltri or manifest.get("embeddings_sha256") is not None:
        raise ValueError("Manifest association does not match the embedding source.")
    if "model" in manifest:
        _require_text(manifest["model"], "Manifest model")
    if "checkpoint_sha256" in manifest:
        _sha256(manifest["checkpoint_sha256"], "Checkpoint SHA-256")


def _valid_study_params(parameters, method, search_space):
    if not isinstance(parameters, dict):
        raise ValueError("best_params must be an object.")
    _require_metadata(parameters, {"method": method})
    if set(parameters) != {"method", *search_space}:
        raise ValueError("best_params must contain the method and all sampled parameters.")
    for name, bounds in search_space.items():
        value = parameters[name]
        expected_types = (int,) if bounds["type"] == "int" else (int, float)
        if type(value) not in expected_types:
            raise ValueError(f"best_params.{name} must be a {bounds['type']}.")
        _number(value, f"best_params.{name}", minimum=bounds["low"], maximum=bounds["high"])
    return parameters


def validate_study_record(document, X, fingerprint, method, dimension, *, veltri):
    """Check record provenance and confirm its parameters replay the saved fit."""
    _require_metadata(document, {"schema_version": STUDY_SCHEMA_VERSION})
    _require_metadata(document, {
        "method": method,
        "n_components": dimension,
        "metric": DEFAULT_METRIC,
        "quality_metric": QUALITY_METRIC,
        "quality_output_metric": QUALITY_OUTPUT_METRIC,
        "quality_neighbors": evaluation_neighbors(len(X)),
        "seed": DEFAULT_SEED,
        "sampler": {"name": "TPESampler", "seed": DEFAULT_SEED},
    })
    _validate_dataset_metadata(document["dataset"], X, fingerprint, veltri)
    if type(document["n_trials"]) is not int or document["n_trials"] < 1:
        raise ValueError("n_trials must be a positive integer.")
    if type(document["best_score"]) not in (int, float):
        raise ValueError("best_score must be a finite number.")
    _number(document["best_score"], "best_score", minimum=0, maximum=1)
    timestamp = datetime.fromisoformat(document["timestamp"])
    if timestamp.utcoffset() is None:
        raise ValueError("timestamp must specify a time zone.")
    versions = document["library_versions"]
    if not isinstance(versions, dict):
        raise ValueError("library_versions must be an object.")
    for library in ("python", *STUDY_LIBRARY_NAMES):
        _require_text(versions.get(library), f"library_versions.{library}")
    space = study_search_space(len(X), method)
    _require_metadata(document, {"search_space": space})
    parameters = _valid_study_params(document["best_params"], method, space)
    arguments = study_fit_arguments(len(X), dimension, parameters)
    _require_metadata(document, {"fit_arguments": arguments})
    _require_metadata(document["fit_arguments"], arguments)
    return parameters


def _legacy_study(path, X, dimension):
    try:
        document = _read_study_document(path)
        parameters = document["best_params"]
        if not isinstance(parameters, dict):
            raise ValueError("best_params must be an object.")
        method = _method(parameters["method"])
        tokens = str(parameters["method"]).strip().casefold().split()
        if tokens[1:] not in ([], [f"{dimension}d"]):
            raise ValueError(f"Legacy method label must match {dimension}D.")
        if "embedding_shape" not in document:
            return None
        _require_metadata(document, {"embedding_shape": list(np.shape(X))})
        optional_metadata = {"n_components": dimension, "metric": DEFAULT_METRIC, "seed": DEFAULT_SEED}
        _require_metadata(document, {name: value for name, value in optional_metadata.items() if name in document})
        neighbors = _integer(parameters["n_neighbors"], "n_neighbors")
        if not 2 <= neighbors <= min(200, len(X) - 1):
            raise ValueError("Legacy n_neighbors falls outside this dataset's range.")
        _number(parameters["min_dist"], "min_dist", minimum=0, maximum=1)
        if method == "densMAP":
            _number(parameters["dens_lambda"], "dens_lambda", minimum=0)
        if "best_score" in document:
            _number(document["best_score"], "best_score", minimum=0, maximum=1)
        projection_defaults(len(X), parameters)
    except (OSError, UnicodeError, ValueError, KeyError, TypeError) as error:
        raise ValueError(f"Could not read legacy Veltri settings from {path}: {error}") from error
    return {**parameters, "method": method}


def load_study_parameters(results_dir, X, method, dimension, *, veltri=False, fingerprint=None):
    """Resolve parameters, optionally reusing a fingerprint computed by the caller."""
    X = np.asarray(X)
    fingerprint = embedding_fingerprint(X) if fingerprint is None else fingerprint
    method, dimension = study_method(method), _study_dimension(dimension)
    path = study_path(results_dir, fingerprint, method, dimension, veltri=veltri)
    if path.exists():
        try:
            document = _read_study_document(path)
            parameters = validate_study_record(document, X, fingerprint, method, dimension, veltri=veltri)
        except (OSError, UnicodeError, ValueError, KeyError, TypeError) as error:
            raise ValueError(f"Could not use projection study {path}: {error}") from error
        return parameters, "Matched Optuna study"
    legacy_path = Path(results_dir) / f"{dimension}d_params.json"
    source = "Untuned defaults"
    if veltri and legacy_path.exists():
        parameters = _legacy_study(legacy_path, X, dimension)
        if parameters is None:
            source = "Untuned defaults (legacy dataset unverified)"
        elif parameters["method"] == method:
            return parameters, "Legacy Veltri parameters (unverified)"
    return projection_defaults(len(X), {"method": method}), source


def initial_projection_method(results_dir, X, *, veltri=False):
    """Preserve the bundled dataset's historical 3D starting method if available."""
    path = Path(results_dir) / "3d_params.json"
    if veltri and path.exists():
        parameters = _legacy_study(path, X, 3)
        if parameters is not None:
            return parameters["method"]
    return "UMAP"


def projection_defaults(sample_count, best=None):
    """Create widget defaults using the same limits and values as the CLI."""
    if not isinstance(sample_count, Integral) or isinstance(sample_count, bool) or sample_count < 3:
        raise ValueError("At least three samples are required for projection settings.")
    best = {} if best is None else best
    neighbors = _integer(best.get("n_neighbors", DEFAULT_NEIGHBORS), "n_neighbors")
    return {
        "n_neighbors": min(200, sample_count - 1, max(2, neighbors)),
        "min_dist": _number(best.get("min_dist", DEFAULT_MIN_DIST), "min_dist", minimum=0, maximum=1),
        "method": _method(best.get("method", "UMAP")),
        "dens_lambda": _number(best.get("dens_lambda", DEFAULT_DENS_LAMBDA), "dens_lambda", minimum=0),
        "dens_frac": _number(best.get("dens_frac", DEFAULT_DENS_FRAC), "dens_frac", minimum=0, maximum=1),
        "dens_var_shift": _number(best.get("dens_var_shift", DEFAULT_DENS_VAR_SHIFT), "dens_var_shift", minimum=0, strict_minimum=True),
    }


def projection_arguments(settings, *, metric=DEFAULT_METRIC, seed=DEFAULT_SEED):
    """Translate applied widget settings into the cached runtime's arguments."""
    neighbors = _integer(settings["n_neighbors"], "n_neighbors")
    if neighbors < 2 or neighbors > 200:
        raise ValueError("n_neighbors must be between 2 and 200.")
    method = _method(settings["method"])
    if not isinstance(metric, str) or not metric.strip():
        raise ValueError("A projection metric is required.")
    return {
        "n_neighbors": neighbors,
        "min_dist": _number(settings["min_dist"], "min_dist", minimum=0, maximum=1),
        "metric": metric,
        "seed": _integer(seed, "seed"),
        "method": method,
        "dens_lambda": _number(settings.get("dens_lambda", DEFAULT_DENS_LAMBDA), "dens_lambda", minimum=0) if method == "densMAP" else None,
        "dens_frac": _number(settings.get("dens_frac", DEFAULT_DENS_FRAC), "dens_frac", minimum=0, maximum=1) if method == "densMAP" else None,
        "dens_var_shift": _number(settings.get("dens_var_shift", DEFAULT_DENS_VAR_SHIFT), "dens_var_shift", minimum=0, strict_minimum=True) if method == "densMAP" else None,
    }
