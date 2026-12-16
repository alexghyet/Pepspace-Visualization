"""Optimize UMAP and densMAP in independent, dataset-specific studies."""

import argparse
from datetime import datetime, timezone
from functools import partial
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import sys
from tempfile import NamedTemporaryFile

import numpy as np
import optuna

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from pepspace.datasets.dataset import validate_embeddings
from pepspace.projections.runtime import QUALITY_METRIC, evaluate_trustworthiness, evaluation_neighbors
from pepspace.paths import EMBEDDINGS_PATH, MANIFEST_PATH
from pepspace.projections.settings import (
    DEFAULT_METRIC, DEFAULT_SEED, QUALITY_OUTPUT_METRIC, STUDY_DIMENSIONS, STUDY_LIBRARY_NAMES,
    STUDY_METHODS, STUDY_SCHEMA_VERSION, embedding_fingerprint, study_fit_arguments, study_method,
    study_path, study_search_space, validate_study_record,
)


EMB_PATH = PROJECT_ROOT / EMBEDDINGS_PATH
RESULTS_DIR = PROJECT_ROOT / "optuna_results"
N_COMPONENTS = 3


def _manifest_provenance(source, file_sha256, shape, *, veltri):
    manifest_path = source.parent / "manifest.json"
    if not manifest_path.is_file():
        return None
    bundled_manifest = veltri and manifest_path.resolve() == (PROJECT_ROOT / MANIFEST_PATH).resolve()
    try:
        contents = manifest_path.read_bytes()
        manifest = json.loads(contents)
        if not isinstance(manifest, dict):
            raise ValueError("Manifest must be a JSON object.")
    except (OSError, UnicodeError, ValueError) as error:
        if bundled_manifest:
            raise ValueError(f"Could not read bundled Veltri manifest {manifest_path}: {error}") from error
        return None

    declared_sha256 = manifest.get("embeddings_sha256")
    if declared_sha256 == file_sha256:
        association = "file_sha256"
    elif declared_sha256 is None and bundled_manifest:
        # The original bundled manifest predates file hashes.
        association = "bundled Veltri manifest"
    elif bundled_manifest:
        raise ValueError(f"Embedding file SHA-256 differs from the bundled Veltri manifest {manifest_path}.")
    else:
        return None
    if manifest.get("shape") != list(shape):
        raise ValueError(f"Embedding shape {shape} differs from the linked manifest {manifest_path}.")

    provenance = {
        "source": str(manifest_path),
        "file_sha256": hashlib.sha256(contents).hexdigest(),
        "association": association,
        "shape": list(shape),
    }
    for key in ("model", "task", "checkpoint_sha256", "dataset_sha256", "embeddings_sha256",
                "pooling", "encoding", "truncation"):
        if manifest.get(key) is not None:
            provenance[key] = manifest[key]
    return provenance


def load_study_dataset(path):
    """Read an embedding matrix and record the input file and model identities."""
    source = Path(path).resolve()
    with source.open("rb") as handle:
        file_sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
        handle.seek(0)
        X = validate_embeddings(np.load(handle, allow_pickle=False))
    veltri = source == EMB_PATH.resolve()
    return X, {
        "kind": "veltri" if veltri else "custom",
        "fingerprint": embedding_fingerprint(X),
        "embedding_shape": list(X.shape),
        "source": str(source),
        "file_sha256": file_sha256,
        "manifest": _manifest_provenance(source, file_sha256, X.shape, veltri=veltri),
    }


def _fit_score(X, fit_arguments):
    import umap.umap_ as umap

    coordinates = umap.UMAP(**fit_arguments).fit_transform(X)
    score = evaluate_trustworthiness(X, coordinates)
    if not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError(f"Expected a finite trustworthiness score between 0 and 1, received {score}.")
    return score


def objective(trial, X, *, method, n_components, search_space):
    parameters = {"method": method}
    for name, bounds in search_space.items():
        suggest = trial.suggest_int if bounds["type"] == "int" else trial.suggest_float
        parameters[name] = suggest(name, bounds["low"], bounds["high"])
    return _fit_score(X, study_fit_arguments(len(X), n_components, parameters))


def progress_callback(study, trial, n_trials):
    print(f"  Trial {trial.number + 1:>3}/{n_trials} | score={trial.value:.4f} | best={study.best_value:.4f} | {trial.params}",
          flush=True)


def _write_study(path, document):
    """Replace a study with complete JSON using a temporary file on the same volume."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.",
                                suffix=".tmp", delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(document, handle, indent=4, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def optimize_dimension(X, n_components, n_trials, results_dir, *, method, dataset):
    """Run, replay, and publish one Optuna study for the selected method and dimension."""
    if type(n_trials) is not int or n_trials < 1:
        raise ValueError("n_trials must be a positive integer.")
    method = study_method(method)
    veltri = dataset["kind"] == "veltri"
    fingerprint = embedding_fingerprint(X)
    path = study_path(results_dir, fingerprint, method, n_components, veltri=veltri)
    search_space = study_search_space(len(X), method)
    print(f"\nOptimizing {method} in {n_components}D", flush=True)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=DEFAULT_SEED))
    study.optimize(
        partial(objective, X=X, method=method, n_components=n_components, search_space=search_space),
        n_trials=n_trials,
        callbacks=[partial(progress_callback, n_trials=n_trials)],
    )
    completed_trials = len(study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,)))
    if completed_trials != n_trials:
        raise ValueError(f"Completed {completed_trials} trials out of {n_trials} requested.")

    best_params = {"method": method, **study.best_params}
    fit_arguments = study_fit_arguments(len(X), n_components, best_params)
    document = {
        "schema_version": STUDY_SCHEMA_VERSION,
        "dataset": dataset,
        "method": method,
        "n_components": n_components,
        "metric": DEFAULT_METRIC,
        "quality_metric": QUALITY_METRIC,
        "quality_output_metric": QUALITY_OUTPUT_METRIC,
        "quality_neighbors": evaluation_neighbors(len(X)),
        "seed": DEFAULT_SEED,
        "n_trials": completed_trials,
        "sampler": {"name": "TPESampler", "seed": DEFAULT_SEED},
        "search_space": search_space,
        "best_params": best_params,
        "best_score": float(study.best_value),
        "fit_arguments": fit_arguments,
        "library_versions": {"python": platform.python_version(), **{name: version(name) for name in STUDY_LIBRARY_NAMES}},
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    validate_study_record(document, X, fingerprint, method, n_components, veltri=veltri)
    replay_score = _fit_score(X, fit_arguments)
    if not math.isclose(replay_score, document["best_score"], rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"Winning trial score {study.best_value} could not be reproduced ({replay_score}).")
    _write_study(path, document)
    print(f"\nBest parameters {best_params}", flush=True)
    print(f"Best trustworthiness score {study.best_value}", flush=True)
    print(f"Saved {method} {n_components}D study to {path}", flush=True)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimensions", nargs="+", type=int, choices=STUDY_DIMENSIONS, default=[N_COMPONENTS])
    parser.add_argument("--methods", nargs="+", choices=STUDY_METHODS, default=STUDY_METHODS)
    parser.add_argument("--trials", type=int, default=75, help="Trials per method and dimension (default: 75).")
    parser.add_argument("--embeddings", type=Path, default=EMB_PATH)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be at least 1")
    X, dataset = load_study_dataset(args.embeddings)
    print(f"Embedding shape {X.shape}", flush=True)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    for dimension in dict.fromkeys(args.dimensions):
        for method in dict.fromkeys(args.methods):
            optimize_dimension(X, dimension, args.trials, args.results_dir, method=method, dataset=dataset)


if __name__ == "__main__":
    main()
