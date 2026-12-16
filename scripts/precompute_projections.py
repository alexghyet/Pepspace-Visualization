"""Warm the app's exact projection cache before opening the visualization."""

import argparse
from pathlib import Path
import sys

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from pepspace.projections.runtime import QUALITY_METRIC, evaluation_neighbors, get_trustworthiness, get_umap_projection
from pepspace.datasets.dataset import validate_embeddings
from pepspace.paths import EMBEDDINGS_PATH
from pepspace.projections.settings import (
    embedding_fingerprint, initial_projection_method, load_optuna_parameters,
    load_study_parameters, projection_arguments, projection_defaults,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimensions", type=int, choices=range(3, 9), default=3)
    parser.add_argument("--embeddings", type=Path, default=PROJECT_ROOT / EMBEDDINGS_PATH)
    overrides = parser.add_mutually_exclusive_group()
    overrides.add_argument("--params", type=Path, help="Apply one explicit parameter override to both fits.")
    overrides.add_argument("--method", choices=["UMAP", "densMAP"], help="Choose method-specific settings for each fit.")
    parser.add_argument("--quality", action="store_true", help="Also cache exact 2D and nD trustworthiness scores.")
    args = parser.parse_args()
    try:
        X = validate_embeddings(np.load(args.embeddings, allow_pickle=False))
        veltri = args.embeddings.resolve() == (PROJECT_ROOT / EMBEDDINGS_PATH).resolve()
        results_dir = PROJECT_ROOT / "optuna_results"
        fingerprint = embedding_fingerprint(X)
        if args.params:
            if not args.params.is_file():
                raise ValueError(f"Parameter file does not exist: {args.params}")
            override = load_optuna_parameters(args.params)
        else:
            try:
                method = args.method or initial_projection_method(results_dir, X, veltri=veltri)
            except ValueError as error:
                print(f"Warning: {error} Using UMAP.", file=sys.stderr)
                method = "UMAP"
        arguments = {}
        for dimension in (2, args.dimensions):
            if args.params:
                best, source = override, f"explicit override {args.params.name}"
            else:
                try:
                    best, source = load_study_parameters(results_dir, X, method, dimension,
                                                         veltri=veltri, fingerprint=fingerprint)
                except ValueError as error:
                    print(f"Warning: {dimension}D: {error} Using built-in {method} settings.", file=sys.stderr)
                    best, source = {"method": method}, "Untuned defaults"
            arguments[dimension] = projection_arguments(projection_defaults(len(X), best))
            print(f"{dimension}D: {arguments[dimension]['method']}, {source}", flush=True)
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(f"Preparing {len(X):,} fit rows.", flush=True)
    for dimensions, parameters in arguments.items():
        coordinates, fit, elapsed, cached = get_umap_projection(X, n_components=dimensions, **parameters)
        print(f"{dimensions}D: {'cache hit' if cached else 'fit saved'}, {elapsed:.3f}s (original fit {fit:.2f}s)", flush=True)
        if args.quality:
            score = get_trustworthiness(X, coordinates)
            print(f"{dimensions}D exact trustworthiness: {score:.4f} "
                  f"(fit rows, k={evaluation_neighbors(len(X))}, {QUALITY_METRIC} input, Euclidean output)", flush=True)


if __name__ == "__main__":
    main()
