import json
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts import precompute_projections
from utils.project_paths import EMBEDDINGS_PATH

from utils.projection_settings import (
    load_optuna_parameters, projection_arguments, projection_defaults,
)


class ProjectionSettingsTests(unittest.TestCase):
    def test_same_settings_produce_identical_app_and_cli_arguments(self):
        best = {"method": "densMAP 5d", "n_neighbors": 300, "min_dist": 0.02, "dens_lambda": 0.4}
        settings = projection_defaults(400, best)
        app_arguments = projection_arguments(settings)
        cli_arguments = projection_arguments(projection_defaults(400, best.copy()))
        self.assertEqual(app_arguments, cli_arguments)
        self.assertEqual(app_arguments["n_neighbors"], 200)
        self.assertEqual(app_arguments["method"], "densMAP")
        self.assertEqual(app_arguments["seed"], 42)
        self.assertEqual(app_arguments["metric"], "cosine")
        self.assertEqual(app_arguments["dens_lambda"], 0.4)
        self.assertEqual(app_arguments["dens_frac"], 0.3)
        self.assertEqual(app_arguments["dens_var_shift"], 0.1)

    def test_neighbor_bounds_and_umap_defaults_are_shared(self):
        self.assertEqual(projection_defaults(3)["n_neighbors"], 2)
        self.assertEqual(projection_defaults(20, {"n_neighbors": -1})["n_neighbors"], 2)
        self.assertEqual(projection_defaults(20, {"n_neighbors": 100})["n_neighbors"], 19)
        arguments = projection_arguments(projection_defaults(20))
        self.assertEqual(arguments["n_neighbors"], 5)
        self.assertEqual(arguments["method"], "UMAP")
        for name in ("dens_lambda", "dens_frac", "dens_var_shift"):
            self.assertIsNone(arguments[name])

    def test_bad_optimization_values_fail_before_fitting(self):
        for best in (
            {"method": "PCA"}, {"n_neighbors": 2.5}, {"n_neighbors": True},
            {"min_dist": float("nan")}, {"min_dist": -0.01}, {"min_dist": 2},
            {"dens_lambda": -1}, {"dens_frac": 1.1}, {"dens_var_shift": 0},
        ):
            with self.subTest(best=best):
                with self.assertRaises(ValueError):
                    projection_defaults(20, best)
        with self.assertRaisesRegex(ValueError, "three samples"):
            projection_defaults(2)

    def test_missing_and_malformed_optimization_files_have_clear_behavior(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "3d_params.json"
            self.assertEqual(load_optuna_parameters(path), {})
            expected = {"n_neighbors": 8, "min_dist": 0.01}
            path.write_text(json.dumps({"best_params": expected}), encoding="utf-8")
            self.assertEqual(load_optuna_parameters(path), expected)
            for contents in ("", "{}", '{"best_params": []}', "not json"):
                path.write_text(contents, encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "3d_params.json"):
                    load_optuna_parameters(path)

    def cli_setup(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        root = Path(directory.name)
        (root / "optuna_results").mkdir()
        veltri = root / EMBEDDINGS_PATH
        veltri.parent.mkdir(parents=True)
        X = np.random.default_rng(73).normal(size=(20, 8)).astype("float32")
        np.save(veltri, X)
        return root, X

    def run_cli(self, root, *flags):
        with patch.object(precompute_projections, "PROJECT_ROOT", root), patch(
            "sys.argv", ["precompute_projections.py", *flags],
        ), patch.object(precompute_projections, "get_umap_projection", return_value=(None, 0, 0, True)) as fit, redirect_stdout(StringIO()) as output:
            precompute_projections.main()
        return [call.kwargs for call in fit.call_args_list], output.getvalue()

    def test_cli_resolves_dimension_specific_matching_legacy_settings_for_veltri(self):
        root, X = self.cli_setup()
        for dimension, params in {
            2: dict(method="UMAP 2d", n_neighbors=7, min_dist=.2),
            3: dict(method="UMAP 3d", n_neighbors=4, min_dist=.02),
            8: dict(method="UMAP 8d", n_neighbors=12, min_dist=.8),
        }.items():
            (root / "optuna_results" / f"{dimension}d_params.json").write_text(
                json.dumps({"best_params": params, "embedding_shape": list(X.shape)}), encoding="utf-8",
            )
        calls, output = self.run_cli(root, "--dimensions", "8")
        self.assertEqual([params.pop("n_components") for params in calls], [2, 8])
        self.assertEqual(calls, [
            projection_arguments(projection_defaults(20, dict(n_neighbors=7, min_dist=.2))),
            projection_arguments(projection_defaults(20, dict(n_neighbors=12, min_dist=.8))),
        ])
        self.assertIn("legacy", output.lower())

    def test_cli_rejects_unrelated_legacy_parameters_and_applies_explicit_override(self):
        root, X = self.cli_setup()
        (root / "optuna_results/2d_params.json").write_text(json.dumps({
            "best_params": dict(method="UMAP 2d", n_neighbors=9, min_dist=.6),
            "embedding_shape": list(X.shape),
        }), encoding="utf-8")
        (root / "optuna_results/8d_params.json").write_text(json.dumps({
            "best_params": dict(method="densMAP 8d", n_neighbors=11, min_dist=.4, dens_lambda=.2),
            "embedding_shape": list(X.shape),
        }), encoding="utf-8")
        untuned = projection_arguments(projection_defaults(len(X)))
        calls, _ = self.run_cli(root, "--dimensions", "8", "--method", "UMAP")
        self.assertEqual(calls[0]["n_neighbors"], 9)
        self.assertEqual(calls[1], {**untuned, "n_components": 8})
        calls, _ = self.run_cli(root, "--dimensions", "8", "--method", "densMAP")
        self.assertEqual(calls[0], {
            **projection_arguments(projection_defaults(len(X), {"method": "densMAP"})), "n_components": 2,
        })
        self.assertEqual(calls[1]["method"], "densMAP")
        self.assertEqual(calls[1]["n_neighbors"], 11)
        self.assertEqual(calls[1]["dens_lambda"], .2)

        embeddings = root / "uploaded.npy"
        np.save(embeddings, X)
        calls, _ = self.run_cli(root, "--dimensions", "8", "--method", "UMAP", "--embeddings", str(embeddings))
        self.assertEqual(calls, [{**untuned, "n_components": dims} for dims in (2, 8)])

        override = root / "override.json"
        explicit = dict(method="densMAP", n_neighbors=8, min_dist=.35, dens_lambda=.25)
        override.write_text(json.dumps({"best_params": explicit}), encoding="utf-8")
        calls, _ = self.run_cli(root, "--dimensions", "8", "--params", str(override))
        expected = projection_arguments(projection_defaults(len(X), explicit))
        self.assertEqual(calls, [{**expected, "n_components": dims} for dims in (2, 8)])

    def test_cli_uses_per_fit_defaults_for_invalid_automatic_settings(self):
        root, X = self.cli_setup()
        (root / "optuna_results/3d_params.json").write_text("invalid", encoding="utf-8")
        (root / "optuna_results/2d_params.json").write_text(json.dumps({
            "best_params": dict(method="UMAP 2d", n_neighbors=9, min_dist=.6),
            "embedding_shape": list(X.shape),
        }), encoding="utf-8")
        calls, output = self.run_cli(root)
        self.assertEqual(calls[0]["n_neighbors"], 9)
        self.assertEqual(calls[1], {**projection_arguments(projection_defaults(len(X))), "n_components": 3})
        self.assertIn("3D: UMAP, Untuned defaults", output)


if __name__ == "__main__":
    unittest.main()
