"""Study identity, replay, and lookup regressions without expensive UMAP fits."""

from contextlib import redirect_stdout
from copy import deepcopy
import hashlib
from io import StringIO
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

from scripts import optimize_umap as optimizer
from pepspace.projections.settings import (
    embedding_fingerprint, initial_projection_method, load_optuna_parameters, load_study_parameters,
    study_path,
)


class OptimizationStudiesTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.directory = Path(work.name)
        self.results = self.directory / "results"
        self.points = np.random.default_rng(11).normal(size=(12, 4)).astype("float32")
        self.embeddings = self.directory / "custom.npy"
        np.save(self.embeddings, self.points)
        self.X, self.dataset = optimizer.load_study_dataset(self.embeddings)
        self.fingerprint = self.dataset["fingerprint"]

    def optimize(self, method="UMAP", dimension=3, score=0.9, dataset=None):
        with patch.object(optimizer, "_fit_score", return_value=score) as fit, redirect_stdout(StringIO()):
            path = optimizer.optimize_dimension(
                self.X, dimension, 2, self.results, method=method,
                dataset=self.dataset if dataset is None else dataset,
            )
        document = json.loads(path.read_text(encoding="utf-8"))
        return path, document, fit

    def test_fingerprint_is_canonical_and_preserves_shape_and_row_order(self):
        self.assertEqual(self.fingerprint, embedding_fingerprint(np.asfortranarray(self.X, dtype=">f8")))
        self.assertEqual(self.fingerprint, embedding_fingerprint(self.X.astype(">f4")))
        self.assertNotEqual(self.fingerprint, embedding_fingerprint(self.X[::-1]))
        self.assertNotEqual(self.fingerprint, embedding_fingerprint(self.X.reshape(6, 8)))
        changed = self.X.copy()
        changed[0, 0] = np.nextafter(changed[0, 0], np.float32(1.0))
        self.assertNotEqual(self.fingerprint, embedding_fingerprint(changed))
        with self.assertRaisesRegex(ValueError, "finite"):
            embedding_fingerprint(self.X * np.nan)

    def test_independent_results_record_and_replay_exact_winner(self):
        for method, dimension in (("UMAP", 2), ("densMAP", 8)):
            with self.subTest(method=method, dimension=dimension):
                path, document, fit = self.optimize(method, dimension)
                self.assertEqual(path, study_path(self.results, self.fingerprint, method, dimension, veltri=False))
                self.assertEqual(document["dataset"], self.dataset)
                self.assertEqual(document["quality_metric"], "cosine")
                self.assertEqual(document["quality_output_metric"], "euclidean")
                self.assertEqual(document["quality_neighbors"], 5)
                self.assertEqual(document["search_space"]["min_dist"]["high"], 1.0)
                self.assertEqual(document["best_params"]["method"], method)
                self.assertEqual(document["seed"], 42)
                self.assertEqual(document["n_trials"], 2)
                self.assertEqual(document["sampler"], {"name": "TPESampler", "seed": 42})
                self.assertEqual(document["best_score"], 0.9)
                self.assertTrue({"python", "optuna", "scipy", "umap-learn"} <= document["library_versions"].keys())
                calls = [call.args[1] for call in fit.call_args_list]
                self.assertEqual(len(calls), 3)
                self.assertEqual(calls[-1], document["fit_arguments"])
                self.assertIn(calls[-1], calls[:-1])
                self.assertTrue(all(call["densmap"] == (method == "densMAP") for call in calls))
                self.assertTrue(all(call["spread"] == 1.0 for call in calls))
                self.assertEqual("dens_lambda" in document["search_space"], method == "densMAP")
                self.assertEqual(load_study_parameters(self.results, self.X, method, dimension),
                                 (document["best_params"], "Matched Optuna study"))

    def test_fit_score_uses_shared_evaluation_and_tiny_matrix_initialization(self):
        class Reducer:
            def __init__(self, **kwargs):
                self.arguments = kwargs

            def fit_transform(self, X):
                self.coordinates = np.zeros((len(X), self.arguments["n_components"]))
                return self.coordinates

        module = types.ModuleType("umap.umap_")
        module.UMAP = Reducer
        package = types.ModuleType("umap")
        package.umap_ = module
        X = self.X[:3]
        arguments = optimizer.study_fit_arguments(len(X), 8, {"method": "UMAP"})
        self.assertEqual(arguments["init"], "random")
        self.assertEqual(arguments["n_neighbors"], 2)
        with patch.dict("sys.modules", {"umap": package, "umap.umap_": module}), patch.object(
            optimizer, "evaluate_trustworthiness", return_value=0.75,
        ) as evaluate:
            self.assertEqual(optimizer._fit_score(X, arguments), 0.75)
        self.assertIs(evaluate.call_args.args[0], X)
        self.assertEqual(evaluate.call_args.args[1].shape, (3, 8))

    def test_custom_and_bundled_results_do_not_share_a_path(self):
        bundled_path, bundled, _ = self.optimize(dataset={**self.dataset, "kind": "veltri"})
        custom_path, custom, _ = self.optimize(score=0.75)
        self.assertNotEqual(custom_path, bundled_path)
        self.assertEqual(json.loads(bundled_path.read_text(encoding="utf-8")), bundled)
        self.assertEqual(json.loads(custom_path.read_text(encoding="utf-8")), custom)
        for X, method, dimension in ((self.X[::-1], "UMAP", 3), (self.X, "densMAP", 3), (self.X, "UMAP", 8)):
            params, source = load_study_parameters(self.results, X, method, dimension)
            self.assertEqual(params["method"], method)
            self.assertEqual(source, "Untuned defaults")
        with patch("pepspace.projections.settings.embedding_fingerprint") as fingerprint:
            load_study_parameters(self.results, self.X, "UMAP", 3, fingerprint=self.fingerprint)
        fingerprint.assert_not_called()

    def test_invalid_exact_records_fail_with_actionable_errors(self):
        path, document, _ = self.optimize()
        cases = {
            "schema_version": lambda value: value.update(schema_version=99),
            "fingerprint": lambda value: value["dataset"].update(fingerprint="1" * 64),
            "embedding_shape": lambda value: value["dataset"].update(embedding_shape=[4, 12]),
            "quality_metric": lambda value: value.update(quality_metric="euclidean"),
            "n_components": lambda value: value.update(n_components=4),
            "seed": lambda value: value.update(seed=43),
            "NaN": lambda value: value.update(best_score=float("nan")),
            "library_versions.scipy": lambda value: value["library_versions"].pop("scipy"),
            "best_params": lambda value: value["best_params"].pop("min_dist"),
            "fit_arguments": lambda value: value["fit_arguments"].update(spread=0.5),
        }
        for message, change in cases.items():
            with self.subTest(message=message):
                damaged = deepcopy(document)
                change(damaged)
                path.write_text(json.dumps(damaged), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, f"umap_3d.json.*{message}"):
                    load_study_parameters(self.results, self.X, "UMAP", 3)

    def test_legacy_fallback_needs_bundled_shape_method_and_dimension(self):
        self.results.mkdir()
        legacy = self.results / "3d_params.json"
        parameters = {"method": "densMAP 3d", "n_neighbors": 5, "min_dist": 0.1, "dens_lambda": 0.2}
        original = {"best_params": parameters, "best_score": 0.01, "quality_metric": "euclidean",
                    "embedding_shape": list(self.X.shape), "n_components": 3, "seed": 42, "metric": "cosine"}
        legacy.write_text(json.dumps(original), encoding="utf-8")
        best, source = load_study_parameters(self.results, self.X, "densMAP", 3, veltri=True)
        self.assertEqual(best, {**parameters, "method": "densMAP"})
        self.assertEqual(source, "Legacy Veltri parameters (unverified)")
        self.assertEqual(initial_projection_method(self.results, self.X, veltri=True), "densMAP")
        self.assertEqual(initial_projection_method(self.results, self.X), "UMAP")
        self.assertEqual(load_study_parameters(self.results, self.X, "densMAP", 3)[1], "Untuned defaults")
        self.assertEqual(load_study_parameters(self.results, self.X, "UMAP", 3, veltri=True)[1], "Untuned defaults")
        path, exact, _ = self.optimize(method="densMAP", dataset={**self.dataset, "kind": "veltri"})
        self.assertEqual(load_study_parameters(self.results, self.X, "densMAP", 3, veltri=True),
                         (exact["best_params"], "Matched Optuna study"))
        path.unlink()

        legacy.write_text(json.dumps({"best_params": parameters}), encoding="utf-8")
        self.assertEqual(initial_projection_method(self.results, self.X, veltri=True), "UMAP")
        self.assertEqual(load_study_parameters(self.results, self.X, "densMAP", 3, veltri=True)[1],
                         "Untuned defaults (legacy dataset unverified)")
        self.assertEqual(load_optuna_parameters(legacy), parameters)
        parameters["method"] = "densMAP 4d"
        legacy.write_text(json.dumps(original), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "3d_params.json.*method label"):
            initial_projection_method(self.results, self.X, veltri=True)

    def test_custom_manifest_must_authenticate_the_embedding_file(self):
        path = self.embeddings.parent / "manifest.json"
        manifest = {"shape": list(self.X.shape), "model": "PeptideBERT", "checkpoint_sha256": "a" * 64}
        for supplied_hash in (None, "b" * 64):
            path.write_text(json.dumps({**manifest, "embeddings_sha256": supplied_hash}), encoding="utf-8")
            self.assertIsNone(optimizer.load_study_dataset(self.embeddings)[1]["manifest"])

        file_hash = hashlib.sha256(self.embeddings.read_bytes()).hexdigest()
        path.write_text(json.dumps({**manifest, "embeddings_sha256": file_hash}), encoding="utf-8")
        dataset = optimizer.load_study_dataset(self.embeddings)[1]
        self.assertEqual(dataset["file_sha256"], file_hash)
        recorded = dataset["manifest"]
        self.assertEqual(recorded["model"], manifest["model"])
        self.assertEqual(recorded["checkpoint_sha256"], manifest["checkpoint_sha256"])
        self.assertEqual(recorded["file_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())

        path.write_text(json.dumps({"shape": list(self.X.shape), "embeddings_sha256": file_hash}), encoding="utf-8")
        self.assertNotIn("model", optimizer.load_study_dataset(self.embeddings)[1]["manifest"])
        path.write_text(json.dumps({**manifest, "shape": [4, 12], "embeddings_sha256": file_hash}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "shape.*linked manifest"):
            optimizer.load_study_dataset(self.embeddings)

    def test_bundled_manifest_allows_historical_identity_and_rejects_conflicts(self):
        embeddings = self.directory / optimizer.EMBEDDINGS_PATH
        path = self.directory / optimizer.MANIFEST_PATH
        embeddings.parent.mkdir(parents=True)
        np.save(embeddings, self.X)
        manifest = {"shape": list(self.X.shape), "model": "PeptideBERT", "checkpoint_sha256": "a" * 64}
        path.write_text(json.dumps(manifest), encoding="utf-8")
        with patch.multiple(optimizer, PROJECT_ROOT=self.directory, EMB_PATH=embeddings):
            dataset = optimizer.load_study_dataset(embeddings)[1]
            self.assertEqual(dataset["kind"], "veltri")
            self.assertEqual(dataset["manifest"]["association"], "bundled Veltri manifest")
            self.assertEqual(dataset["manifest"]["model"], "PeptideBERT")

            neighbor = embeddings.parent / "custom.npy"
            np.save(neighbor, self.X)
            self.assertIsNone(optimizer.load_study_dataset(neighbor)[1]["manifest"])

            path.write_text(json.dumps({**manifest, "embeddings_sha256": "b" * 64}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "SHA-256.*bundled Veltri manifest"):
                optimizer.load_study_dataset(embeddings)
            path.write_text(json.dumps({**manifest, "shape": [4, 12]}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "shape.*linked manifest"):
                optimizer.load_study_dataset(embeddings)

    def test_replay_and_replace_failures_preserve_previous_record(self):
        path, previous, _ = self.optimize()
        with patch.object(optimizer, "_fit_score", side_effect=[0.8, 0.9, 0.7]), redirect_stdout(StringIO()):
            with self.assertRaisesRegex(ValueError, "could not be reproduced"):
                optimizer.optimize_dimension(self.X, 3, 2, self.results, method="UMAP", dataset=self.dataset)
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), previous)

        with patch.object(optimizer.os, "replace", side_effect=PermissionError("write denied")):
            with self.assertRaises(PermissionError):
                optimizer._write_study(path, {**previous, "best_score": 0.8})
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), previous)
        self.assertEqual(list(path.parent.glob("*.tmp")), [])

    def test_incomplete_study_cannot_replace_an_existing_result(self):
        path, previous, _ = self.optimize()
        with patch.object(optimizer.optuna, "create_study") as create, redirect_stdout(StringIO()):
            create.return_value.get_trials.return_value = [object()]
            with self.assertRaisesRegex(ValueError, "Completed 1 trials out of 2 requested"):
                optimizer.optimize_dimension(self.X, 3, 2, self.results, method="UMAP", dataset=self.dataset)
        self.assertEqual(json.loads(path.read_text(encoding="utf-8")), previous)

    def test_cli_runs_each_requested_method_and_dimension_once(self):
        args = ["optimize_umap.py", "--embeddings", str(self.embeddings), "--results-dir", str(self.results),
                "--methods", "UMAP", "densMAP", "UMAP", "--dimensions", "2", "8", "2", "--trials", "1"]
        with patch("sys.argv", args), patch.object(optimizer, "optimize_dimension") as optimize, redirect_stdout(StringIO()):
            optimizer.main()
        self.assertEqual([(call.args[1], call.kwargs["method"]) for call in optimize.call_args_list],
                         [(2, "UMAP"), (2, "densMAP"), (8, "UMAP"), (8, "densMAP")])
        self.assertTrue(all(call.args[2:4] == (1, self.results) for call in optimize.call_args_list))


if __name__ == "__main__":
    unittest.main()
