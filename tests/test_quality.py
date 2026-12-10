"""Trustworthiness regressions for the shared evaluator and CLI cache warming."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from joblib import Memory
import numpy as np
from sklearn.manifold import trustworthiness

from scripts import precompute_projections
from utils import embedding_runtime as runtime


class QualityTests(unittest.TestCase):
    def test_unscaled_input_magnitudes_do_not_change_cosine_evaluation(self):
        angles = np.array([.03, .2, .6, 1.4, 2.1, 3.2, 5.0])
        coordinates = np.column_stack((np.cos(angles), np.sin(angles)))
        X = coordinates * np.array([1, 70, 1, 500, 2, 1, 410])[:, None]
        self.assertAlmostEqual(runtime.evaluate_trustworthiness(X, coordinates), 1.)
        self.assertLess(trustworthiness(X, coordinates, n_neighbors=3, metric="euclidean"), 1.)

    def test_evaluation_uses_fixed_k_in_both_small_and_larger_fits(self):
        generator = np.random.default_rng(53)
        for count, expected_k in ((3, 1), (8, 3), (12, 5)):
            with self.subTest(count=count):
                X = generator.normal(size=(count, 6))
                coordinates = generator.normal(size=(count, 2))
                expected = trustworthiness(X, coordinates, n_neighbors=expected_k, metric="cosine")
                self.assertEqual(runtime.evaluation_neighbors(count), expected_k)
                self.assertAlmostEqual(runtime.evaluate_trustworthiness(X, coordinates), expected)
        with self.assertRaisesRegex(ValueError, "three rows"):
            runtime.evaluate_trustworthiness(X[:2], coordinates[:2])

    def test_exact_cache_reuses_the_shared_score_and_separates_changed_coordinates(self):
        generator = np.random.default_rng(41)
        X = generator.normal(size=(12, 5))
        coordinates = generator.normal(size=(12, 2))
        expected = runtime.evaluate_trustworthiness(X, coordinates)
        with tempfile.TemporaryDirectory() as directory:
            cache = Memory(directory, verbose=0)
            with patch.object(runtime, "_exact_trustworthiness", cache.cache(runtime._exact_trustworthiness.func)), patch.object(
                runtime, "evaluate_trustworthiness", wraps=runtime.evaluate_trustworthiness,
            ) as evaluator:
                self.assertEqual(runtime.get_trustworthiness(X, coordinates), expected)
                self.assertEqual(runtime.get_trustworthiness(X.copy(), coordinates.copy()), expected)
                self.assertEqual(evaluator.call_count, 1)
                self.assertEqual(runtime.get_trustworthiness(X, coordinates[::-1]),
                                 trustworthiness(X, coordinates[::-1], n_neighbors=5, metric="cosine"))
                self.assertEqual(evaluator.call_count, 2)

    def test_cli_opt_in_warms_exact_quality_for_both_fits(self):
        X = np.random.default_rng(31).normal(size=(12, 8)).astype("float32")

        def fit(rows, *, n_components, **kwargs):
            self.assertEqual(kwargs["n_neighbors"], 9)
            return rows[:, :n_components], .25, .01, True

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "points.npy"
            np.save(path, X)
            override = root / "params.json"
            override.write_text(json.dumps({"best_params": {"n_neighbors": 9}}), encoding="utf-8")
            argv = ["precompute_projections.py", "--dimensions", "8", "--embeddings", str(path), "--params", str(override)]
            with patch.object(precompute_projections, "get_umap_projection", side_effect=fit), patch.object(
                precompute_projections, "get_trustworthiness", wraps=runtime.evaluate_trustworthiness,
            ) as score:
                with patch("sys.argv", argv), redirect_stdout(StringIO()):
                    precompute_projections.main()
                score.assert_not_called()
                with patch("sys.argv", [*argv, "--quality"]), redirect_stdout(StringIO()) as output:
                    precompute_projections.main()
        self.assertEqual(score.call_count, 2)
        for dimensions, call in zip((2, 8), score.call_args_list):
            self.assertEqual(call.kwargs, {})
            rows, coordinates = call.args
            np.testing.assert_array_equal(rows, X)
            np.testing.assert_array_equal(coordinates, X[:, :dimensions])
            expected = trustworthiness(X, X[:, :dimensions], n_neighbors=5, metric="cosine")
            self.assertIn(f"{dimensions}D exact trustworthiness: {expected:.4f}", output.getvalue())


if __name__ == "__main__":
    unittest.main()
