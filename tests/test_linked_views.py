"""App rerun regressions with isolated files and inexpensive projections."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from joblib import hash as joblib_hash
import numpy as np
import pandas as pd
import streamlit as st
from streamlit.testing.v1 import AppTest

from test_reference_workflow import example_manifest
from utils.projection_settings import projection_arguments, projection_defaults


PROJECT_ROOT = Path(__file__).resolve().parents[1]


class LinkedViewTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.embeddings = np.random.default_rng(17).normal(size=(12, 8)).astype("float32")
        self.metadata = pd.DataFrame({
            "id": [f"peptide-{index}" for index in range(12)],
            "sequence": [f"AAK{index}" for index in range(12)],
            "label": ["test"] * 12,
            "is_amp": [index % 2 == 0 for index in range(12)],
        })
        self.embedding_path = self.root / "embeddings/veltri_peptidebert_sol_v2/veltri_embeddings.npy"
        self.metadata_path = self.root / "embeddings/veltri_peptidebert_sol_v2/veltri_metadata.csv"
        self.embedding_path.parent.mkdir(parents=True)
        self.write_dataset()
        (self.embedding_path.parent / "manifest.json").write_text(json.dumps(example_manifest()), encoding="utf8")
        parameter_directory = self.root / "optuna_results"
        parameter_directory.mkdir()
        for dimensions, neighbors, distance in ((2, 6, .15), (3, 4, .05), (8, 10, .75)):
            (parameter_directory / f"{dimensions}d_params.json").write_text(json.dumps({
                "best_params": {"n_neighbors": neighbors, "min_dist": distance, "method": "UMAP"},
                "embedding_shape": list(self.embeddings.shape),
            }), encoding="utf8")

        self.payloads = []
        self.figures = []
        self.projection_calls = []
        self.native_event = None
        self.plotly_points = []
        self.chart_states = {}
        self.chart_identity = None
        real_chart = st.plotly_chart

        def projection(points, query=None, *, n_components, **settings):
            self.projection_calls.append((n_components, settings.copy()))
            if query is not None:
                points = np.vstack([points, query])
            return points[:, :n_components] * (1 + settings["min_dist"]), 0., 0., True

        def chart(figure, *args, **kwargs):
            self.figures.append(figure)
            real_chart(figure, *args, **kwargs)
            # Streamlit 1.53 includes the figure spec in the widget identity,
            # even with a key: changing selectedpoints creates empty state.
            self.chart_identity = (kwargs.get("key"), figure.to_json())
            return SimpleNamespace(selection={"points": self.chart_states.get(self.chart_identity, [])})

        def globe(payload):
            self.payloads.append(payload)
            return self.native_event

        for name, replacement in (
            ("utils.embedding_runtime.get_umap_projection", projection),
            ("utils.reference_projection.get_reference_projection", projection),
            ("utils.globe_view.render_globe", globe),
            ("streamlit.plotly_chart", chart),
        ):
            mocked = patch(name, side_effect=replacement)
            mocked.start()
            self.addCleanup(mocked.stop)
        source = (PROJECT_ROOT / "app.py").read_text(encoding="utf8")
        original_root = "PROJECT_ROOT = Path(__file__).resolve().parent"
        self.assertIn(original_root, source)
        source = source.replace(original_root, f"PROJECT_ROOT = Path({str(self.root)!r})", 1)
        script_path = self.root / "app_test.py"
        script_path.write_text(source, encoding="utf8")
        self.app = AppTest.from_file(str(script_path), default_timeout=30).run()
        self.assert_selection([])

    def write_dataset(self):
        np.save(self.embedding_path, self.embeddings)
        self.metadata.to_csv(self.metadata_path, index=False)

    def widget(self, collection, label):
        return next(item for item in getattr(self.app, collection) if item.label == label)

    def assert_selection(self, expected):
        self.assertFalse(self.app.exception, [item.message for item in self.app.exception])
        self.assertEqual(self.app.session_state.filtered_state.get("selected_indices", []), expected)
        payload = self.payloads[-1]
        self.assertEqual(payload["selected_indices"], expected)
        self.assertIs(payload["selected_only"], True)
        self.assertEqual(len(payload["points"]), len(self.metadata))
        self.assertEqual([record["row_index"] for record in payload["metadata"]], list(range(12)))
        highlighted = sorted(
            int(trace.customdata[index][0])
            for trace in self.figures[-1].data
            for index in (trace.selectedpoints or [])
        )
        self.assertEqual(highlighted, expected)
        if expected:
            table = self.app.dataframe[0].value
            self.assertEqual(table["id"].tolist(), self.metadata.iloc[expected]["id"].tolist())
            self.assertEqual(table["is_amp"].tolist(), self.metadata.iloc[expected]["is_amp"].tolist())
        else:
            self.assertFalse(self.app.dataframe)

    def select_2d(self, indices):
        selected = set(indices)
        self.plotly_points = [
            {"customdata": values.tolist(), "x": float(trace.x[index]), "y": float(trace.y[index])}
            for trace in self.figures[-1].data
            for index, values in enumerate(trace.customdata)
            if int(values[0]) in selected
        ]
        self.app.session_state["selection_2d_event"] = (
            self.app.session_state.filtered_state.get("selection_2d_event", 0) + 1
        )
        self.chart_states[self.chart_identity] = self.plotly_points
        self.app.run()

    def select_native(self, indices, event_id):
        self.native_event = {
            "revision": self.payloads[-1]["selection_revision"],
            "event_id": event_id,
            "selected_indices": indices,
        }
        self.app.run()

    def test_2d_selection_filters_globe_and_survives_all_globe_dimensions(self):
        self.select_2d([1, 4, 9])
        self.assert_selection([1, 4, 9])
        original_settings = self.projection_calls[-2][1]
        self.assertEqual(original_settings["min_dist"], .15)
        original_xy = [np.column_stack((trace.x, trace.y)) for trace in self.figures[-1].data]
        for dimensions in range(4, 9):
            with self.subTest(dimensions=dimensions):
                self.widget("selectbox", "Sphere Dimensions (3D plot)").set_value(dimensions).run()
                self.assert_selection([1, 4, 9])
                self.assertEqual(self.projection_calls[-2], (2, original_settings))
                for trace, xy in zip(self.figures[-1].data, original_xy):
                    np.testing.assert_array_equal(np.column_stack((trace.x, trace.y)), xy)
        self.assertEqual(self.projection_calls[-1][1]["min_dist"], .75)

    def test_native_retained_stale_and_repeated_2d_events_do_not_lose_source_ids(self):
        self.select_2d([1, 4])
        self.assert_selection([1, 4])
        self.select_native([2, 7], "native-1")
        self.assert_selection([2, 7])
        self.widget("slider", "Point size").set_value(5).run()
        self.assert_selection([2, 7])
        self.select_2d([1, 4])
        self.assert_selection([1, 4])
        # The retained native event predates the fresh 2D gesture.
        self.app.run()
        self.assert_selection([1, 4])
        self.select_native([], "native-clear")
        self.assert_selection([])

    def test_globe_gesture_clears_2d_bounds_only_when_selected_rows_change(self):
        self.select_2d([1, 4])
        bounds_caption = "Bounds of the latest 2D selection."
        self.assertIn(bounds_caption, [item.value for item in self.app.caption])

        self.select_native([1, 4], "same-rows")
        self.assert_selection([1, 4])
        self.assertIn(bounds_caption, [item.value for item in self.app.caption])
        self.widget("button", "Save 2D Selection").click().run()
        saved = next((self.root / "selections").glob("2d_selection_*.json"))
        coordinates = (self.embeddings[:, :2] * 1.15)[[1, 4]]
        x_min, y_min = coordinates.min(axis=0)
        x_max, y_max = coordinates.max(axis=0)
        self.assertEqual(json.loads(saved.read_text())["bbox"], {
            "x_min": round(float(x_min), 4),
            "x_max": round(float(x_max), 4),
            "y_min": round(float(y_min), 4),
            "y_max": round(float(y_max), 4),
        })

        self.select_native([1, 7], "changed-rows")
        self.assert_selection([1, 7])
        self.assertNotIn(bounds_caption, [item.value for item in self.app.caption])

    def test_stale_persisted_rows_are_dropped_before_rendering(self):
        self.select_2d([1, 4])
        self.app.session_state["selected_indices"] = [-1, 1, 4, len(self.metadata)]
        self.app.run()

        self.assert_selection([1, 4])
        self.assertNotIn("Bounds of the latest 2D selection.", [item.value for item in self.app.caption])

    def test_display_controls_keep_selection_and_describe_actual_projection(self):
        self.select_2d([1, 4])
        original_settings = self.projection_calls[-2:]
        self.assertEqual(self.payloads[-1]["axis_labels"], ["UMAP 1", "UMAP 2", "UMAP 3"])
        for label, flag in (("Show axes", "show_axes"), ("Show hover labels", "show_hover_labels")):
            self.widget("checkbox", label).uncheck().run()
            self.assert_selection([1, 4])
            self.assertIs(self.payloads[-1][flag], False)
            self.assertEqual(self.projection_calls[-2:], original_settings)
        self.widget("selectbox", "Sphere Dimensions (3D plot)").set_value(8).run()
        self.assert_selection([1, 4])
        self.assertEqual(self.payloads[-1]["axis_labels"], ["Display PC 1", "Display PC 2", "Display PC 3"])

    def test_applying_settings_preserves_selection_but_new_dataset_clears_it(self):
        self.select_2d([0, 3])
        self.assert_selection([0, 3])
        self.widget("number_input", "min_dist").set_value(.2)
        self.widget("button", "Apply projection settings").click().run()
        self.assert_selection([0, 3])
        self.embeddings += .25
        self.metadata["id"] = self.metadata["id"].map(lambda value: value + "-replacement")
        self.write_dataset()
        self.plotly_points = []
        self.app.run()
        self.assert_selection([])
        self.assertEqual(self.payloads[-1]["metadata"][0]["id"], "peptide-0-replacement")

    def test_widgets_show_globe_study_defaults_and_apply_one_override_until_restored(self):
        self.select_2d([0, 3])
        self.assertEqual(self.widget("number_input", "min_dist").value, .05)
        self.widget("selectbox", "Sphere Dimensions (3D plot)").set_value(8).run()
        self.assertEqual(self.widget("number_input", "min_dist").value, .75)

        self.widget("number_input", "min_dist").set_value(.2)
        self.widget("button", "Apply projection settings").click().run()
        self.assertEqual([(dims, params["min_dist"]) for dims, params in self.projection_calls[-2:]], [(2, .2), (8, .2)])
        self.widget("selectbox", "Sphere Dimensions (3D plot)").set_value(3).run()
        self.assertEqual(self.widget("number_input", "min_dist").value, .2)
        self.assertEqual([(dims, params["min_dist"]) for dims, params in self.projection_calls[-2:]], [(2, .2), (3, .2)])

        self.widget("button", "Use study settings").click().run()
        self.assertEqual(self.widget("number_input", "min_dist").value, .05)
        self.assertEqual([(dims, params["min_dist"]) for dims, params in self.projection_calls[-2:]], [(2, .15), (3, .05)])
        self.assert_selection([0, 3])

    def test_holdout_quality_defaults_to_reference_and_combined_scope_is_descriptive(self):
        with patch("utils.embedding_runtime.get_trustworthiness", return_value=.8125) as score:
            self.widget("selectbox", "Choose workflow").set_value("Holdout demo").run()
            self.widget("number_input", "Held-out peptides").set_value(3).run()
            self.assertFalse(self.app.exception, [item.message for item in self.app.exception])
            self.assertFalse(self.app.error, [item.value for item in self.app.error])
            untuned = projection_arguments(projection_defaults(9))
            self.assertEqual(self.projection_calls[-2:], [(2, untuned), (3, untuned)])
            score.assert_not_called()

            self.widget("checkbox", "Calculate exact quality scores").check().run()
            scope = self.widget("radio", "Quality evaluation rows")
            self.assertEqual(scope.value, "Reference fit rows")
            self.assertEqual(scope.options, ["Reference fit rows", "Reference and new rows"])
            reference_calls = score.call_args_list
            self.assertEqual(len(reference_calls), 2)

            score.reset_mock()
            scope.set_value("Reference and new rows").run()
            combined_calls = score.call_args_list
            self.assertEqual(len(combined_calls), 2)
            for dimension, reference, combined in zip((2, 3), reference_calls, combined_calls):
                self.assertEqual(reference.kwargs, {})
                self.assertEqual(combined.kwargs, {})
                reference_X, reference_coordinates = reference.args
                combined_X, combined_coordinates = combined.args
                self.assertEqual(reference_X.shape, (9, 8))
                self.assertEqual(combined_X.shape, (12, 8))
                np.testing.assert_array_equal(reference_X, combined_X[:9])
                np.testing.assert_array_equal(reference_coordinates, combined_coordinates[:9])
                np.testing.assert_array_equal(combined_coordinates, combined_X[:, :dimension] * (1 + untuned["min_dist"]))

            captions = [item.value for item in self.app.caption]
            self.assertTrue(any("k=5" in text and "cosine" in text and "Euclidean" in text for text in captions))
            self.assertTrue(any("combined map" in text and "Study scores use only fit rows" in text for text in captions))

    def test_overlay_blocks_a_veltri_manifest_with_an_incorrect_row_count(self):
        manifest = {**example_manifest(), "shape": [11, 8]}
        (self.embedding_path.parent / "manifest.json").write_text(json.dumps(manifest), encoding="utf8")
        before = len(self.projection_calls)
        self.widget("selectbox", "Choose workflow").set_value("Project onto Veltri").run()
        self.assertTrue(any("manifest shape" in item.value for item in self.app.error))
        self.assertEqual(len(self.projection_calls), before)

    def test_clear_button_ignores_retained_2d_state_and_allows_same_region_again(self):
        self.select_2d([1, 4])
        self.assert_selection([1, 4])
        self.widget("button", "Clear Selection").click().run()
        self.assert_selection([])
        self.app.run()
        self.assert_selection([])
        self.select_2d([1, 4])
        self.assert_selection([1, 4])

    def test_saved_selections_include_source_identity_and_original_projection_coordinates(self):
        selected = [1, 4]
        self.select_2d(selected)
        self.widget("radio", "Point layout").set_value("Sphere surface").run()
        with patch("utils.embedding_runtime.get_trustworthiness", return_value=.8125):
            self.widget("checkbox", "Calculate exact quality scores").check().run()
            self.widget("button", "Save 2D Selection").click().run()
        self.assert_selection(selected)
        two_dimensional = json.loads(next((self.root / "selections").glob("2d_selection_*.json")).read_text())
        self.assertEqual(two_dimensional["quality_evaluation"]["point_layout"], "Sphere surface")
        self.assertEqual(two_dimensional["quality_evaluation"]["projection_dimensions"], 3)
        self.widget("checkbox", "Calculate exact quality scores").uncheck().run()
        self.widget("radio", "Point layout").set_value("Inside globe").run()
        self.widget("selectbox", "Sphere Dimensions (3D plot)").set_value(8).run()
        self.widget("button", "Save 3D Sphere Coordinates").click().run()
        self.assert_selection(selected)
        eight_dimensional = json.loads(next((self.root / "selections").glob("3d_sphere_8d_*.json")).read_text())

        expected_fingerprint = joblib_hash((np.load(self.embedding_path), pd.read_csv(self.metadata_path)))
        expected_ids = self.metadata.iloc[selected]["id"].tolist()
        for saved in (two_dimensional, eight_dimensional):
            self.assertEqual(saved["schema_version"], 2)
            self.assertEqual(saved["dataset"]["fingerprint"], expected_fingerprint)
            self.assertEqual(saved["dataset"]["embedding_shape"], [12, 8])
            self.assertEqual(saved["dataset"]["embedding_dtype"], "float32")
            self.assertEqual(saved["params"]["seed"], 42)
            self.assertEqual(saved["params"]["metric"], "cosine")
            self.assertEqual(saved["selected_row_indices"], selected)
            self.assertEqual(saved["selected_ids"], expected_ids)
            self.assertTrue({"numpy", "umap-learn", "scikit-learn"} <= saved["library_versions"].keys())
            self.assertEqual([row["row_index"] for row in saved["projection_coords"]], selected)
        self.assertEqual(two_dimensional["projection_dimensions"], 2)
        self.assertEqual(two_dimensional["params"]["n_neighbors"], 6)
        self.assertEqual(two_dimensional["params"]["min_dist"], .15)
        np.testing.assert_array_equal(
            [[row["UMAP1"], row["UMAP2"]] for row in two_dimensional["projection_coords"]],
            (self.embeddings[:, :2] * 1.15)[selected],
        )
        self.assertEqual(eight_dimensional["sphere_dims"], 8)
        self.assertEqual(eight_dimensional["params"]["n_neighbors"], 10)
        self.assertEqual(eight_dimensional["params"]["min_dist"], .75)
        np.testing.assert_array_equal(
            [row["coordinates"] for row in eight_dimensional["projection_coords"]],
            (self.embeddings * 1.75)[selected],
        )
        self.assertEqual([row["row_index"] for row in eight_dimensional["sphere_coords"]], selected)
        self.assertEqual([row["id"] for row in eight_dimensional["sphere_coords"]], expected_ids)
        np.testing.assert_array_equal(
            [[row["x"], row["y"], row["z"]] for row in eight_dimensional["sphere_coords"]],
            np.asarray(self.payloads[-1]["points"])[selected],
        )


if __name__ == "__main__":
    unittest.main()
