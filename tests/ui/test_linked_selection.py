"""Selection transitions with a plain dictionary in place of Streamlit state."""

import unittest

import numpy as np

from pepspace.ui.linked_selection import LinkedSelection


class LinkedSelectionTests(unittest.TestCase):
    def setUp(self):
        self.state = {}
        self.selection = LinkedSelection(self.state, dataset_revision="dataset", plot_revision="2d-fit")
        self.coordinates = np.array([[0., 1.], [2., 3.], [4., 5.]])
        self.visible = [True, True, True]

    def test_dataset_revision_resets_rows_bounds_and_gesture_history(self):
        event_key = ("globe-fit", 1)
        self.selection.apply_2d([1], self.visible, self.coordinates)
        self.selection.apply_globe([1], self.visible, event_key=event_key, clear_all=False)
        self.assertIsNotNone(self.selection.bounds)

        selection = LinkedSelection(self.state, dataset_revision="replacement", plot_revision="2d-fit")
        self.assertEqual(selection.rows, [])
        self.assertIsNone(selection.bounds)
        self.assertEqual(selection.revision, (0, 0))
        self.assertTrue(selection.apply_globe([2], self.visible, event_key=event_key, clear_all=False))
        self.assertTrue(selection.apply_2d([1], self.visible, self.coordinates))
        self.assertEqual(selection.rows, [1])

    def test_plot_revision_drops_bounds_and_keeps_selected_rows(self):
        self.selection.apply_2d([0, 2], self.visible, self.coordinates)
        self.assertIsNotNone(self.selection.bounds)
        revision = self.selection.revision

        selection = LinkedSelection(self.state, dataset_revision="dataset", plot_revision="updated-fit")
        self.assertEqual(selection.rows, [0, 2])
        self.assertIsNone(selection.bounds)
        self.assertEqual(selection.revision, revision)
        self.assertFalse(selection.apply_2d([], self.visible, self.coordinates))
        self.assertEqual(selection.rows, [0, 2])

    def test_2d_ignores_empty_state_until_a_fresh_gesture(self):
        self.selection.record_2d_gesture()
        self.assertTrue(self.selection.apply_2d([1], self.visible, self.coordinates))
        bounds = self.selection.bounds
        revision = self.selection.revision

        self.assertFalse(self.selection.apply_2d([], self.visible, self.coordinates))
        self.assertEqual(self.selection.rows, [1])
        self.assertEqual(self.selection.bounds, bounds)
        self.assertEqual(self.selection.revision, revision)

        self.selection.record_2d_gesture()
        self.assertTrue(self.selection.apply_2d([], self.visible, self.coordinates))
        self.assertEqual(self.selection.rows, [])
        self.assertIsNone(self.selection.bounds)

    def test_fresh_session_accepts_an_unspecified_dataset_revision(self):
        selection = LinkedSelection({}, dataset_revision=None, plot_revision="2d-fit")
        selection.record_2d_gesture()
        self.assertTrue(selection.apply_2d([0], self.visible, self.coordinates))
        self.assertEqual(selection.rows, [0])

    def test_rows_are_a_snapshot(self):
        self.selection.apply_2d([0], self.visible, self.coordinates)
        revision = self.selection.revision

        rows = self.selection.rows
        rows.append(2)
        self.assertEqual(self.selection.rows, [0])
        self.assertEqual(self.selection.revision, revision)
        self.assertTrue(self.selection.apply_globe(rows, self.visible, event_key=("globe-fit", 1), clear_all=False))
        self.assertEqual(self.selection.rows, [0, 2])
        self.assertEqual(self.selection.revision, (0, 2))

    def test_globe_empty_gesture_preserves_hidden_rows_and_explicit_clear_removes_them(self):
        self.selection.apply_2d([0, 1], self.visible, self.coordinates)
        filtered = [False, True, True]
        self.assertTrue(self.selection.apply_globe([], filtered, event_key=("globe-fit", 1), clear_all=False))
        self.assertEqual(self.selection.rows, [0])
        self.assertIsNone(self.selection.bounds)
        self.assertFalse(self.selection.apply_globe([2], filtered, event_key=("globe-fit", 1), clear_all=False))
        self.assertEqual(self.selection.rows, [0])
        self.assertTrue(self.selection.apply_globe([], filtered, event_key=("globe-fit", 2), clear_all=True))
        self.assertEqual(self.selection.rows, [])

    def test_filtered_gesture_preserves_valid_hidden_rows_and_drops_invalid_rows(self):
        self.state["selected_indices"] = [-1, 0, 1, 3]
        filtered = [False, True, True]
        self.assertEqual(self.selection.hidden_rows(filtered), [0])

        self.selection.record_2d_gesture()
        self.assertTrue(self.selection.apply_2d([2], filtered, self.coordinates))
        self.assertEqual(self.selection.rows, [0, 2])

    def test_restore_drops_out_of_range_rows_and_invalidates_bounds(self):
        self.selection.apply_2d([0, 2], self.visible, self.coordinates)
        self.state["selected_indices"].insert(0, -1)

        selection = LinkedSelection(self.state, dataset_revision="dataset", plot_revision="2d-fit", row_count=2)
        self.assertEqual(selection.rows, [0])
        self.assertIsNone(selection.bounds)
        self.assertEqual(selection.revision, (0, 2))
