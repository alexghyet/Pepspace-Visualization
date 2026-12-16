"""Keep one selection of dataset rows across both plots and exports."""


SELECTION_DRAG_MODES = {"box": "select", "lasso": "lasso", "pan": "pan"}


class LinkedSelection:
    def __init__(self, state, *, dataset_revision, plot_revision, row_count=None):
        self._state = state
        self._dataset_revision = dataset_revision
        if state.get("selection_dataset_revision") != dataset_revision:
            state.pop("selected_indices", None)
            state.pop("selected_bbox", None)
            state.pop("last_2d_selection", None)
            state.pop("last_globe_event", None)
            state["selection_generation"] = 0
            state["selection_dataset_revision"] = dataset_revision
        elif state.get("plot_revision") != plot_revision:
            state.pop("selected_bbox", None)
        state["plot_revision"] = plot_revision
        if row_count is not None:
            valid_rows = [row for row in self.rows if 0 <= row < row_count]
            if self._replace_rows(valid_rows):
                state.pop("selected_bbox", None)

    @property
    def rows(self):
        return list(self._state.get("selected_indices", ()))

    @property
    def bounds(self):
        return self._state.get("selected_bbox")

    @property
    def epoch(self):
        return self._state.get("selection_epoch", 0)

    @property
    def revision(self):
        return self.epoch, self._state.get("selection_generation", 0)

    def hidden_rows(self, visible):
        return [row for row in self.rows if 0 <= row < len(visible) and not visible[row]]

    def record_2d_gesture(self):
        # Streamlit can report empty chart state when selectedpoints changes
        # the figure spec. Only a selection callback advances the gesture counter.
        self._state["selection_2d_event"] = self._state.get("selection_2d_event", 0) + 1

    def apply_2d(self, rows, visible, coordinates):
        """Apply a fresh Plotly gesture and report whether the selected rows changed."""
        state = self._state
        gesture = (self._dataset_revision, self.epoch, state.get("selection_2d_event", 0))
        if state.get("last_2d_selection") == gesture:
            return False
        state["last_2d_selection"] = gesture

        visible_rows = self._visible_rows(rows, visible)
        if visible_rows:
            selected_coordinates = coordinates[sorted(visible_rows)]
            x_min, y_min = selected_coordinates.min(axis=0)
            x_max, y_max = selected_coordinates.max(axis=0)
            state["selected_bbox"] = {
                "x_min": round(float(x_min), 4),
                "x_max": round(float(x_max), 4),
                "y_min": round(float(y_min), 4),
                "y_max": round(float(y_max), 4),
            }
        else:
            state.pop("selected_bbox", None)
        return self._replace_visible(visible_rows, visible)

    def apply_globe(self, rows, visible, *, event_key, clear_all):
        """Apply a validated globe gesture and report whether the selected rows changed."""
        if self._state.get("last_globe_event") == event_key:
            return False
        self._state["last_globe_event"] = event_key

        if clear_all and not rows:
            changed = self._replace_rows([])
        else:
            changed = self._replace_visible(self._visible_rows(rows, visible), visible)
        if changed:
            self._state.pop("selected_bbox", None)
        return changed

    def clear(self):
        self._state.pop("selected_indices", None)
        self._state.pop("selected_bbox", None)
        self._state["selection_epoch"] = self.epoch + 1

    def restore(self, rows, bounds):
        """Restore a saved selection before processing fresh chart gestures."""
        self.clear()
        self._replace_rows(rows)
        if bounds is not None:
            self._state["selected_bbox"] = bounds
        self._state["last_2d_selection"] = (
            self._dataset_revision, self.epoch, self._state.get("selection_2d_event", 0),
        )

    @staticmethod
    def _visible_rows(rows, visible):
        return {row for row in rows if 0 <= row < len(visible) and visible[row]}

    def _replace_visible(self, rows, visible):
        return self._replace_rows(sorted(rows.union(self.hidden_rows(visible))))

    def _replace_rows(self, rows):
        if rows == self.rows:
            return False
        self._state["selected_indices"] = rows
        self._state["selection_generation"] = self._state.get("selection_generation", 0) + 1
        return True
