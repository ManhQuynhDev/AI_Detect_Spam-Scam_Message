import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


PROJECT_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_DIR))

import app
from Random_Forest import perdict_train_random_forest as predictor


class RandomForestAppReloadTests(unittest.TestCase):
    def setUp(self):
        self.previous_state = app.random_forest_state
        self.previous_signature = app.random_forest_artifact_signature
        app.random_forest_state = None
        app.random_forest_artifact_signature = None
        self.addCleanup(
            setattr,
            app,
            "random_forest_state",
            self.previous_state,
        )
        self.addCleanup(
            setattr,
            app,
            "random_forest_artifact_signature",
            self.previous_signature,
        )

    def test_reload_when_model_artifact_changes(self):
        with tempfile.TemporaryDirectory() as directory:
            model_path = Path(directory) / "model.joblib"
            config_path = Path(directory) / "model_config.json"
            model_path.write_bytes(b"first-model")
            config_path.write_text("first-config", encoding="utf-8")

            with (
                patch.object(predictor, "MODEL_PATH", model_path),
                patch.object(predictor, "CONFIG_PATH", config_path),
                patch.object(
                    predictor,
                    "load_model",
                    side_effect=["first-loaded-model", "reloaded-model"],
                ) as load_model,
            ):
                first_state = app.load_random_forest_state()
                cached_state = app.load_random_forest_state()
                model_path.write_bytes(b"updated-model-artifact")
                refreshed_state = app.load_random_forest_state()

            self.assertEqual(first_state[0], "first-loaded-model")
            self.assertIs(cached_state, first_state)
            self.assertEqual(refreshed_state[0], "reloaded-model")
            self.assertEqual(load_model.call_count, 2)


if __name__ == "__main__":
    unittest.main()
