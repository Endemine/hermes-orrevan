"""Offline tests, run inside a Hermes checkout or environment:
python -m unittest discover -s tests -v"""

import importlib.util
import json
import pathlib
import unittest
from unittest import mock

SPEC = importlib.util.spec_from_file_location(
    "orrevan_provider", pathlib.Path(__file__).parents[1] / "__init__.py"
)
P = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(P)

ROW = {
    "id": "orrevan/new-model",
    "available": True,
    "context_length": 128000,
    "capabilities": {"reasoning": ["auto", "off", "low", "high"]},
}


class Response:
    def __init__(self, payload):
        self.body = json.dumps(payload).encode()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def read(self, _limit=-1):
        return self.body


class ProviderTest(unittest.TestCase):
    def setUp(self):
        P._live.clear()

    def test_effort_is_lowered_to_a_level_the_model_has(self):
        model = "orrevan/deepseek-v4.1-flash-unc"
        for wanted, sent in {"medium": "low", "minimal": "low", "high": "high", "ultra": "high", "none": "none"}.items():
            self.assertEqual(P.effort_for(model, {"effort": wanted}), sent)
        self.assertEqual(P.effort_for(model, {"enabled": False}), "none")
        self.assertIsNone(P.effort_for(model, None))
        self.assertIsNone(P.effort_for("unknown", {"effort": "high"}))

    def test_live_list_is_read_without_the_key(self):
        rows = [ROW, {**ROW, "id": "orrevan/offline", "available": False}, {"id": 5}, "x"]
        with mock.patch.object(P.urllib.request, "urlopen", return_value=Response({"data": rows})) as opened:
            self.assertEqual(P.orrevan.fetch_models(api_key="orv_secret"), ["orrevan/new-model"])
        self.assertNotIn("orv_secret", str(opened.call_args[0][0].header_items()))
        self.assertEqual(P.orrevan.get_model_context_length("orrevan/new-model"), 128000)
        self.assertEqual(P.orrevan.supported_reasoning_efforts("orrevan/new-model"), ("none", "low", "high"))

    def test_offline_keeps_the_built_in_list(self):
        with mock.patch.object(P.urllib.request, "urlopen", side_effect=OSError("offline")):
            self.assertIsNone(P.orrevan.fetch_models())
        self.assertEqual(P.orrevan.get_model_context_length(P.AUX_MODEL), 1_000_000)

    def test_missing_live_context_falls_back(self):
        P._live.update(P.parse_catalog({"data": [{**ROW, "id": P.AUX_MODEL, "context_length": None}]}))
        self.assertEqual(P.orrevan.get_model_context_length(P.AUX_MODEL), 1_000_000)


if __name__ == "__main__":
    unittest.main()
