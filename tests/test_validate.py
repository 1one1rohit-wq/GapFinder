"""Unit tests for agent/validate.py — output file & JSON schema validation."""

import json

from agent import validate


def _json_bytes(obj) -> bytes:
    return json.dumps(obj).encode("utf-8")


class TestValidateOutputs:
    def test_missing_file(self):
        ok, errors = validate.validate_outputs({}, {"profile.json": ["n_rows"]})
        assert ok is False
        assert any("profile.json" in e for e in errors)

    def test_valid_profile(self):
        content = _json_bytes({"n_rows": 100, "columns": {"a": "int64"}, "warnings": []})
        ok, errors = validate.validate_outputs(
            {"profile.json": content}, {"profile.json": ["n_rows", "columns", "warnings"]}
        )
        assert ok is True, errors
        assert errors == []

    def test_missing_keys_reported(self):
        content = _json_bytes({"n_rows": 100})
        ok, errors = validate.validate_outputs(
            {"profile.json": content}, {"profile.json": ["n_rows", "columns"]}
        )
        assert ok is False
        assert any("columns" in e for e in errors)

    def test_bad_json(self):
        ok, errors = validate.validate_outputs(
            {"model_metrics.json": b"not json"}, {"model_metrics.json": ["models"]}
        )
        assert ok is False
        assert any("not valid JSON" in e for e in errors)

    def test_list_body_rejected(self):
        ok, errors = validate.validate_outputs(
            {"m.json": b"[1,2,3]"}, {"m.json": ["models"]}
        )
        assert ok is False
        assert any("JSON object" in e for e in errors)

    def test_csv_existence_only(self):
        ok, errors = validate.validate_outputs(
            {"predictions.csv": b"y_true,y_pred\n0,1\n"}, {"predictions.csv": []}
        )
        assert ok is True, errors

    def test_missing_csv(self):
        ok, errors = validate.validate_outputs({}, {"predictions.csv": []})
        assert ok is False
        assert any("missing" in e for e in errors)

    def test_nan_rejected(self):
        content = b'{"n_rows": NaN, "warnings": []}'
        ok, errors = validate.validate_outputs(
            {"profile.json": content}, {"profile.json": ["n_rows", "warnings"]}
        )
        assert ok is False
        assert any("non-finite" in e for e in errors)

    def test_nan_in_nested_list_rejected(self):
        content = b'{"metrics": [{"acc": Infinity}]}'
        ok, errors = validate.validate_outputs(
            {"model_metrics.json": content}, {"model_metrics.json": ["metrics"]}
        )
        assert ok is False
        assert any("non-finite" in e for e in errors)

    def test_finite_floats_accepted(self):
        content = _json_bytes({"n_rows": 100, "missing_rate": 0.042, "warnings": []})
        ok, errors = validate.validate_outputs(
            {"profile.json": content}, {"profile.json": ["n_rows", "missing_rate"]}
        )
        assert ok is True, errors


class TestFindNonfinite:
    def test_floats(self):
        out = validate._find_nonfinite({"a": float("nan")})
        assert len(out) == 1

    def test_ok_floats(self):
        out = validate._find_nonfinite({"a": 1.5, "b": [2.0, 3.0]})
        assert out == []


class TestMakeFileMap:
    def test_maps_to_outputs(self):
        assert validate.make_file_map({"a.csv": []}) == {"a.csv": "/outputs/a.csv"}