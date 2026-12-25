"""Privacy and payload bounds for live repair previews."""

import json

from agent import script_diff


def test_redacts_literals_comments_docstrings_and_fstrings():
    source = '''# customer-secret
"""customer-secret"""
row = ["customer-secret", 987654321, b"customer-secret"]
message = f"customer-secret {row}"
print(row)
'''
    preview = script_diff.preview(source)
    assert "customer-secret" not in preview
    assert "987654321" not in preview
    assert "print(row)" in preview
    assert "<redacted>" in preview


def test_each_repair_compares_to_original_and_is_json_serializable():
    original = script_diff.preview("broken()")
    first = script_diff.repair_diff(original, "first_fix()", 1)
    second = script_diff.repair_diff(original, "second_fix()", 2)
    assert "-broken()" in first["unified"]
    assert "-broken()" in second["unified"]
    assert "+second_fix()" in second["unified"]
    assert "first_fix" not in second["unified"]
    assert second["base_attempt"] == 0
    json.dumps(second)


def test_literal_only_changes_are_empty():
    diff = script_diff.repair_diff(script_diff.preview('x = "secret"'), 'x = "other"', 1)
    assert diff["unified"] == ""


def test_invalid_missing_and_oversized_source_is_withheld():
    for source in ("", "def (", "x" * (script_diff.MAX_SCRIPT_CHARS + 1)):
        assert script_diff.preview(source) is None
        diff = script_diff.repair_diff(script_diff.preview("ok()"), source, 1)
        assert diff["unavailable"]
        assert "unified" not in diff
    assert script_diff.repair_diff(None, "ok()", 1)["unavailable"]


def test_large_diff_is_bounded():
    source = "\n".join(f"variable_{i} = None" for i in range(2400))
    diff = script_diff.repair_diff(script_diff.preview("old()"), source, 1)
    assert diff["truncated"]
    assert len(diff["unified"]) <= script_diff.MAX_DIFF_CHARS
