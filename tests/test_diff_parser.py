"""Unit tests for unified diff parsing, line number tracking, and noise filtering."""

from pathlib import Path

from pr_sentinel.ingestion.diff_parser import (
    DiffFilterConfig,
    detect_language,
    load_patch_file,
    parse_hunks,
    parse_unified_diff,
)

SAMPLE_MULTI_FILE_DIFF = """\
diff --git a/src/app/auth.py b/src/app/auth.py
index 1111111..2222222 100644
--- a/src/app/auth.py
+++ b/src/app/auth.py
@@ -10,5 +10,7 @@ def verify_token(token: str) -> bool:
     if not token:
         return False
-    return token.startswith("v1_")
+    if token.startswith("v2_"):
+        return True
+    return token.startswith("v1_")
diff --git a/src/app/legacy.py b/src/app/legacy.py
deleted file mode 100644
index 3333333..0000000
--- a/src/app/legacy.py
+++ /dev/null
@@ -1,2 +0,0 @@
-def deprecated() -> None:
-    pass
\\ No newline at end of file
diff --git a/src/app/old_name.py b/src/app/new_name.py
similarity index 88%
rename from src/app/old_name.py
rename to src/app/new_name.py
index 4444444..5555555 100644
--- a/src/app/old_name.py
+++ b/src/app/new_name.py
@@ -1 +1 @@
-VALUE = 1
+VALUE = 2
diff --git a/poetry.lock b/poetry.lock
index 6666666..7777777 100644
--- a/poetry.lock
+++ b/poetry.lock
@@ -1,2 +1,3 @@
 [[package]]
 name = "httpx"
+version = "0.28.0"
diff --git a/assets/logo.png b/assets/logo.png
new file mode 100644
index 0000000..8888888
Binary files /dev/null and b/assets/logo.png differ
diff --git a/web/dist/app.min.js b/web/dist/app.min.js
new file mode 100644
index 0000000..9999999
--- /dev/null
+++ b/web/dist/app.min.js
@@ -0,0 +1 @@
+console.log("minified");
diff --git a/proto/events_pb2.py b/proto/events_pb2.py
index aaaaaaa..bbbbbbb 100644
--- a/proto/events_pb2.py
+++ b/proto/events_pb2.py
@@ -1 +1 @@
-DESCRIPTOR = "old"
+DESCRIPTOR = "new"
"""


def test_parse_unified_diff_tracks_status_line_numbers_and_filters_noise() -> None:
    files, filtered = parse_unified_diff(SAMPLE_MULTI_FILE_DIFF)

    assert [f.path for f in files] == [
        "src/app/auth.py",
        "src/app/legacy.py",
        "src/app/new_name.py",
    ]
    assert {f.path: f.filter_reason for f in filtered} == {
        "poetry.lock": "lockfile",
        "assets/logo.png": "binary",
        "web/dist/app.min.js": "vendored",
        "proto/events_pb2.py": "generated",
    }
    assert all(f.is_filtered and f.hunks == [] for f in filtered)

    auth_file = files[0]
    assert auth_file.status == "modified"
    assert auth_file.language == "python"
    assert auth_file.additions == 3
    assert auth_file.deletions == 1
    assert len(auth_file.hunks) == 1
    hunk = auth_file.hunks[0]
    assert hunk.section_heading == "def verify_token(token: str) -> bool:"
    assert hunk.old_start == 10
    assert hunk.new_start == 10
    assert hunk.deleted_lines == [12]
    assert hunk.added_lines == [12, 13, 14]
    assert auth_file.changed_new_line_ranges == [(12, 14)]

    deleted_file = files[1]
    assert deleted_file.status == "deleted"
    assert deleted_file.deletions == 2
    assert deleted_file.additions == 0
    assert deleted_file.hunks[0].deleted_lines == [1, 2]

    renamed_file = files[2]
    assert renamed_file.status == "renamed"
    assert renamed_file.old_path == "src/app/old_name.py"
    assert renamed_file.path == "src/app/new_name.py"
    assert renamed_file.hunks[0].old_count == 1
    assert renamed_file.hunks[0].new_count == 1
    assert renamed_file.changed_new_lines == [1]


def test_parse_unified_diff_handles_quoted_paths_with_spaces_and_pure_rename() -> None:
    diff_text = """\
diff --git "a/docs/my guide.md" "b/docs/my guide.md"
index 1111111..2222222 100644
--- "a/docs/my guide.md"
+++ "b/docs/my guide.md"
@@ -1,2 +1,3 @@
 # Guide
+Added line
 End
diff --git a/src/a.py b/src/b.py
similarity index 100%
rename from src/a.py
rename to src/b.py
"""
    files, filtered = parse_unified_diff(diff_text)
    assert filtered == []
    assert len(files) == 2
    assert files[0].path == "docs/my guide.md"
    assert files[0].language == "markdown"
    assert files[0].changed_new_lines == [2]
    assert files[1].status == "renamed"
    assert files[1].old_path == "src/a.py"
    assert files[1].path == "src/b.py"
    assert files[1].hunks == []


def test_filter_config_supports_oversized_and_custom_patterns() -> None:
    config = DiffFilterConfig(
        max_changed_lines_per_file=2,
        extra_ignore_patterns=["src/app/legacy.py"],
    )
    files, filtered = parse_unified_diff(SAMPLE_MULTI_FILE_DIFF, filter_config=config)
    assert [f.path for f in files] == ["src/app/new_name.py"]
    reasons = {f.path: f.filter_reason for f in filtered}
    assert reasons["src/app/auth.py"] == "oversized_diff"
    assert reasons["src/app/legacy.py"] == "custom_ignore:src/app/legacy.py"


def test_parse_hunks_handles_multiple_disjoint_ranges() -> None:
    patch = """\
@@ -1,3 +1,4 @@
 line1
+inserted2
 line2
 line3
@@ -20,2 +21,4 @@ def handler():
 keep
+added_a
+added_b
 end
"""
    hunks = parse_hunks(patch)
    assert len(hunks) == 2
    assert hunks[0].changed_new_line_ranges == [(2, 2)]
    assert hunks[1].changed_new_line_ranges == [(22, 23)]
    assert hunks[1].section_heading == "def handler():"


def test_detect_language_special_filenames() -> None:
    assert detect_language("infra/Dockerfile.prod") == "dockerfile"
    assert detect_language("Makefile") == "makefile"
    assert detect_language("src/main.py") == "python"
    assert detect_language("README.unknownext") is None


def test_load_patch_file(tmp_path: Path) -> None:
    patch_file = tmp_path / "feature.patch"
    patch_file.write_text(SAMPLE_MULTI_FILE_DIFF, encoding="utf-8")

    bundle = load_patch_file(patch_file)
    assert bundle.metadata.source == "patch_file"
    assert bundle.total_files_changed == 7
    assert len(bundle.files) == 3
    assert len(bundle.filtered_files) == 4
    assert len(bundle.python_files) == 3
