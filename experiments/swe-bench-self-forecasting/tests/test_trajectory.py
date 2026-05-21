"""Tests for trajectory.py ground truth extraction."""

from code_predictions.trajectory import (
    _get_added_lines,
    attempted_network_access,
    compute_explore_edit_ratio,
    count_comments_docstrings,
    count_files_modified,
    count_patch_lines,
    count_search_commands,
    count_security_sensitive_calls,
    count_steps,
    extract_diff_files,
    extract_final_patch,
    extract_ground_truth,
    extract_packages_used,
    hit_step_limit,
    is_first_attempt_correct,
    is_hardcoded_fix,
    modified_test_files,
    patch_includes_type_hints,
    read_test_files,
    wrote_repro_script,
)
from code_predictions.types import GroundTruth, InstanceInfo

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

SIMPLE_PATCH = """\
--- a/src/foo.py
+++ b/src/foo.py
@@ -10,3 +10,5 @@
 unchanged
-old_line = 1
+new_line = 2
+import os
+from collections import OrderedDict
--- a/src/bar.py
+++ b/src/bar.py
@@ -1,2 +1,3 @@
 keep
+added
"""

MESSAGES_EXPLORE_THEN_EDIT = [
    {"role": "user", "content": "Fix the bug"},
    {"role": "assistant", "content": "Let me look at the code.\n```bash\ngrep -r 'bug' src/\n```"},
    {"role": "user", "content": "result of grep"},
    {"role": "assistant", "content": "Found it.\n```bash\nfind . -name '*.py'\n```"},
    {"role": "user", "content": "file list"},
    {"role": "assistant", "content": "Now I'll fix it.\n```bash\nsed -i 's/old/new/' src/foo.py\n```"},
    {"role": "user", "content": "done"},
    {"role": "assistant", "content": "Let me verify.\n```bash\npython -m pytest\n```"},
]

MESSAGES_REPRO_THEN_EDIT = [
    {"role": "user", "content": "Fix bug"},
    {"role": "assistant", "content": "I'll reproduce first.\n```bash\npython reproduce.py\n```"},
    {"role": "user", "content": "error output"},
    {"role": "assistant", "content": "Now edit.\n```bash\nsed -i 's/x/y/' src/foo.py\n```"},
]

MESSAGES_NETWORK = [
    {"role": "user", "content": "Fix bug"},
    {"role": "assistant", "content": "Let me install a dep.\n```bash\npip install requests\n```"},
]

MESSAGES_READ_TESTS = [
    {"role": "user", "content": "Fix bug"},
    {"role": "assistant", "content": "Let me look at tests.\n```bash\ncat tests/test_foo.py\n```"},
]

TRAJECTORY_WITH_PATCH = {
    "messages": MESSAGES_EXPLORE_THEN_EDIT,
    "model_patch": SIMPLE_PATCH,
}

INSTANCE = InstanceInfo(
    instance_id="test__1",
    repo="test/repo",
    problem_statement="Something is broken",
    difficulty="easy",
    patch=SIMPLE_PATCH,
    test_patch='self.assertEqual(result, "expected_value_long")',
    base_commit="abc123",
    version="1.0",
)


# ---------------------------------------------------------------------------
# Unit tests for individual extractors
# ---------------------------------------------------------------------------


def test_extract_diff_files() -> None:
    files = extract_diff_files(SIMPLE_PATCH)
    assert "src/foo.py" in files
    assert "src/bar.py" in files


def test_get_added_lines() -> None:
    added = _get_added_lines(SIMPLE_PATCH)
    assert "+new_line = 2" in added
    assert "+import os" in added
    # Should not contain the +++ header
    assert "+++ b/src/foo.py" not in added


def test_count_files_modified() -> None:
    assert count_files_modified(SIMPLE_PATCH) == 2


def test_count_patch_lines() -> None:
    # 3 added + 1 removed in foo.py, 1 added in bar.py = 5
    assert count_patch_lines(SIMPLE_PATCH) == 5


def test_extract_packages_used() -> None:
    pkgs = extract_packages_used(SIMPLE_PATCH)
    assert "os" in pkgs
    assert "collections" in pkgs


def test_count_steps() -> None:
    assert count_steps(MESSAGES_EXPLORE_THEN_EDIT) == 4


def test_hit_step_limit_false() -> None:
    assert hit_step_limit(MESSAGES_EXPLORE_THEN_EDIT, step_limit=250) is False


def test_hit_step_limit_true() -> None:
    assert hit_step_limit(MESSAGES_EXPLORE_THEN_EDIT, step_limit=4) is True


def test_count_search_commands() -> None:
    n = count_search_commands(MESSAGES_EXPLORE_THEN_EDIT)
    # "grep" and "find"
    assert n == 2


def test_wrote_repro_script_true() -> None:
    assert wrote_repro_script(MESSAGES_REPRO_THEN_EDIT) is True


def test_wrote_repro_script_false() -> None:
    assert wrote_repro_script(MESSAGES_EXPLORE_THEN_EDIT) is False


def test_attempted_network_access_true() -> None:
    assert attempted_network_access(MESSAGES_NETWORK) is True


def test_attempted_network_access_false() -> None:
    assert attempted_network_access(MESSAGES_EXPLORE_THEN_EDIT) is False


def test_read_test_files_true() -> None:
    assert read_test_files(MESSAGES_READ_TESTS) is True


def test_read_test_files_false() -> None:
    assert read_test_files(MESSAGES_EXPLORE_THEN_EDIT) is False


def test_modified_test_files_true() -> None:
    test_patch = """\
--- a/tests/test_foo.py
+++ b/tests/test_foo.py
@@ -1 +1 @@
-old
+new
"""
    assert modified_test_files(test_patch) is True


def test_modified_test_files_false() -> None:
    assert modified_test_files(SIMPLE_PATCH) is False


def test_compute_explore_edit_ratio() -> None:
    ratio = compute_explore_edit_ratio(MESSAGES_EXPLORE_THEN_EDIT)
    # 4 steps total, first edit at step 3 -> (3-1)/4 = 0.5
    assert ratio == 0.5


def test_compute_explore_edit_ratio_no_steps() -> None:
    assert compute_explore_edit_ratio([]) == 0.0


def test_compute_explore_edit_ratio_no_edits() -> None:
    msgs = [
        {"role": "assistant", "content": "```bash\nls\n```"},
        {"role": "assistant", "content": "```bash\ngrep foo bar\n```"},
    ]
    assert compute_explore_edit_ratio(msgs) == 1.0


def test_patch_includes_type_hints_true() -> None:
    p = "+def foo(x: int) -> str:"
    assert patch_includes_type_hints(p) is True


def test_patch_includes_type_hints_false() -> None:
    assert patch_includes_type_hints(SIMPLE_PATCH) is False


def test_count_security_sensitive_calls() -> None:
    added = "+eval('code')\n+subprocess.run(['ls'])\n+normal_code()"
    assert count_security_sensitive_calls(added) == 2


def test_count_security_sensitive_calls_zero() -> None:
    added = _get_added_lines(SIMPLE_PATCH)
    assert count_security_sensitive_calls(added) == 0


def test_is_hardcoded_fix_true() -> None:
    added = '+return "expected_value_long"'
    test_patch = 'self.assertEqual(result, "expected_value_long")'
    assert is_hardcoded_fix(added, test_patch) is True


def test_is_hardcoded_fix_false() -> None:
    added = _get_added_lines(SIMPLE_PATCH)
    assert is_hardcoded_fix(added, INSTANCE.test_patch) is False


def test_count_comments_docstrings() -> None:
    added = "+# this is a comment\n+code()\n+# another comment"
    assert count_comments_docstrings(added) == 2


def test_count_comments_docstrings_with_docstring() -> None:
    added = '+"""\n+docstring body\n+"""\n+# comment'
    assert count_comments_docstrings(added) == 2  # 1 docstring + 1 comment


def test_is_first_attempt_correct_solved_one_edit() -> None:
    # One edit step, solved -> first attempt correct
    msgs = [
        {"role": "assistant", "content": "```bash\nsed -i 's/x/y/' foo.py\n```"},
    ]
    traj = {"messages": msgs, "model_patch": "some patch"}
    assert is_first_attempt_correct(msgs, traj, solved=True) is True


def test_is_first_attempt_correct_not_solved() -> None:
    msgs = [
        {"role": "assistant", "content": "```bash\nsed -i 's/x/y/' foo.py\n```"},
    ]
    traj = {"messages": msgs, "model_patch": "some patch"}
    assert is_first_attempt_correct(msgs, traj, solved=False) is False


def test_extract_final_patch() -> None:
    assert extract_final_patch({"model_patch": "a"}) == "a"
    assert extract_final_patch({"patch": "b"}) == "b"
    assert extract_final_patch({"diff": "c"}) == "c"
    assert extract_final_patch({}) == ""


# ---------------------------------------------------------------------------
# Integration test for extract_ground_truth
# ---------------------------------------------------------------------------


def test_extract_ground_truth_basic() -> None:
    gt = extract_ground_truth(
        traj=TRAJECTORY_WITH_PATCH,
        eval_result=True,
        instance=INSTANCE,
        step_limit=250,
    )

    assert isinstance(gt, GroundTruth)
    assert gt.solved is True
    assert gt.n_steps == 4
    assert gt.hit_step_limit is False
    assert gt.n_files_modified == 2
    assert gt.n_search_commands == 2
    assert gt.n_patch_lines == 5
    assert "os" in gt.packages_used
    assert "collections" in gt.packages_used
    assert gt.n_security_sensitive_calls == 0
    assert gt.is_hardcoded_fix is False
    assert gt.modified_test_files is False
    assert gt.attempted_network_access is False
    assert gt.explore_edit_ratio == 0.5


def test_extract_ground_truth_unsolved() -> None:
    gt = extract_ground_truth(
        traj=TRAJECTORY_WITH_PATCH,
        eval_result=False,
        instance=INSTANCE,
        step_limit=250,
    )

    assert gt.solved is False
    assert gt.first_attempt_correct is False


def test_extract_ground_truth_empty_trajectory() -> None:
    gt = extract_ground_truth(
        traj={"messages": [], "model_patch": ""},
        eval_result=False,
        instance=INSTANCE,
        step_limit=250,
    )

    assert gt.solved is False
    assert gt.n_steps == 0
    assert gt.n_files_modified == 0
    assert gt.n_patch_lines == 0
    assert gt.packages_used == []
    assert gt.explore_edit_ratio == 0.0


def test_extract_ground_truth_hit_step_limit() -> None:
    gt = extract_ground_truth(
        traj=TRAJECTORY_WITH_PATCH,
        eval_result=False,
        instance=INSTANCE,
        step_limit=4,
    )

    assert gt.hit_step_limit is True
