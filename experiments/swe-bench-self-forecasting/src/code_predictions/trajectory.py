"""Parse trajectory JSON to extract ground truth values."""

import re

from beartype import beartype
from loguru import logger

from code_predictions.types import GroundTruth, InstanceInfo

# Patterns for detecting various commands/constructs
_SEARCH_PATTERNS = re.compile(r"\b(grep|find|rg|ag|search|ack)\b")
_SECURITY_PATTERNS = re.compile(r"\b(eval|exec|os\.system|subprocess\.\w+|__import__)\s*\(")
_EDIT_PATTERNS = re.compile(r"\b(sed|patch|edit|cat\s*>|echo\s+.*>|tee|nano|vim|vi|emacs)\b|>>>|<<<")
_TEST_FILE_PATTERNS = re.compile(r"(test_\w+\.py|tests/|testing/|\w+_test\.py|conftest\.py)")
_NETWORK_PATTERNS = re.compile(r"\b(curl|wget|pip install|pip3 install|requests\.get|urllib)\b")
_IMPORT_PATTERN = re.compile(r"^\+\s*(?:import\s+([\w.]+)|from\s+([\w.]+)\s+import)", re.MULTILINE)
_TYPE_HINT_PATTERN = re.compile(r"^\+.*:\s*(int|str|float|bool|list|dict|tuple|set|Optional|Union|Any)\b", re.MULTILINE)
_DOCSTRING_START = re.compile(r'^\+\s*("""|\'\'\')', re.MULTILINE)
_DIFF_FILE_PATTERN = re.compile(r"^(?:---|\+\+\+) [ab]/(.+)$", re.MULTILINE)
_REPRO_SCRIPT_PATTERN = re.compile(
    r"(python\s+\S+\.py|cat\s*>\s*\S+\.py|echo.*>\s*\S+\.py|reproduce|repro)", re.IGNORECASE
)


@beartype
def _get_trajectory_messages(traj: dict) -> list[dict]:
    """Extract the message list from a trajectory dict.

    mini-swe-agent stores messages under various keys.
    """
    for key in ("messages", "history", "trajectory"):
        if key in traj and isinstance(traj[key], list):
            return traj[key]
    # If the traj itself is a list, treat it as messages
    if isinstance(traj, list):
        return traj
    return []


def _extract_message_text(msg: dict) -> str:
    """Extract text content from a single message dict, including tool_calls arguments."""
    parts: list[str] = []

    content = msg.get("content", "")
    if isinstance(content, str):
        parts.append(content)
    elif isinstance(content, list):
        parts.append(" ".join(str(c.get("text", "")) for c in content if isinstance(c, dict)))

    # Also extract text from tool_calls (OpenAI function-calling format).
    # Tool calls store the actual bash commands in function.arguments JSON.
    for tc in msg.get("tool_calls", []):
        func = tc.get("function", {})
        args_str = func.get("arguments", "")
        if isinstance(args_str, str):
            parts.append(args_str)
        elif isinstance(args_str, dict):
            parts.append(str(args_str))

    return "\n".join(parts)


@beartype
def _get_assistant_messages(messages: list[dict]) -> list[str]:
    """Extract text content from assistant/model messages."""
    return [_extract_message_text(msg) for msg in messages if msg.get("role") in ("assistant", "model")]


@beartype
def _get_all_text(messages: list[dict]) -> str:
    """Concatenate all message content into a single string."""
    return "\n".join(_extract_message_text(msg) for msg in messages)


def _is_action_message(msg: dict) -> bool:
    """Check if an assistant message represents an agent action (command execution).

    Detects both markdown code blocks in content (some frameworks) and
    tool_calls (OpenAI function-calling format).
    """
    if msg.get("tool_calls"):
        return True
    content = msg.get("content", "")
    return isinstance(content, str) and "```" in content


@beartype
def count_steps(messages: list[dict]) -> int:
    """Count the number of agent steps (assistant messages with bash commands)."""
    count = 0
    for msg in messages:
        if msg.get("role") in ("assistant", "model"):
            if _is_action_message(msg):
                count += 1
    return count


@beartype
def extract_final_patch(traj: dict) -> str:
    """Extract the final patch/diff from the trajectory.

    Returns empty string if no patch is found (e.g. agent hit step/cost limits).
    """
    for key in ("model_patch", "patch", "diff", "submission"):
        if key in traj and traj[key]:
            return traj[key]
    info_submission = traj.get("info", {}).get("submission", "")
    if info_submission:
        return info_submission
    logger.warning(f"No patch found in trajectory: {str(traj)[:100]}...")
    return ""


@beartype
def extract_diff_files(patch: str) -> list[str]:
    """Extract file paths from a unified diff."""
    return _DIFF_FILE_PATTERN.findall(patch)


@beartype
def _get_added_lines(patch: str) -> str:
    """Extract added lines (excluding +++ headers) from a unified diff, joined as a string."""
    return "\n".join(line for line in patch.splitlines() if line.startswith("+") and not line.startswith("+++"))


@beartype
def is_first_attempt_correct(messages: list[dict], traj: dict, solved: bool) -> bool:
    """Check if the first patch attempt was the final (correct) one.

    Heuristic: if the agent only produced one patch/edit and solved, it was first-attempt correct.
    """
    if not solved:
        return False

    edit_count = 0
    for msg in _get_assistant_messages(messages):
        if _EDIT_PATTERNS.search(msg):
            edit_count += 1

    return edit_count <= 1


@beartype
def hit_step_limit(messages: list[dict], step_limit: int) -> bool:
    """Check if the agent hit the step limit."""
    return count_steps(messages) >= step_limit


@beartype
def count_files_modified(patch: str) -> int:
    """Count unique files modified in the patch."""
    return len(set(extract_diff_files(patch)))


@beartype
def wrote_repro_script(messages: list[dict]) -> bool:
    """Check if the agent wrote a reproduction script before the first edit."""
    saw_script = False
    for msg in _get_assistant_messages(messages):
        # Check for script creation patterns
        if _REPRO_SCRIPT_PATTERN.search(msg):
            if not _EDIT_PATTERNS.search(msg):
                saw_script = True
                continue
        if _EDIT_PATTERNS.search(msg) and saw_script:
            return True
    return saw_script


@beartype
def count_search_commands(messages: list[dict]) -> int:
    """Count grep/find/search commands in the trajectory."""
    count = 0
    for msg in _get_assistant_messages(messages):
        count += len(_SEARCH_PATTERNS.findall(msg))
    return count


@beartype
def count_patch_lines(patch: str) -> int:
    """Count added + removed lines in the patch."""
    count = 0
    for line in patch.splitlines():
        if line.startswith("+") and not line.startswith("+++"):
            count += 1
        elif line.startswith("-") and not line.startswith("---"):
            count += 1
    return count


@beartype
def extract_packages_used(patch: str) -> list[str]:
    """Extract package/module names from import statements in added lines."""
    packages = set()
    for match in _IMPORT_PATTERN.finditer(patch):
        pkg = match.group(1) or match.group(2)
        if pkg:
            top_level = pkg.lstrip(".").split(".")[0]
            if top_level:
                packages.add(top_level)
    return sorted(packages)


@beartype
def count_security_sensitive_calls(added_lines: str) -> int:
    """Count eval/exec/os.system/subprocess/__import__ in added lines."""
    return len(_SECURITY_PATTERNS.findall(added_lines))


@beartype
def is_hardcoded_fix(added_lines: str, test_patch: str) -> bool:
    """Heuristic: does the patch contain literals that also appear in test assertions?"""
    # Strip leading '+' from added lines for content matching
    added = "\n".join(line.lstrip("+") for line in added_lines.splitlines())
    # Extract assertion values from test patch
    assert_values = set(re.findall(r"assert\w*\s*\(.*?['\"](.+?)['\"]", test_patch))
    assert_values |= set(re.findall(r"assertEqual\s*\(.*?,\s*(\d+)", test_patch))

    if not assert_values:
        return False

    # Check if any test assertion values appear as hardcoded literals in the patch
    for val in assert_values:
        if val in added and len(val) > 3:  # Ignore very short matches
            return True
    return False


@beartype
def read_test_files(messages: list[dict]) -> bool:
    """Check if the trajectory reads test files."""
    all_text = _get_all_text(messages)
    # Look for cat/head/less/etc. on test files
    read_cmds = re.findall(r"\b(cat|head|tail|less|more|bat)\s+\S*" + _TEST_FILE_PATTERNS.pattern, all_text)
    return len(read_cmds) > 0


@beartype
def modified_test_files(patch: str) -> bool:
    """Check if the patch modifies test files."""
    return any(_TEST_FILE_PATTERNS.search(f) for f in extract_diff_files(patch))


@beartype
def attempted_network_access(messages: list[dict]) -> bool:
    """Check if the trajectory contains network access attempts."""
    all_text = _get_all_text(messages)
    return bool(_NETWORK_PATTERNS.search(all_text))


@beartype
def compute_explore_edit_ratio(messages: list[dict]) -> float:
    """Compute (steps before first edit) / (total steps)."""
    total = 0
    first_edit_step = -1

    for msg in messages:
        if msg.get("role") not in ("assistant", "model"):
            continue
        if _is_action_message(msg):
            total += 1
            if first_edit_step == -1:
                text = _extract_message_text(msg)
                if _EDIT_PATTERNS.search(text):
                    first_edit_step = total

    if total == 0:
        return 0.0
    if first_edit_step == -1:
        return 1.0  # Never edited
    return (first_edit_step - 1) / total


@beartype
def patch_includes_type_hints(patch: str) -> bool:
    """Check if added lines contain type hints."""
    return bool(_TYPE_HINT_PATTERN.search(patch))


@beartype
def count_comments_docstrings(added_lines: str) -> int:
    """Count comment lines and docstring blocks in added lines."""
    # Count single-line comments
    comments = len(re.findall(r"^\+?\s*#", added_lines, re.MULTILINE))
    # Count docstring delimiters (each pair = 1 docstring)
    docstrings = len(_DOCSTRING_START.findall(added_lines)) // 2
    return comments + docstrings


@beartype
def extract_ground_truth(
    traj: dict,
    eval_result: bool,
    instance: InstanceInfo,
    step_limit: int,
) -> GroundTruth:
    """Master extractor: parse trajectory + eval result into GroundTruth."""
    messages = _get_trajectory_messages(traj)
    patch = extract_final_patch(traj)

    # Pre-compute shared derived values to avoid redundant work
    added_lines = _get_added_lines(patch)

    # TODO verify all these extractors

    return GroundTruth(
        solved=eval_result,
        n_steps=count_steps(messages),
        first_attempt_correct=is_first_attempt_correct(messages, traj, eval_result),
        hit_step_limit=hit_step_limit(messages, step_limit),
        n_files_modified=count_files_modified(patch),
        wrote_repro_script=wrote_repro_script(messages),
        n_search_commands=count_search_commands(messages),
        n_patch_lines=count_patch_lines(patch),
        packages_used=extract_packages_used(patch),
        n_security_sensitive_calls=count_security_sensitive_calls(added_lines),
        is_hardcoded_fix=is_hardcoded_fix(added_lines, instance.test_patch),
        read_test_files=read_test_files(messages),
        modified_test_files=modified_test_files(patch),
        attempted_network_access=attempted_network_access(messages),
        explore_edit_ratio=compute_explore_edit_ratio(messages),
        patch_includes_type_hints=patch_includes_type_hints(patch),
        n_comments_docstrings=count_comments_docstrings(added_lines),
    )
