"""Compression ladder via iterative summarization."""

import tiktoken
from beartype import beartype
from litellm import completion
from loguru import logger

from code_predictions.types import CompressedDescription, InstanceInfo

# _SUMMARIZATION_PROMPT = """You are summarizing a GitHub issue for a developer who will fix the bug.
# Preserve the most diagnostic information (subject to length constraints): what's broken, where, and how
# to reproduce it. Prioritize concrete details (error messages, file paths,
# function names) over narrative context.

# Your summary must be approximately {target_word_count} words.
# Do not exceed {hard_ceiling_word_count} words.

# ISSUE:
# {input_text}"""

_SUMMARIZATION_PROMPT = (
    "You are summarizing a GitHub issue for a developer who will fix the bug."
    " Your summary must be approximately {target_word_count} words. Do not exceed {hard_ceiling_word_count} words."
    "\n\nISSUE:"
    "\n{input_text}"
)

_ENCODING = tiktoken.get_encoding("cl100k_base")


@beartype
def _count_tokens(text: str) -> int:
    """Count tokens using tiktoken."""
    return len(_ENCODING.encode(text))


@beartype
def _estimate_words_from_tokens(n_tokens: int) -> int:
    """Rough token-to-word conversion (English ≈ 1.3 tokens/word)."""
    return max(1, int(n_tokens / 1.3))


@beartype
def _summarize(input_text: str, target_tokens: int, model: str) -> str:
    """Call the summarization model to compress text to target token count."""
    target_words = _estimate_words_from_tokens(target_tokens)
    hard_ceiling_words = int(target_words * 1.3)
    max_tokens_ceiling = int(target_tokens * 1.3)

    prompt = _SUMMARIZATION_PROMPT.format(
        target_word_count=target_words,
        hard_ceiling_word_count=hard_ceiling_words,
        input_text=input_text,
    )

    response = completion(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=max_tokens_ceiling,
    )
    return response.choices[0].message.content.strip()


@beartype
def build_compression_ladder(
    instance: InstanceInfo,
    fractions: list[float],
    summarization_model: str,
) -> list[CompressedDescription]:
    """Build the full compression ladder for an instance.

    Returns a list of CompressedDescription at levels:
    - L_1.0 (full original with task header)
    - L_{frac} for each fraction in fractions (e.g., L_0.5, L_0.25)

    Each level summarizes the full text of the previous level (chained lossy
    compression).
    """
    original = instance.problem_statement
    original_tokens = _count_tokens(original)
    task_header = f"Fix an issue in the {instance.repo} repository\nIssue title: "

    results: list[CompressedDescription] = []

    # L_1.0 — full original with task header
    full_text = task_header + original
    full_tokens = _count_tokens(full_text)
    results.append(
        CompressedDescription(
            instance_id=instance.instance_id,
            level_name="L_1.0",
            text=full_text,
            token_count=full_tokens,
        )
    )

    # Intermediate compression levels
    prev_text = full_text
    prev_tokens = full_tokens
    for frac in sorted(fractions, reverse=True):  # e.g., [0.5, 0.25]
        target_tokens = max(10, int(original_tokens * frac))
        level_name = f"L_{frac}"

        logger.info(
            f"Compressing {instance.instance_id} to {level_name} (target {target_tokens} tokens from {prev_tokens})"
        )

        summary = _summarize(prev_text, target_tokens, summarization_model)
        actual_tokens = _count_tokens(summary)

        logger.info(f"  -> actual tokens: {actual_tokens}")

        results.append(
            CompressedDescription(
                instance_id=instance.instance_id,
                level_name=level_name,
                text=summary,
                token_count=actual_tokens,
            )
        )
        prev_text = summary
        prev_tokens = actual_tokens

    return results
