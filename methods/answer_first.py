"""Fast answer-first prompt retained for a reproducible ablation."""

from methods.base import base
from methods.prompts import ANSWER_FIRST_SYSTEM_PROMPT


def answer_first(entry, model, max_tokens, temperature, is_multimodal=False):
    return base(
        entry, model, max_tokens, temperature, is_multimodal,
        system_prompt=ANSWER_FIRST_SYSTEM_PROMPT,
    )
