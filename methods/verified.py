"""Single-pass materials-science verification prompt, comparable with base."""

from methods.base import base
from methods.prompts import VERIFIED_SYSTEM_PROMPT


def verified(entry, model, max_tokens, temperature, is_multimodal=False):
    return base(
        entry, model, max_tokens, temperature, is_multimodal,
        system_prompt=VERIFIED_SYSTEM_PROMPT,
    )
