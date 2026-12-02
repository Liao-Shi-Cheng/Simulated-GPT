"""Constraint decoding for five-character regulated verse."""

__all__ = [
    "DecodeError",
    "DecodeState",
    "GenerationResult",
    "RandomLogitsModel",
    "SmokeTokenizer",
    "advance",
    "allowed_chars",
    "generate",
    "mask_logits",
    "masked_probability",
]


def __getattr__(name: str):
    if name in {"GenerationResult", "RandomLogitsModel", "SmokeTokenizer", "generate"}:
        from . import decode
        return getattr(decode, name)
    if name in {"allowed_chars", "mask_logits", "masked_probability"}:
        from . import mask
        return getattr(mask, name)
    if name in {"DecodeError", "DecodeState", "advance"}:
        from . import state
        return getattr(state, name)
    raise AttributeError(name)
