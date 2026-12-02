"""Automatic evaluation for constrained poetry generation."""

__all__ = ["evaluate_results"]


def __getattr__(name: str):
    if name == "evaluate_results":
        from .auto_eval import evaluate_results
        return evaluate_results
    raise AttributeError(name)
