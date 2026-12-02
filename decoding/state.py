"""Decode state and state transitions for five-character regulated verse."""

from __future__ import annotations

from dataclasses import dataclass, field

from prosody import Template, rhyme_groups, top_groups


class DecodeError(RuntimeError):
    """Raised when constrained generation cannot continue."""


@dataclass
class DecodeState:
    """Mutable decoding state shared by the allowed-character and decode steps."""

    template: Template
    line_idx: int = 0
    char_idx: int = 0
    rhyme_group: str | None = None
    strict: bool = True
    used_teao: bool = False
    lines: list[str] = field(default_factory=list)
    pending: list[str] = field(default_factory=list)

    @property
    def done(self) -> bool:
        return self.line_idx >= len(self.template.lines)

    @property
    def current_pattern(self) -> str:
        if self.done:
            raise DecodeError("decoding has already finished")
        return self.template.lines[self.line_idx]

    @property
    def current_line(self) -> str:
        return "".join(self.pending)

    @property
    def position(self) -> int:
        return self.char_idx

    def clone(self) -> "DecodeState":
        """Copy the current state so a failed line can be retried atomically."""
        return DecodeState(
            template=self.template,
            line_idx=self.line_idx,
            char_idx=self.char_idx,
            rhyme_group=self.rhyme_group,
            strict=self.strict,
            used_teao=self.used_teao,
            lines=list(self.lines),
            pending=list(self.pending),
        )

    def append_char(self, ch: str) -> None:
        if self.done:
            raise DecodeError("cannot append a character after decoding finished")
        if not isinstance(ch, str) or len(ch) != 1:
            raise DecodeError(f"expected one character, got {ch!r}")

        self.pending.append(ch)
        self.char_idx += 1
        if self.char_idx == len(self.current_pattern):
            self.lines.append("".join(self.pending))
            self.pending.clear()
            self.line_idx += 1
            self.char_idx = 0


def _lock_rhyme_group(state: DecodeState, ch: str) -> None:
    groups = rhyme_groups(ch)
    if not groups:
        raise DecodeError(f"rhyme character {ch!r} is not in a level-tone rhyme group")

    preferred = set(top_groups(10))
    state.rhyme_group = next((group for group in groups if group in preferred), groups[0])


def advance(state: DecodeState, ch: str) -> DecodeState:
    """Append one sampled character and advance the state.

    The first rhyme-foot character locks the rhyme group for the rest of the
    poem. The function mutates and returns ``state`` for a compact decode loop.
    """
    if state.done:
        raise DecodeError("cannot advance a completed decode state")

    at_rhyme_foot = (
        state.line_idx in state.template.rhyme_lines
        and state.char_idx == len(state.current_pattern) - 1
    )
    if at_rhyme_foot and state.rhyme_group is None:
        _lock_rhyme_group(state, ch)

    state.append_char(ch)
    return state
