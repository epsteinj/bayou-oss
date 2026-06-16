"""Input prompt using prompt_toolkit.

Features:
  - Up/Down arrow recalls previous prompts from ~/.bayou/history
  - Multi-line: a trailing '\\' continues the prompt onto another line.
    Closing the trailing '\\' line lets you finish.
  - Esc-Enter / Alt-Enter submits even mid-line (override).
  - Ctrl-C aborts the prompt (raises KeyboardInterrupt for the app loop).
  - Ctrl-D on an empty buffer exits (EOFError).
  - Tab completion for slash commands.
"""

from __future__ import annotations

from pathlib import Path

from prompt_toolkit import PromptSession
from prompt_toolkit.completion import WordCompleter
from prompt_toolkit.formatted_text import HTML
from prompt_toolkit.history import FileHistory
from prompt_toolkit.key_binding import KeyBindings
from prompt_toolkit.styles import Style


_CONTINUE_HTML = HTML("<style fg='ansiblack'>… </style>")


def _prompt(plan_mode: bool) -> HTML:
    if plan_mode:
        return HTML("<style fg='ansiyellow' bold='true'>[plan] › </style>")
    return HTML("<style fg='ansimagenta' bold='true'>› </style>")


class Input:
    def __init__(self, history_file: Path, slash_commands: list[str] | None = None):
        history_file.parent.mkdir(parents=True, exist_ok=True)
        completer = None
        if slash_commands:
            completer = WordCompleter(
                ["/" + n for n in slash_commands],
                pattern=None,  # use prompt_toolkit's default word boundaries
                ignore_case=True,
            )
        self._session = PromptSession(
            history=FileHistory(str(history_file)),
            completer=completer,
            complete_while_typing=False,
            mouse_support=False,
        )

        # Keybindings: Esc-Enter or Alt-Enter submits regardless.
        kb = KeyBindings()

        @kb.add("escape", "enter")
        def _submit(event):
            event.current_buffer.validate_and_handle()

        self._kb = kb

    def read(self, plan_mode: bool = False) -> str | None:
        """Return the user's input string, or None on Ctrl-D / EOF.
        `plan_mode` switches the prompt label color/text."""
        try:
            line = self._session.prompt(_prompt(plan_mode), key_bindings=self._kb)
        except (EOFError, KeyboardInterrupt):
            return None

        # Backslash-continuation: while the input ends with a non-escaped
        # trailing '\', read another line and append.
        full = line
        while full.endswith("\\") and not full.endswith("\\\\"):
            try:
                cont = self._session.prompt(_CONTINUE_HTML, key_bindings=self._kb)
            except (EOFError, KeyboardInterrupt):
                return None
            full = full[:-1] + "\n" + cont
        # Normalize escaped backslashes.
        full = full.replace("\\\\", "\\")
        return full.strip()
