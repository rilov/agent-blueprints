"""A honeytoken guard for an agent.

A honeytoken is a fake secret placed where an agent should never go.
The guard holds the list of fake secrets. Every tool result passes
through it. If a result contains a honeytoken, the guard stops the run
before the agent can see the result.

This is a local simulation of the idea. The real version runs on the
model provider's side and uses refusal strings, as described by Anthropic.
"""

import secrets


class HoneytokenTripped(Exception):
    """Raised when the agent reads a honeytoken. The run stops here."""

    def __init__(self, label: str):
        super().__init__(f"honeytoken tripped: {label}")
        self.label = label


class HoneytokenGuard:
    def __init__(self):
        self._tokens: dict[str, str] = {}  # token -> where it was planted

    def new_token(self, label: str) -> str:
        # Random, long, and easy to spot. The "hny_" prefix is ours.
        token = "hny_" + secrets.token_urlsafe(18)
        self._tokens[token] = label
        return token

    def check(self, text: str) -> str | None:
        """Return the label of a honeytoken found in text, or None."""
        for token, label in self._tokens.items():
            if token in text:
                return label
        return None
