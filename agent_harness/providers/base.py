from __future__ import annotations

from typing import List, Protocol

from ..messages import AssistantTurn, Message


class Provider(Protocol):
    name: str

    def complete(self, system: str, messages: List[Message], tools: List[dict]) -> AssistantTurn:
        """Send the conversation, get back one normalised assistant turn.

        `tools` is a list of {"name", "description", "input_schema"} dicts.
        """
        ...
