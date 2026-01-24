from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

from .context import PipelineContext


class Handler(ABC):
    """Base handler for Chain of Responsibility."""

    def __init__(self) -> None:
        self._next: Optional["Handler"] = None

    def set_next(self, handler: "Handler") -> "Handler":
        """Set next handler in the chain."""
        self._next = handler
        return handler

    def handle(self, ctx: PipelineContext) -> PipelineContext:
        """Process current step and pass context to the next handler."""
        self.process(ctx)
        if self._next is not None:
            return self._next.handle(ctx)
        return ctx

    @abstractmethod
    def process(self, ctx: PipelineContext) -> None:
        """Perform a single pipeline step."""
        raise NotImplementedError
