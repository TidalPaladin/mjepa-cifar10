"""Observe student token counts before fine-grid restoration."""

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

from torch import Tensor, nn
from vit import ViT


@dataclass
class ContextCounts:
    examples: int = 0
    visible: int = 0
    encoded: int = 0
    merged_examples: int = 0
    _length: int | None = None
    iterations: int = 0
    blocks: int = 0

    @contextmanager
    def observe(self, student: ViT) -> Iterator[None]:
        """Count only the student forward, excluding teacher, validation and backward recomputation."""
        self._length = None

        def capture(_block: nn.Module, inputs: tuple[Tensor, ...]) -> None:
            self._length = inputs[0].shape[1] - student.prefix_length

        first = True

        def count_exit(_block: nn.Module, inputs: tuple[Tensor, ...]) -> None:
            nonlocal first
            if first:
                self.blocks += inputs[0].shape[0] * (student.config.depth - student.config.recurrent_blocks)
                first = False
            self.iterations += inputs[0].shape[0]
            self.blocks += inputs[0].shape[0] * student.config.recurrent_blocks

        with student.get_block(0).register_forward_pre_hook(capture):
            if student.config.recurrent_blocks:
                with student.get_block(-1 - student.config.recurrent_suffix_blocks).register_forward_pre_hook(
                    count_exit
                ):
                    yield

            else:
                yield

    def record(self, restored: Tensor, views: int = 1) -> None:
        batch, fine, _ = restored.shape
        if self._length is None or not 0 < self._length <= fine:
            raise RuntimeError("Missing or invalid student context length")
        self.examples += batch // views
        self.visible += batch * fine
        self.encoded += batch * self._length
        self.merged_examples += batch * int(self._length < fine)
        self._length = None

    def metrics(self) -> dict[str, float]:
        metrics = {
            "context/examples": self.examples,
            "context/visible_tokens": self.visible,
            "context/encoded_tokens": self.encoded,
            "context/merged_examples": self.merged_examples,
            "context/reduction": 1 - self.encoded / self.visible,
        }
        if self.iterations:
            metrics["context/mean_iterations"] = self.iterations / self.examples
            metrics["context/mean_blocks"] = self.blocks / self.examples
        return metrics
