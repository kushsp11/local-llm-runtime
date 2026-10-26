from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from llmrt.execution.graph import ExecutionGraph, ExecutionNode, TensorLifetime


@dataclass
class ExecutionStep:
    """A discrete step in an execution plan."""
    step_index: int
    node_name: str
    required_tensors: list[str]
    output_tensors: list[str]
    evictable_after: list[str] = field(default_factory=list)


class ExecutionPlan:
    """Ordered sequence of execution steps derived from an ExecutionGraph."""

    def __init__(
        self,
        graph: ExecutionGraph,
        order: Sequence[str] | None = None,
    ) -> None:
        self.graph = graph
        self.order: list[str] = list(order) if order is not None else graph.topological_order()
        self.lifetimes: dict[str, TensorLifetime] = graph.compute_tensor_lifetimes(self.order)

        # Build steps
        self.steps: list[ExecutionStep] = []
        for idx, node_name in enumerate(self.order):
            node = graph.get_node(node_name)
            # Find which tensors have their last_use at this step
            evictable = [
                t_name for t_name, life in self.lifetimes.items()
                if life.last_use == idx
            ]
            self.steps.append(
                ExecutionStep(
                    step_index=idx,
                    node_name=node_name,
                    required_tensors=list(node.inputs),
                    output_tensors=list(node.outputs),
                    evictable_after=evictable,
                )
            )

        self._node_to_step: dict[str, int] = {
            step.node_name: step.step_index for step in self.steps
        }

    def __len__(self) -> int:
        return len(self.steps)

    def get_step(self, step_index: int) -> ExecutionStep:
        if 0 <= step_index < len(self.steps):
            return self.steps[step_index]
        raise IndexError(f"Step index {step_index} out of range (total {len(self.steps)})")

    def get_step_for_node(self, node_name: str) -> ExecutionStep:
        if node_name not in self._node_to_step:
            raise KeyError(f"Node '{node_name}' not in execution plan")
        return self.steps[self._node_to_step[node_name]]

    def get_upcoming_steps(self, from_step_index: int, lookahead: int) -> list[ExecutionStep]:
        """Return upcoming execution steps starting from `from_step_index + 1` up to lookahead."""
        start = from_step_index + 1
        end = min(start + lookahead, len(self.steps))
        if start >= len(self.steps):
            return []
        return self.steps[start:end]


class ExecutionPlanner:
    """Creates execution plans from execution graphs with validation."""

    @staticmethod
    def create_plan(graph: ExecutionGraph) -> ExecutionPlan:
        graph.validate()
        order = graph.topological_order()
        return ExecutionPlan(graph=graph, order=order)
