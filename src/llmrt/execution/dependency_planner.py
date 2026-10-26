from __future__ import annotations

import logging
from typing import Sequence

from llmrt.execution.planner import ExecutionPlan
from llmrt.memory.cache import ByteLRUCache

logger = logging.getLogger(__name__)


class TensorDependencyPlanner:
    """Calculates future tensor prefetch candidates based on execution graph dependencies.

    Given a current execution step or node, determines which tensors will be required
    in upcoming steps according to the graph structure, excluding already-resident tensors,
    and enforcing budget/capacity limits.
    """

    def __init__(
        self,
        plan: ExecutionPlan,
        max_lookahead_steps: int = 16,
        max_prefetch_bytes: int | None = None,
        tensor_sizes: dict[str, int] | None = None,
    ) -> None:
        self.plan = plan
        self.max_lookahead_steps = max_lookahead_steps
        self.max_prefetch_bytes = max_prefetch_bytes
        self.tensor_sizes = dict(tensor_sizes) if tensor_sizes else {}

    def get_prefetch_candidates(
        self,
        current_step: int | str,
        lookahead: int | None = None,
        cache: ByteLRUCache | None = None,
        exclude_tensors: Sequence[str] | None = None,
        available_bytes: int | None = None,
    ) -> list[str]:
        """Derive ordered candidate tensor names required by upcoming operations.

        - Preserves dependency-aware execution order.
        - Excludes duplicates.
        - Excludes already-resident tensors in `cache`.
        - Excludes specified `exclude_tensors` (e.g. in-flight prefetches).
        - Enforces lookahead bounds and byte budget bounds.
        """
        # Resolve current step index
        if isinstance(current_step, str):
            step_idx = self.plan.get_step_for_node(current_step).step_index
        else:
            step_idx = current_step

        effective_lookahead = (
            min(lookahead, self.max_lookahead_steps)
            if lookahead is not None
            else self.max_lookahead_steps
        )

        upcoming_steps = self.plan.get_upcoming_steps(step_idx, effective_lookahead)

        exclude_set = set(exclude_tensors) if exclude_tensors else set()
        candidates: list[str] = []
        seen: set[str] = set()

        # Determine budget limit
        budget = available_bytes
        if budget is None and self.max_prefetch_bytes is not None:
            budget = self.max_prefetch_bytes

        total_bytes = 0

        for step in upcoming_steps:
            for tensor_name in step.required_tensors:
                if tensor_name in seen:
                    continue
                seen.add(tensor_name)

                if tensor_name in exclude_set:
                    continue

                if cache is not None and cache.contains(tensor_name):
                    continue

                # Check budget if tensor sizes are known
                t_size = self.tensor_sizes.get(tensor_name, 0)
                if budget is not None and t_size > 0:
                    if total_bytes + t_size > budget and candidates:
                        # Budget exceeded, stop taking more candidates
                        return candidates

                candidates.append(tensor_name)
                total_bytes += t_size

        return candidates
