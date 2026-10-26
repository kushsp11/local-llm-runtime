from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence


class GraphValidationError(ValueError):
    """Raised when an execution graph fails validation (cycles, missing dependencies, etc.)."""
    pass


@dataclass
class ExecutionNode:
    """A computational step in the execution graph."""
    name: str
    inputs: list[str] = field(default_factory=list)  # input tensor names
    outputs: list[str] = field(default_factory=list)  # output tensor names
    dependencies: list[str] = field(default_factory=list)  # names of predecessor nodes
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TensorLifetime:
    """Tracks lifetime information for a tensor in an execution graph."""
    name: str
    first_use: int  # step index of first consumption
    last_use: int  # step index of last consumption
    produced_by: str | None = None  # node that produces it, or None if model weight/input


class ExecutionGraph:
    """Explicit Directed Acyclic Graph (DAG) representing computation and tensor dependencies."""

    def __init__(self, name: str = "default_graph") -> None:
        self.name = name
        self._nodes: dict[str, ExecutionNode] = {}
        self._tensors: set[str] = set()

    def add_node(
        self,
        name: str,
        inputs: Sequence[str] | None = None,
        outputs: Sequence[str] | None = None,
        dependencies: Sequence[str] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> ExecutionNode:
        if name in self._nodes:
            raise GraphValidationError(f"Duplicate node name: {name}")

        input_list = list(inputs) if inputs else []
        output_list = list(outputs) if outputs else []
        dep_list = list(dependencies) if dependencies else []

        for t in input_list:
            self._tensors.add(t)
        for t in output_list:
            self._tensors.add(t)

        node = ExecutionNode(
            name=name,
            inputs=input_list,
            outputs=output_list,
            dependencies=dep_list,
            metadata=dict(metadata) if metadata else {},
        )
        self._nodes[name] = node
        return node

    def add_dependency(self, from_node: str, to_node: str) -> None:
        """Add dependency: `to_node` depends on `from_node` (from_node must execute before to_node)."""
        if from_node not in self._nodes:
            raise GraphValidationError(f"Unknown from_node: {from_node}")
        if to_node not in self._nodes:
            raise GraphValidationError(f"Unknown to_node: {to_node}")
        if from_node not in self._nodes[to_node].dependencies:
            self._nodes[to_node].dependencies.append(from_node)

    def get_node(self, name: str) -> ExecutionNode:
        if name not in self._nodes:
            raise KeyError(f"Node '{name}' not found in execution graph")
        return self._nodes[name]

    def has_node(self, name: str) -> bool:
        return name in self._nodes

    @property
    def nodes(self) -> dict[str, ExecutionNode]:
        return dict(self._nodes)

    @property
    def tensors(self) -> set[str]:
        return set(self._tensors)

    @property
    def required_tensors(self) -> set[str]:
        """Tensors that are inputs to computation nodes."""
        req: set[str] = set()
        for node in self._nodes.values():
            req.update(node.inputs)
        return req

    def validate(self) -> None:
        """Validate that all dependencies exist and graph has no cycles."""
        for name, node in self._nodes.items():
            for dep in node.dependencies:
                if dep not in self._nodes:
                    raise GraphValidationError(
                        f"Node '{name}' depends on non-existent node '{dep}'"
                    )

        # Cycle detection via topological sort (Kahn's algorithm)
        self.topological_order()

    def topological_order(self) -> list[str]:
        """Return node names in valid topological execution order using Kahn's algorithm."""
        in_degree: dict[str, int] = {name: 0 for name in self._nodes}
        adj: dict[str, list[str]] = {name: [] for name in self._nodes}

        for name, node in self._nodes.items():
            for dep in node.dependencies:
                if dep not in self._nodes:
                    raise GraphValidationError(f"Unknown dependency '{dep}' for node '{name}'")
                adj[dep].append(name)
                in_degree[name] += 1

        # Queue nodes with zero dependencies (entry points)
        queue = [name for name, deg in in_degree.items() if deg == 0]
        order: list[str] = []

        while queue:
            # Deterministic ordering: sort queue alphabetically if multiple candidates
            queue.sort()
            curr = queue.pop(0)
            order.append(curr)

            for neighbor in adj[curr]:
                in_degree[neighbor] -= 1
                if in_degree[neighbor] == 0:
                    queue.append(neighbor)

        if len(order) != len(self._nodes):
            remaining = set(self._nodes.keys()) - set(order)
            raise GraphValidationError(
                f"Cycle detected in execution graph involving nodes: {sorted(remaining)}"
            )

        return order

    def compute_tensor_lifetimes(self, execution_order: Sequence[str] | None = None) -> dict[str, TensorLifetime]:
        """Compute first_use and last_use step indices for every tensor in the graph."""
        if execution_order is None:
            execution_order = self.topological_order()

        first_use: dict[str, int] = {}
        last_use: dict[str, int] = {}
        produced_by: dict[str, str] = {}

        for step_idx, node_name in enumerate(execution_order):
            node = self._nodes[node_name]
            for t_out in node.outputs:
                produced_by[t_out] = node_name
            for t_in in node.inputs:
                if t_in not in first_use:
                    first_use[t_in] = step_idx
                last_use[t_in] = step_idx

        lifetimes: dict[str, TensorLifetime] = {}
        all_t = self._tensors
        for t in all_t:
            lifetimes[t] = TensorLifetime(
                name=t,
                first_use=first_use.get(t, -1),
                last_use=last_use.get(t, -1),
                produced_by=produced_by.get(t),
            )
        return lifetimes
