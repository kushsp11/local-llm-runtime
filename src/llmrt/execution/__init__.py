from __future__ import annotations

from llmrt.execution.graph import ExecutionGraph, ExecutionNode, GraphValidationError, TensorLifetime
from llmrt.execution.planner import ExecutionPlan, ExecutionPlanner, ExecutionStep
from llmrt.execution.dependency_planner import TensorDependencyPlanner
from llmrt.execution.operators import (
    AttentionOperator,
    CPUReferenceMath,
    ElementwiseMultiplyOperator,
    LinearOperator,
    Operator,
    OperatorError,
    ResidualAddOperator,
    RMSNormOperator,
    SiLUOperator,
)

from llmrt.execution.decoder import DecoderLayer
from llmrt.execution.kv_cache import KVCache, KVCacheError
from llmrt.execution.incremental import IncrementalDecoder
from llmrt.execution.multi_layer import (
    build_multi_layer_graph,
    build_execution_plan,
    create_multi_layer_decoder_fixture,
    cpu_multi_layer_reference,
    layer_weight_names_for,
    LAYER_WEIGHT_NAMES,
)
from llmrt.execution.multi_layer_decoder import MultiLayerDecoder, MultiLayerIncrementalDecoder
from llmrt.execution.causal_lm import CausalLM
from llmrt.models.causal_lm_fixture import create_causal_lm_fixture
from llmrt.execution.policy import ExecutionPolicy, BackendMode

__all__ = [
    "ExecutionGraph",
    "ExecutionNode",
    "GraphValidationError",
    "TensorLifetime",
    "ExecutionPlan",
    "ExecutionPlanner",
    "ExecutionStep",
    "TensorDependencyPlanner",
    "Operator",
    "OperatorError",
    "RMSNormOperator",
    "LinearOperator",
    "SiLUOperator",
    "ElementwiseMultiplyOperator",
    "ResidualAddOperator",
    "AttentionOperator",
    "CPUReferenceMath",
    "DecoderLayer",
    "KVCache",
    "KVCacheError",
    "IncrementalDecoder",
    # M5
    "build_multi_layer_graph",
    "build_execution_plan",
    "create_multi_layer_decoder_fixture",
    "cpu_multi_layer_reference",
    "layer_weight_names_for",
    "LAYER_WEIGHT_NAMES",
    "MultiLayerDecoder",
    "MultiLayerIncrementalDecoder",
    # M6
    "CausalLM",
    "create_causal_lm_fixture",
    # M15
    "ExecutionPolicy",
    "BackendMode",
]



