import pytest
from pathlib import Path

from llmrt.execution.graph import ExecutionGraph, ExecutionNode, GraphValidationError
from llmrt.execution.planner import ExecutionPlan, ExecutionPlanner
from llmrt.execution.dependency_planner import TensorDependencyPlanner
from llmrt.memory.cache import ByteLRUCache
from llmrt.memory.manager import MemoryManager
from llmrt.prefetch.engine import PrefetchEngine
from llmrt.storage.async_tensor_store import AsyncTensorStore
from llmrt.storage.manifest import ModelManifest, TensorRecord


def create_fixture_file(path: Path, records: list[TensorRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        for r in records:
            f.seek(r.offset)
            f.write(f"TENSOR_{r.name}".encode().ljust(r.nbytes, b"\x00"))


# ==========================================
# 1. ExecutionGraph Tests
# ==========================================

def test_execution_graph_node_and_dependency_creation():
    g = ExecutionGraph("test_transformer")
    n1 = g.add_node("embedding", inputs=["embed_w"], outputs=["hidden_0"])
    n2 = g.add_node("qkv_0", inputs=["qkv_w_0", "hidden_0"], outputs=["q_0", "k_0", "v_0"], dependencies=["embedding"])
    n3 = g.add_node("attn_0", inputs=["q_0", "k_0", "v_0", "attn_out_w_0"], outputs=["attn_out_0"], dependencies=["qkv_0"])

    assert len(g.nodes) == 3
    assert "embed_w" in g.tensors
    assert "qkv_w_0" in g.tensors
    assert g.get_node("qkv_0").dependencies == ["embedding"]

    order = g.topological_order()
    assert order == ["embedding", "qkv_0", "attn_0"]


def test_execution_graph_validation_missing_dependency():
    g = ExecutionGraph("broken")
    g.add_node("node_b", dependencies=["non_existent_node"])
    with pytest.raises(GraphValidationError, match="non-existent"):
        g.validate()


def test_execution_graph_validation_duplicate_node():
    g = ExecutionGraph("dup")
    g.add_node("node_a")
    with pytest.raises(GraphValidationError, match="Duplicate"):
        g.add_node("node_a")


def test_execution_graph_cycle_detection():
    g = ExecutionGraph("cyclic")
    g.add_node("node_a", dependencies=["node_c"])
    g.add_node("node_b", dependencies=["node_a"])
    g.add_node("node_c", dependencies=["node_b"])
    with pytest.raises(GraphValidationError, match="Cycle detected"):
        g.validate()


def test_execution_graph_tensor_lifetimes():
    g = ExecutionGraph("lifetime_test")
    g.add_node("n0", inputs=["tA", "tB"], outputs=["tC"])
    g.add_node("n1", inputs=["tC", "tD"], outputs=["tE"], dependencies=["n0"])
    g.add_node("n2", inputs=["tE"], outputs=["tF"], dependencies=["n1"])

    lifetimes = g.compute_tensor_lifetimes()
    assert lifetimes["tA"].first_use == 0
    assert lifetimes["tA"].last_use == 0
    assert lifetimes["tC"].first_use == 1
    assert lifetimes["tC"].last_use == 1
    assert lifetimes["tC"].produced_by == "n0"
    assert lifetimes["tE"].first_use == 2
    assert lifetimes["tE"].last_use == 2


# ==========================================
# 2. ExecutionPlan Tests
# ==========================================

def test_execution_plan_creation_and_steps():
    g = ExecutionGraph("plan_test")
    g.add_node("embed", inputs=["w_emb"])
    g.add_node("layer_0", inputs=["w_l0"], dependencies=["embed"])
    g.add_node("layer_1", inputs=["w_l1"], dependencies=["layer_0"])

    plan = ExecutionPlanner.create_plan(g)
    assert len(plan) == 3
    assert plan.order == ["embed", "layer_0", "layer_1"]

    step0 = plan.get_step(0)
    assert step0.node_name == "embed"
    assert step0.required_tensors == ["w_emb"]
    assert step0.evictable_after == ["w_emb"]

    upcoming = plan.get_upcoming_steps(from_step_index=0, lookahead=2)
    assert len(upcoming) == 2
    assert upcoming[0].node_name == "layer_0"
    assert upcoming[1].node_name == "layer_1"


# ==========================================
# 3. TensorDependencyPlanner Tests
# ==========================================

def test_tensor_dependency_planner_candidates():
    g = ExecutionGraph("dep_test")
    g.add_node("step_0", inputs=["t0"])
    g.add_node("step_1", inputs=["t1", "t2"], dependencies=["step_0"])
    g.add_node("step_2", inputs=["t2", "t3"], dependencies=["step_1"])
    g.add_node("step_3", inputs=["t4"], dependencies=["step_2"])

    plan = ExecutionPlanner.create_plan(g)
    planner = TensorDependencyPlanner(plan, max_lookahead_steps=4)

    # From step_0 looking ahead 2 steps -> step_1 and step_2
    # Required: t1, t2, t3 (t2 deduplicated)
    candidates = planner.get_prefetch_candidates(current_step=0, lookahead=2)
    assert candidates == ["t1", "t2", "t3"]

    # Filter out resident cache entries
    cache = ByteLRUCache(1024 * 1024)
    cache.put("t1", b"123")
    candidates_cached = planner.get_prefetch_candidates(current_step=0, lookahead=2, cache=cache)
    assert candidates_cached == ["t2", "t3"]

    # Filter out active in-flight tensors
    candidates_filtered = planner.get_prefetch_candidates(
        current_step=0, lookahead=2, cache=cache, exclude_tensors=["t2"]
    )
    assert candidates_filtered == ["t3"]


def test_tensor_dependency_planner_budget_enforcement():
    g = ExecutionGraph("budget_test")
    g.add_node("s0", inputs=["t0"])
    g.add_node("s1", inputs=["t1"], dependencies=["s0"])
    g.add_node("s2", inputs=["t2"], dependencies=["s1"])
    g.add_node("s3", inputs=["t3"], dependencies=["s2"])

    plan = ExecutionPlanner.create_plan(g)
    sizes = {"t1": 100, "t2": 200, "t3": 300}
    planner = TensorDependencyPlanner(
        plan, max_lookahead_steps=10, max_prefetch_bytes=350, tensor_sizes=sizes
    )

    # Budget 350 allows t1 (100) + t2 (200) = 300. Adding t3 (300) would be 600 > 350.
    candidates = planner.get_prefetch_candidates(current_step=0, lookahead=5)
    assert candidates == ["t1", "t2"]


# ==========================================
# 4. Deliberately Non-Sequential Workload & Execution-Aware Prefetch Integration
# ==========================================

def test_deliberately_non_sequential_workload(tmp_path: Path):
    """AC-12 & AC-13 Test:
    Storage order: A, B, C, X, Y, D, E, F
    Execution DAG: A -> D -> E -> F (X and Y are unused noise / branch not taken).
    Sequential prefetcher requests A then B, C, X, Y...
    Execution-aware prefetcher requests A then D, E, F.
    """
    tensor_names = ["A", "B", "C", "X", "Y", "D", "E", "F"]
    records = [
        TensorRecord(name=name, offset=i * 1024, nbytes=1024, dtype="bytes", shape=(1024,), layer=i)
        for i, name in enumerate(tensor_names)
    ]
    model_file = tmp_path / "nonseq_model.bin"
    create_fixture_file(model_file, records)
    manifest = ModelManifest(name="nonseq", source="fixture", tensors=records)

    # Construct DAG
    g = ExecutionGraph("non_sequential")
    g.add_node("node_A", inputs=["A"])
    g.add_node("node_D", inputs=["D"], dependencies=["node_A"])
    g.add_node("node_E", inputs=["E"], dependencies=["node_D"])
    g.add_node("node_F", inputs=["F"], dependencies=["node_E"])

    plan = ExecutionPlanner.create_plan(g)
    assert plan.order == ["node_A", "node_D", "node_E", "node_F"]

    dep_planner = TensorDependencyPlanner(plan, max_lookahead_steps=4)

    # Candidates when executing node_A:
    candidates = dep_planner.get_prefetch_candidates(current_step="node_A", lookahead=3)
    # Must be D, E, F. NOT B, C, X, Y!
    assert candidates == ["D", "E", "F"]
    assert "B" not in candidates
    assert "X" not in candidates
    assert "Y" not in candidates

    # Now verify runtime integration
    store = AsyncTensorStore(model_file, manifest=manifest, max_workers=2)
    cache = ByteLRUCache(16 * 1024)
    engine = PrefetchEngine(store=store, cache=cache, max_queue_size=8, max_workers=2)
    engine.dependency_planner = dep_planner
    memory = MemoryManager(store=store, ram_budget_bytes=16 * 1024, prefetch_engine=engine, manifest=manifest)
    engine.cache = memory.ram

    try:
        # Step 0: Execute node_A
        data_A = memory.get("A")
        assert data_A.startswith(b"TENSOR_A")

        # Trigger execution-aware prefetch for node_A
        submitted = memory.prefetch_for_node("node_A", lookahead=3)
        assert submitted == 3  # D, E, F submitted

        engine.wait_all(timeout=2.0)

        # Step 1: Execute node_D
        data_D = memory.get("D")
        assert data_D.startswith(b"TENSOR_D")

        # Step 2: Execute node_E
        data_E = memory.get("E")
        assert data_E.startswith(b"TENSOR_E")

        # Step 3: Execute node_F
        data_F = memory.get("F")
        assert data_F.startswith(b"TENSOR_F")

        # Verification: D, E, F were prefetch hits!
        stats = memory.stats
        assert stats["prefetch_hits"] == 3
        assert stats["ssd_reads"] == 1  # Only initial A was a demand read
        assert engine.stats()["unused"] == 0
        assert engine.stats()["consumed"] == 3
    finally:
        engine.shutdown()
        store.close()


def test_prefetch_failure_fallback_and_no_corruption(tmp_path: Path):
    """AC-16: Failed background prefetch falls back safely to demand read without corrupting execution."""
    records = [
        TensorRecord(name="valid_t", offset=0, nbytes=1024, dtype="bytes", shape=(1024,)),
    ]
    model_file = tmp_path / "fail_model.bin"
    create_fixture_file(model_file, records)
    manifest = ModelManifest(name="fail_test", source="fixture", tensors=records)

    store = AsyncTensorStore(model_file, manifest=manifest, max_workers=1)
    cache = ByteLRUCache(8 * 1024)
    engine = PrefetchEngine(store=store, cache=cache, max_queue_size=4, max_workers=1)
    memory = MemoryManager(store=store, ram_budget_bytes=8 * 1024, prefetch_engine=engine, manifest=manifest)
    engine.cache = memory.ram

    try:
        # Attempt to prefetch a non-existent tensor name
        engine.prefetch("missing_tensor")
        engine.wait_all(timeout=1.0)
        assert engine.stats()["failed"] >= 1

        # Valid tensor can still be read cleanly
        data = memory.get("valid_t")
        assert data.startswith(b"TENSOR_valid_t")
        assert memory.stats["ssd_reads"] == 1
    finally:
        engine.shutdown()
        store.close()


def test_deterministic_output_across_prefetch_strategies(tmp_path: Path):
    """AC-15: Same graph execution produces identical output regardless of prefetch strategy."""
    names = ["embed", "qkv", "attn", "mlp"]
    records = [
        TensorRecord(name=name, offset=i * 512, nbytes=512, dtype="bytes", shape=(512,), layer=i)
        for i, name in enumerate(names)
    ]
    model_file = tmp_path / "det_model.bin"
    create_fixture_file(model_file, records)
    manifest = ModelManifest(name="det", source="fixture", tensors=records)

    g = ExecutionGraph("det")
    g.add_node("s0", inputs=["embed"])
    g.add_node("s1", inputs=["qkv"], dependencies=["s0"])
    g.add_node("s2", inputs=["attn"], dependencies=["s1"])
    g.add_node("s3", inputs=["mlp"], dependencies=["s2"])
    plan = ExecutionPlanner.create_plan(g)

    def execute_workload(use_prefetch: bool, execution_aware: bool) -> list[bytes]:
        with AsyncTensorStore(model_file, manifest=manifest, max_workers=2) as store:
            cache = ByteLRUCache(16 * 1024)
            engine = PrefetchEngine(store=store, cache=cache, max_workers=2) if use_prefetch else None
            dep_planner = TensorDependencyPlanner(plan) if execution_aware else None
            mem = MemoryManager(store=store, ram_budget_bytes=16 * 1024, prefetch_engine=engine, manifest=manifest)
            if engine:
                engine.cache = mem.ram
                engine.dependency_planner = dep_planner

            results = []
            for step in plan.steps:
                if use_prefetch and engine:
                    if execution_aware:
                        mem.prefetch_for_node(step.node_name, lookahead=2)
                    else:
                        mem.prefetch(["mlp"])  # arbitrary sequential guess
                for t in step.required_tensors:
                    results.append(mem.get(t))

            if engine:
                engine.wait_all()
                engine.shutdown()
            return results

    res_no_prefetch = execute_workload(use_prefetch=False, execution_aware=False)
    res_seq_prefetch = execute_workload(use_prefetch=True, execution_aware=False)
    res_exec_prefetch = execute_workload(use_prefetch=True, execution_aware=True)

    assert res_no_prefetch == res_seq_prefetch == res_exec_prefetch
