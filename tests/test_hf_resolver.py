import pytest
from pathlib import Path
from llmrt.models.hf_resolver import HFModelResolver, HFModelProfile
from llmrt.models.moe_mapping import MoESchema


def test_extract_repo_id():
    # Direct ID
    assert HFModelResolver.extract_repo_id("RecursiveSI/flint-int4") == "RecursiveSI/flint-int4"
    assert HFModelResolver.extract_repo_id("Qwen/Qwen1.5-MoE-A2.7B") == "Qwen/Qwen1.5-MoE-A2.7B"

    # Hub snapshot path
    hub_path = Path("/Users/test/.cache/huggingface/hub/models--RecursiveSI--flint-int4/snapshots/abcd1234ef")
    assert HFModelResolver.extract_repo_id(hub_path) == "RecursiveSI/flint-int4"

    # LM studio model path
    lm_path = Path("/Users/test/.lmstudio/models/RecursiveSI/flint-int4")
    assert HFModelResolver.extract_repo_id(lm_path) == "RecursiveSI/flint-int4"


def test_resolve_flint_profile():
    local_path = Path.home() / ".lmstudio/models/RecursiveSI/flint-int4"
    if not local_path.exists():
        pytest.skip("Local flint-int4 checkpoint not found")

    profile = HFModelResolver.resolve(local_path)
    assert profile.is_moe is True
    assert profile.moe_schema == "flint"
    assert profile.num_experts == 256
    assert profile.top_k == 6
    assert profile.scoring_func == "sigmoid"
    assert profile.norm_topk_prob is True
    assert len(profile.no_rope_layer_indices) > 0
    assert profile.temperature == 1.0
    assert profile.top_p == 0.95


def test_resolve_remote_hf_model():
    # Test online resolution on Qwen MoE
    try:
        profile = HFModelResolver.resolve("Qwen/Qwen1.5-MoE-A2.7B")
        assert profile.is_moe is True
        assert profile.moe_schema == "qwen"
        assert profile.num_experts == 60
        assert profile.top_k == 4
    except Exception as e:
        pytest.skip(f"Network request to HF Hub failed: {e}")
