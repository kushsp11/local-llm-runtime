"""Settings and Named Configuration Profiles for local-llm-runtime.

Provides persistent settings management across server restarts with:
- System and runtime device-memory limit management (distinct from disk or total system RAM).
- Dedicated KV-cache memory budgeting.
- Per-model customization taking precedence over global defaults.
- Named settings profiles (e.g., Default, Low Memory, High Performance).
"""
from __future__ import annotations

import dataclasses
import json
import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_SETTINGS_DIR = Path.home() / ".llmrt"
DEFAULT_SETTINGS_PATH = DEFAULT_SETTINGS_DIR / "settings.json"


@dataclasses.dataclass
class ModelSettings:
    """Runtime execution and memory settings for a model."""
    budget_gb: float = 2.0
    kv_budget_mb: float = 256.0
    execution_mode: str = "adaptive"  # "adaptive", "pipelined", "segmented"
    quantize_weights: bool = False
    quant_bits: int = 4
    quant_group_size: int = 64
    quantize_kv: bool = False
    kv_quant_bits: int = 8
    kv_quant_group_size: int = 32
    speculative: bool = False
    speculative_k: int = 4
    repetition_penalty: float = 1.15
    pin_model: bool = False
    idle_ttl_minutes: int = 0
    show_reasoning: bool = False

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelSettings:
        valid_fields = {f.name for f in dataclasses.fields(cls)}
        filtered = {k: v for k, v in data.items() if k in valid_fields}
        if "budget_gb" in filtered:
            filtered["budget_gb"] = float(filtered["budget_gb"])
        if "kv_budget_mb" in filtered:
            filtered["kv_budget_mb"] = float(filtered["kv_budget_mb"])
        if "repetition_penalty" in filtered:
            filtered["repetition_penalty"] = float(filtered["repetition_penalty"])
        if "quant_bits" in filtered:
            filtered["quant_bits"] = int(filtered["quant_bits"])
        if "quant_group_size" in filtered:
            filtered["quant_group_size"] = int(filtered["quant_group_size"])
        if "speculative_k" in filtered:
            filtered["speculative_k"] = int(filtered["speculative_k"])
        if "idle_ttl_minutes" in filtered:
            filtered["idle_ttl_minutes"] = int(filtered["idle_ttl_minutes"])
        if "quantize_weights" in filtered:
            filtered["quantize_weights"] = bool(filtered["quantize_weights"])
        if "quantize_kv" in filtered:
            filtered["quantize_kv"] = bool(filtered["quantize_kv"])
        if "kv_quant_bits" in filtered:
            filtered["kv_quant_bits"] = int(filtered["kv_quant_bits"])
        if "kv_quant_group_size" in filtered:
            filtered["kv_quant_group_size"] = int(filtered["kv_quant_group_size"])
        if "speculative" in filtered:
            filtered["speculative"] = bool(filtered["speculative"])
        if "pin_model" in filtered:
            filtered["pin_model"] = bool(filtered["pin_model"])
        if "show_reasoning" in filtered:
            filtered["show_reasoning"] = bool(filtered["show_reasoning"])
        return cls(**filtered)


@dataclasses.dataclass
class SettingsProfile:
    """Named profile grouping defaults and per-model overrides."""
    name: str
    description: str = ""
    defaults: ModelSettings = dataclasses.field(default_factory=ModelSettings)
    per_model: dict[str, dict[str, Any]] = dataclasses.field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "defaults": self.defaults.to_dict(),
            "per_model": self.per_model,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SettingsProfile:
        name = data.get("name", "custom")
        desc = data.get("description", "")
        defaults = ModelSettings.from_dict(data.get("defaults", {}))
        per_model = data.get("per_model", {})
        return cls(name=name, description=desc, defaults=defaults, per_model=per_model)


def get_builtin_profiles() -> dict[str, SettingsProfile]:
    """Standard initial profiles with tested device memory configurations."""
    return {
        "default": SettingsProfile(
            name="default",
            description="Balanced (Default) — 2.0 GB device limit, 256 MB KV cache, adaptive execution",
            defaults=ModelSettings(
                budget_gb=2.0,
                kv_budget_mb=256.0,
                execution_mode="adaptive",
                quantize_weights=False,
                quant_bits=4,
                quant_group_size=64,
                speculative=False,
                speculative_k=4,
                repetition_penalty=1.15,
                pin_model=False,
                idle_ttl_minutes=0,
            ),
            per_model={},
        ),
        "low_memory": SettingsProfile(
            name="low_memory",
            description="Low Memory / Minimal — 1.0 GB strict device limit, 128 MB KV, segmented streaming",
            defaults=ModelSettings(
                budget_gb=1.0,
                kv_budget_mb=128.0,
                execution_mode="segmented",
                quantize_weights=True,
                quant_bits=4,
                quant_group_size=64,
                quantize_kv=True,
                kv_quant_bits=8,
                speculative=False,
                speculative_k=4,
                repetition_penalty=1.15,
                pin_model=False,
                idle_ttl_minutes=15,
            ),
            per_model={},
        ),
        "performance": SettingsProfile(
            name="performance",
            description="High Performance — 8.0 GB device budget, 1 GB KV cache, pipelined + speculative",
            defaults=ModelSettings(
                budget_gb=8.0,
                kv_budget_mb=1024.0,
                execution_mode="pipelined",
                quantize_weights=False,
                quant_bits=4,
                quant_group_size=64,
                speculative=True,
                speculative_k=4,
                repetition_penalty=1.15,
                pin_model=True,
                idle_ttl_minutes=0,
            ),
            per_model={},
        ),
    }


class SettingsManager:
    """Manages persistence and resolution of settings profiles across server restarts."""

    def __init__(self, config_path: Path | str | None = None) -> None:
        if config_path is not None:
            self.config_path = Path(config_path)
        else:
            env_path = os.environ.get("LLMRT_SETTINGS_PATH")
            self.config_path = Path(env_path) if env_path else DEFAULT_SETTINGS_PATH

        self.active_profile_name = "default"
        self.profiles: dict[str, SettingsProfile] = get_builtin_profiles()
        self.load()

    def load(self) -> None:
        """Load settings profiles from disk, preserving defaults for missing fields."""
        if not self.config_path.exists():
            return
        try:
            with open(self.config_path, "r", encoding="utf-8") as f:
                raw = json.load(f)
            self.active_profile_name = raw.get("active_profile", "default")
            loaded_profiles = raw.get("profiles", {})
            for name, p_data in loaded_profiles.items():
                self.profiles[name] = SettingsProfile.from_dict(p_data)
            if self.active_profile_name not in self.profiles:
                self.active_profile_name = "default"
        except Exception as e:
            logger.warning("Could not load settings from %s: %s; using default profiles.", self.config_path, e)

    def save(self) -> None:
        """Persist settings profiles atomically to disk."""
        try:
            self.config_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "active_profile": self.active_profile_name,
                "profiles": {k: p.to_dict() for k, p in self.profiles.items()},
            }
            tmp_path = self.config_path.with_suffix(".tmp")
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            tmp_path.replace(self.config_path)
        except Exception as e:
            logger.error("Failed to save settings to %s: %s", self.config_path, e)

    def get_active_profile(self) -> SettingsProfile:
        """Return the current active SettingsProfile."""
        if self.active_profile_name not in self.profiles:
            self.active_profile_name = "default"
        return self.profiles[self.active_profile_name]

    def set_active_profile(self, name: str) -> SettingsProfile:
        """Switch active profile by name."""
        if name not in self.profiles:
            raise KeyError(f"Unknown profile: {name}")
        self.active_profile_name = name
        self.save()
        return self.profiles[name]

    def save_profile(
        self,
        name: str,
        defaults: dict[str, Any] | ModelSettings | None = None,
        per_model: dict[str, dict[str, Any]] | None = None,
        description: str = "",
    ) -> SettingsProfile:
        """Create or update a named profile."""
        if not name or not name.strip():
            raise ValueError("Profile name cannot be empty")
        name = name.strip()

        existing = self.profiles.get(name)
        if defaults is None:
            model_defaults = existing.defaults if existing else ModelSettings()
        elif isinstance(defaults, ModelSettings):
            model_defaults = defaults
        else:
            base = existing.defaults.to_dict() if existing else ModelSettings().to_dict()
            base.update(defaults)
            model_defaults = ModelSettings.from_dict(base)

        merged_per_model = dict(existing.per_model) if existing else {}
        if per_model is not None:
            merged_per_model.update(per_model)

        prof = SettingsProfile(
            name=name,
            description=description or (existing.description if existing else f"User profile: {name}"),
            defaults=model_defaults,
            per_model=merged_per_model,
        )
        self.profiles[name] = prof
        self.save()
        return prof

    def delete_profile(self, name: str) -> bool:
        """Delete a profile if it is not a protected builtin."""
        if name in ("default", "low_memory", "performance"):
            raise ValueError(f"Cannot delete protected profile '{name}'")
        if name not in self.profiles:
            return False
        del self.profiles[name]
        if self.active_profile_name == name:
            self.active_profile_name = "default"
        self.save()
        return True

    def _normalize_model_keys(self, model_identifier: str) -> list[str]:
        """Produce search candidates (exact path, basename, lowercase name) for a model."""
        p = Path(model_identifier)
        keys = [model_identifier, p.name, p.stem]
        keys.extend([k.lower() for k in keys])
        # Deduplicate while preserving order
        seen = set()
        out = []
        for k in keys:
            if k and k not in seen:
                seen.add(k)
                out.append(k)
        return out

    def resolve_settings_for_model(self, model_identifier: str | None) -> ModelSettings:
        """Resolve settings for a specific model: per-model overrides take precedence over defaults."""
        profile = self.get_active_profile()
        base_dict = profile.defaults.to_dict()

        if model_identifier:
            for k in self._normalize_model_keys(model_identifier):
                if k in profile.per_model:
                    overrides = profile.per_model[k]
                    base_dict.update(overrides)
                    break

        return ModelSettings.from_dict(base_dict)

    def save_model_settings(
        self,
        model_identifier: str,
        settings: dict[str, Any],
        profile_name: str | None = None,
    ) -> SettingsProfile:
        """Save per-model settings in the active profile (or specified profile)."""
        target_name = profile_name or self.active_profile_name
        profile = self.profiles.get(target_name)
        if profile is None:
            profile = self.get_active_profile()

        key = Path(model_identifier).name
        cur = profile.per_model.get(key, {})
        valid = {f.name for f in dataclasses.fields(ModelSettings)}
        for k, v in settings.items():
            if k in valid:
                cur[k] = v
        profile.per_model[key] = cur
        self.save()
        return profile

    def to_dict(self, current_model: str | None = None) -> dict[str, Any]:
        """Serialize settings and profiles status for UI and REST consumption."""
        active = self.get_active_profile()
        resolved = self.resolve_settings_for_model(current_model)
        return {
            "active_profile": self.active_profile_name,
            "profiles": [p.to_dict() for p in self.profiles.values()],
            "active_profile_defaults": active.defaults.to_dict(),
            "per_model_settings": active.per_model,
            "resolved_settings": resolved.to_dict(),
        }

