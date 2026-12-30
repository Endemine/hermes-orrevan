"""Orrevan model provider for Hermes Agent.

Registers one provider, ``orrevan``, for the OpenAI-compatible API at
https://orrevan.com/api/v1. The model picker reads the public model list
(``GET /models``) without sending the API key. The built-in list below is
used while that list has not been read or cannot be reached.
"""

from __future__ import annotations

import json
import logging
import urllib.request
from typing import Any

from providers import register_provider
from providers.base import ProviderProfile

logger = logging.getLogger(__name__)

BASE_URL = "https://orrevan.com/api/v1"
API_KEY_ENV = "ORREVAN_API_KEY"
BASE_URL_ENV = "ORREVAN_BASE_URL"
USER_AGENT = "hermes-provider-orrevan/1.0.0"
MAX_CATALOG_BYTES = 2_000_000

# Weakest first. Orrevan ignores a level a model does not offer, so an
# unsupported level is lowered to the next one the model has.
EFFORT_LADDER = ("none", "minimal", "low", "medium", "high", "xhigh", "max", "ultra")
_LOW_HIGH = ("none", "low", "high")
_LOW_HIGH_MAX = ("none", "low", "high", "max")

# id: (context window, reasoning levels). First entry = default model.
MODELS: dict[str, tuple[int, tuple[str, ...]]] = {
    "orrevan/deepseek-v4.1-flash-unc": (1_048_576, _LOW_HIGH),
    "orrevan/glm53-flash-unc": (1_000_000, _LOW_HIGH),
    "orrevan/qwen4-35b-unc": (1_048_576, _LOW_HIGH),
    "orrevan/kimi-k3.1-pro-abl": (1_048_576, _LOW_HIGH_MAX),
    "orrevan/glm54-abl": (1_048_576, _LOW_HIGH_MAX),
    "orrevan/arlen-1": (1_048_576, _LOW_HIGH_MAX),
    "orrevan/mimo-v26-flash-unc": (1_000_000, _LOW_HIGH),
    "orrevan/mimo-v26-flash-abl": (1_000_000, _LOW_HIGH),
    "orrevan/qwen38-unc": (1_000_000, _LOW_HIGH),
    "orrevan/qwen38-obl": (1_000_000, _LOW_HIGH),
}
AUX_MODEL = "orrevan/glm53-flash-unc"

# Filled by fetch_models(): id -> (context window or None, reasoning levels).
_live: dict[str, tuple[int | None, tuple[str, ...]]] = {}


def parse_catalog(payload: Any) -> dict[str, tuple[int | None, tuple[str, ...]]]:
    """Read ids, context windows and reasoning levels from a ``/models`` answer."""
    rows = payload.get("data") if isinstance(payload, dict) else None
    models: dict[str, tuple[int | None, tuple[str, ...]]] = {}
    for row in rows if isinstance(rows, list) else []:
        if not isinstance(row, dict) or row.get("available") is False:
            continue
        model_id = row.get("id")
        if not isinstance(model_id, str) or not model_id.strip():
            continue
        context = row.get("context_length")
        if isinstance(context, bool) or not isinstance(context, int) or context <= 0:
            context = None
        caps = row.get("capabilities")
        levels = caps.get("reasoning") if isinstance(caps, dict) else None
        # The API lists "off" for "none" and "auto" for "leave it out".
        named = {"none" if level == "off" else level for level in levels or [] if isinstance(level, str)}
        models[model_id.strip()] = (context, tuple(e for e in EFFORT_LADDER if e in named))
    return models


def _model(model: str | None) -> tuple[int | None, tuple[str, ...]] | None:
    key = (model or "").strip()
    built_in = MODELS.get(key)
    live = _live.get(key)
    if live is None:
        return built_in
    return (live[0] or (built_in[0] if built_in else None), live[1])


def effort_for(model: str | None, reasoning_config: Any) -> str | None:
    """The ``reasoning_effort`` to send, or None to keep the model's default."""
    entry = _model(model)
    if not isinstance(reasoning_config, dict) or entry is None or not entry[1]:
        return None
    levels = entry[1]
    wanted = str(reasoning_config.get("effort") or "").strip().lower()
    if reasoning_config.get("enabled") is False or wanted == "none":
        return "none" if "none" in levels else levels[0]
    if wanted not in EFFORT_LADDER:
        return None
    thinking = [level for level in levels if level != "none"]
    if not thinking:
        return None
    rank = EFFORT_LADDER.index(wanted)
    return next((e for e in reversed(thinking) if EFFORT_LADDER.index(e) <= rank), thinking[0])


class OrrevanProfile(ProviderProfile):
    """Orrevan profile: public model list, context windows and reasoning levels."""

    def fetch_models(
        self, *, api_key: str | None = None, base_url: str | None = None, timeout: float = 8.0
    ) -> list[str] | None:
        custom = (base_url or "").strip().rstrip("/")
        if custom and custom != BASE_URL:
            return super().fetch_models(api_key=api_key, base_url=base_url, timeout=timeout)
        request = urllib.request.Request(
            BASE_URL + "/models", headers={"Accept": "application/json", "User-Agent": USER_AGENT}
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                models = parse_catalog(json.loads(response.read(MAX_CATALOG_BYTES)))
        except Exception as exc:  # offline: Hermes shows the built-in list
            logger.debug("orrevan: model list not reachable: %s", exc)
            return None
        if not models:
            return None
        _live.clear()
        _live.update(models)
        return list(models)

    def get_model_context_length(self, model: str) -> int | None:
        entry = _model(model)
        return entry[0] if entry else None

    def supported_reasoning_efforts(self, model: str | None) -> tuple[str, ...] | None:
        entry = _model(model)
        return entry[1] if entry else None

    def build_api_kwargs_extras(
        self, *, reasoning_config: dict | None = None, **context: Any
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        effort = effort_for(context.get("model"), reasoning_config)
        return {}, ({"reasoning_effort": effort} if effort else {})


orrevan = OrrevanProfile(
    name="orrevan",
    display_name="Orrevan",
    description="Orrevan: uncensored and abliterated open-weight models, pay per use",
    signup_url="https://orrevan.com/developers",
    env_vars=(API_KEY_ENV, BASE_URL_ENV),
    base_url=BASE_URL,
    auth_type="api_key",
    fallback_models=tuple(MODELS),
    default_aux_model=AUX_MODEL,
    supports_vision=True,
    # Images inside tool results are not read reliably by every model.
    supports_vision_tool_messages=False,
    model_capabilities={
        model_id: {
            "supports_tools": True,
            "supports_vision": True,
            "supports_reasoning": True,
            "context_window": context,
        }
        for model_id, (context, _levels) in MODELS.items()
    },
)

register_provider(orrevan)
