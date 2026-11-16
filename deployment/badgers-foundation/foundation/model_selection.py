"""One parser for a manifest's ``model_selections`` block.

There used to be two, and they had drifted in opposite directions:

* ``specialist_foundation._get_model_selection`` returned a 4-tuple carrying only
  ``extended_thinking`` and ``budget_tokens``. It never read ``adaptive_thinking`` or
  ``effort``, so those settings were dropped before ``invoke_model`` was ever called.
* ``correlation_specialist.lambda_handler._get_model_config`` did read ``adaptive_thinking``
  and ``effort`` for the primary model, but flattened ``fallback_list`` to bare model-ID
  strings, discarding every per-fallback thinking setting.

Between them, no caller could express "fall back to a different model *and* keep thinking
on". `correlation_specialist` is the only built-in manifest that uses adaptive thinking, and
it worked only because it carried its own parser — any other specialist declaring the same
setting would silently lose it.

This module is the single source of that parsing. It returns a dict rather than a tuple
specifically so that adding a field later cannot silently change what an existing caller
unpacks.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

#: Effort levels accepted by both Claude (`output_config.effort`) and Nova 2
#: (`reasoningConfig.maxReasoningEffort`). Claude also documents `xhigh` and `max`, but only
#: for specific Opus models, so they are not offered here — see the migration plan.
VALID_EFFORT = ("low", "medium", "high")

DEFAULT_EFFORT = "high"


class ModelSelectionError(ValueError):
    """Raised when a manifest's model_selections block cannot be parsed."""


def _thinking_from(entry: Dict[str, Any]) -> Dict[str, Any]:
    """Pull the four thinking fields off one primary or fallback entry."""
    effort = entry.get("effort", DEFAULT_EFFORT)
    if effort not in VALID_EFFORT:
        raise ModelSelectionError(
            f"effort must be one of {list(VALID_EFFORT)}, got {effort!r}"
        )
    return {
        "extended_thinking": bool(entry.get("extended_thinking", False)),
        "budget_tokens": entry.get("budget_tokens"),
        "adaptive_thinking": bool(entry.get("adaptive_thinking", False)),
        "effort": effort,
    }


def _normalise_entry(entry: Any, where: str) -> Dict[str, Any]:
    """Normalise a primary or fallback entry to a full dict.

    Accepts the dict shape and the legacy bare-string shape. A string carries no thinking
    settings, which is a property of the shape rather than an omission — 26 of the 27
    built-in manifests use it.
    """
    if isinstance(entry, str):
        if not entry:
            raise ModelSelectionError(f"{where}: model ID is empty")
        return {
            "model_id": entry,
            "extended_thinking": False,
            "budget_tokens": None,
            "adaptive_thinking": False,
            "effort": DEFAULT_EFFORT,
        }

    if not isinstance(entry, dict):
        raise ModelSelectionError(
            f"{where}: expected an object or a model ID string, "
            f"got {type(entry).__name__}"
        )

    model_id = entry.get("model_id")
    if not model_id:
        raise ModelSelectionError(f"{where}: model_id is required")

    result = {"model_id": model_id}
    result.update(_thinking_from(entry))
    return result


def parse_model_selection(config: Dict[str, Any]) -> Dict[str, Any]:
    """Parse a specialist manifest into a complete model-selection structure.

    Args:
        config: the manifest's ``specialist`` block (or the manifest itself).

    Returns:
        ``{model_id, extended_thinking, budget_tokens, adaptive_thinking, effort,
        fallback_list}`` where every ``fallback_list`` entry has that same shape minus
        ``fallback_list``. Nothing is dropped.

    Raises:
        ModelSelectionError: on a malformed block. Raising beats defaulting here — a
        silently defaulted model ID is how a specialist ends up invoking something nobody
        chose.
    """
    selections = config.get("model_selections")

    if selections:
        primary = selections.get("primary")
        if not primary:
            raise ModelSelectionError("model_selections.primary is required")

        result = _normalise_entry(primary, "model_selections.primary")

        fallbacks: List[Dict[str, Any]] = []
        for index, entry in enumerate(selections.get("fallback_list") or []):
            fallbacks.append(
                _normalise_entry(entry, f"model_selections.fallback_list[{index}]")
            )
        result["fallback_list"] = fallbacks
        return result

    # Legacy format: model_id plus an optional single fallback_model_id.
    model_id = config.get("model_id")
    if not model_id:
        raise ModelSelectionError("model_id or model_selections.primary is required")

    result = _normalise_entry(model_id, "model_id")
    fallback_model_id = config.get("fallback_model_id")
    result["fallback_list"] = (
        [_normalise_entry(fallback_model_id, "fallback_model_id")]
        if fallback_model_id
        else []
    )
    return result


def max_tokens_from(config: Dict[str, Any], default: Optional[int] = None) -> Optional[int]:
    """Read the manifest's output-token cap, ``max_output_tokens``, or ``default``.

    This is the hard limit sent as the model's maximum output (for a thinking model it also
    covers the thinking tokens). It is not ``expected_output_tokens``: that field is the typical
    output length the pricing calculator uses for cost estimates, and several specialists'
    real outputs are longer, so it must never be sent as a limit.

    Separate from ``parse_model_selection`` because it lives outside the ``model_selections``
    block, at the top level of the specialist manifest.
    """
    value = config.get("max_output_tokens", default)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"max_output_tokens must be a positive integer, got {value!r}")
    return value


def resolve_max_tokens(
    config: Dict[str, Any], global_default: int, estimate: Optional[int] = None
) -> int:
    """The output-token limit for one call.

    ``estimate`` is the per-request complexity estimate (opt-in) and is used when given; then
    the manifest's ``max_output_tokens``; then the deployment-wide ``global_default``. The
    manifest value is also a ceiling on the estimate, so a request-time toggle cannot lift a
    specialist above the limit its configuration sets.
    """
    cap = max_tokens_from(config)
    tokens = estimate or cap or global_default
    return min(tokens, cap) if cap else tokens


DYNAMIC_TOKENS_DEFAULT: Dict[str, Any] = {
    "weights": {"text_ratio": 0.2, "entropy": 0.3, "edge_density": 0.3, "color_std": 0.2},
    "thresholds": [
        {"max_score": 0.20, "max_tokens": 8000},
        {"max_score": 0.30, "max_tokens": 12000},
        {"max_score": 0.45, "max_tokens": 16000},
        {"max_score": 1.00, "max_tokens": 24000},
    ],
}


def dynamic_tokens_config(config: Dict[str, Any]) -> Dict[str, Any]:
    """The complexity-estimate settings: the manifest's ``dynamic_tokens`` block or the default.

    The estimate is opt-in per request. A manifest may tune it, so the block is validated here
    (and by the staging check) instead of being trusted: weights are non-negative numbers for
    the four image measures, and thresholds are ascending ``max_score`` steps, each with a
    positive integer ``max_tokens``, ending at a score of 1 or more so every image maps to a
    step.
    """
    block = config.get("dynamic_tokens")
    if block is None:
        return {
            "weights": dict(DYNAMIC_TOKENS_DEFAULT["weights"]),
            "thresholds": [dict(t) for t in DYNAMIC_TOKENS_DEFAULT["thresholds"]],
        }
    if not isinstance(block, dict):
        raise ValueError("dynamic_tokens must be an object with weights and thresholds")
    weights = block.get("weights")
    expected = set(DYNAMIC_TOKENS_DEFAULT["weights"])
    if not isinstance(weights, dict) or set(weights) != expected:
        raise ValueError(f"dynamic_tokens.weights must set exactly {sorted(expected)}")
    for name, weight in weights.items():
        if isinstance(weight, bool) or not isinstance(weight, (int, float)) or weight < 0:
            raise ValueError(f"dynamic_tokens.weights.{name} must be a number of 0 or more")
    thresholds = block.get("thresholds")
    if not isinstance(thresholds, list) or not thresholds:
        raise ValueError("dynamic_tokens.thresholds must be a non-empty list")
    previous = -1.0
    for step in thresholds:
        if not isinstance(step, dict) or set(step) != {"max_score", "max_tokens"}:
            raise ValueError("each dynamic_tokens threshold needs max_score and max_tokens")
        score, tokens = step["max_score"], step["max_tokens"]
        if isinstance(score, bool) or not isinstance(score, (int, float)) or score <= previous:
            raise ValueError("dynamic_tokens thresholds must have ascending max_score values")
        if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens <= 0:
            raise ValueError("dynamic_tokens max_tokens must be a positive integer")
        previous = score
    if previous < 1:
        raise ValueError("the last dynamic_tokens threshold must have max_score of 1 or more")
    return {"weights": dict(weights), "thresholds": [dict(t) for t in thresholds]}


#: What a specialist can require of the model it runs on. ``vision`` means the model must
#: accept image input; a specialist that sends the page to the model needs it.
VALID_REQUIREMENTS = frozenset({"vision"})


def requirements_from(config: Dict[str, Any]) -> List[str]:
    """Read the manifest's optional ``requires`` list (for example ``["vision"]``).

    The model mapping only offers a specialist models that meet every requirement it names.
    An unknown requirement raises, so a typo cannot silently lift a restriction.
    """
    value = config.get("requires", [])
    if not isinstance(value, list) or any(not isinstance(item, str) for item in value):
        raise ValueError("requires must be a list of requirement names")
    unknown = sorted(set(value) - VALID_REQUIREMENTS)
    if unknown:
        raise ValueError(
            f"unknown requirement(s) {unknown}; valid requirements are {sorted(VALID_REQUIREMENTS)}"
        )
    return list(dict.fromkeys(value))


def temperature_from(config: Dict[str, Any], default: float) -> float:
    """Read the manifest's optional ``temperature`` (0 to 1), or ``default``.

    The runtime still raises it to 1 for a Claude model that is thinking, and leaves it out of
    a request for a model whose registry entry does not list it as an accepted parameter.
    """
    value = config.get("temperature", default)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ValueError(f"temperature must be a number from 0 to 1, got {value!r}")
    return float(value)
