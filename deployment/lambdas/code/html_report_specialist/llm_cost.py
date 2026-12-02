"""Estimated LLM cost for the downloadable report: recorded tokens times registry list prices.

Mirrors ``ui/src/llmCost.js`` so the offline report and the Reports page agree. Nothing here
is billed data. A step that called no model costs exactly $0.00; a model with no price is never
counted as free: it is listed as unpriced and the figure carries a "+". Cache and batch or
priority discounts are not modelled.
"""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from typing import Any, Mapping

logger = logging.getLogger(__name__)

_GEO_PREFIX = re.compile(r"^(us|eu|apac|global|us-gov|jp|au)\.")

Prices = Mapping[str, Mapping[str, float]]


@dataclass
class Cost:
    usd: float = 0.0
    unpriced_models: list[str] = field(default_factory=list)
    approximate: bool = False
    tokens_incomplete: bool = False


def load_prices(s3: Any) -> dict[str, dict[str, float]] | None:
    """Per-million-token prices for every registry model, or None when they cannot be read."""
    bucket = os.environ.get("CONFIG_BUCKET", "")
    if not bucket:
        return None
    prefix = os.environ.get("CONFIG_PREFIX", "").strip("/")
    key = f"{prefix}/config/model_registry.json" if prefix else "config/model_registry.json"
    try:
        body = s3.get_object(Bucket=bucket, Key=key)["Body"].read()
        models = json.loads(body.decode("utf-8")).get("models", {})
    except Exception as error:  # noqa: BLE001 - cost is an extra; the report must still build
        logger.warning("Model prices unavailable (%s); the report will show costs as unknown", error)
        return None
    prices: dict[str, dict[str, float]] = {}
    for model_id, spec in (models.items() if isinstance(models, dict) else []):
        if isinstance(spec, dict) and isinstance(spec.get("price_in"), (int, float)) and isinstance(
            spec.get("price_out"), (int, float)
        ):
            prices[str(model_id)] = {"price_in": float(spec["price_in"]), "price_out": float(spec["price_out"])}
    return prices


def price_for(model_id: Any, prices: Prices | None) -> Mapping[str, float] | None:
    if not model_id or not prices:
        return None
    if model_id in prices:
        return prices[model_id]
    bare = _GEO_PREFIX.sub("", str(model_id))
    for candidate, price in prices.items():
        if _GEO_PREFIX.sub("", candidate) == bare:
            return price
    return None


def _tokens(value: Any) -> float:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0 else 0.0


def _cost_of(tokens_in: Any, tokens_out: Any, price: Mapping[str, float]) -> float:
    return (_tokens(tokens_in) * price["price_in"] + _tokens(tokens_out) * price["price_out"]) / 1e6


def _unpriced(cost: Cost, model_id: Any) -> None:
    name = str(model_id or "unknown model")
    if name not in cost.unpriced_models:
        cost.unpriced_models.append(name)


def cost_of_usage(usage: Any, prices: Prices | None) -> Cost:
    """The cost of one step's recorded usage: exact per-model totals, else a single model, else listed calls."""
    cost = Cost()
    if not isinstance(usage, dict) or not usage.get("calls"):
        return cost
    cost.tokens_incomplete = bool(usage.get("calls_without_usage"))

    by_model = usage.get("by_model")
    if isinstance(by_model, dict) and by_model:
        for model_id, bucket in by_model.items():
            price = price_for(model_id, prices)
            if price and isinstance(bucket, dict):
                cost.usd += _cost_of(bucket.get("input_tokens"), bucket.get("output_tokens"), price)
            else:
                _unpriced(cost, model_id)
        return cost

    models = [m for m in usage.get("models", []) if isinstance(m, str)] if isinstance(usage.get("models"), list) else []
    if len(models) == 1:
        price = price_for(models[0], prices)
        if price:
            cost.usd += _cost_of(usage.get("input_tokens"), usage.get("output_tokens"), price)
        else:
            _unpriced(cost, models[0])
        return cost

    detail = [c for c in usage.get("detail", []) if isinstance(c, dict) and c.get("status") == "complete"] if isinstance(
        usage.get("detail"), list
    ) else []
    seen_in = seen_out = 0.0
    for call in detail:
        seen_in += _tokens(call.get("input_tokens"))
        seen_out += _tokens(call.get("output_tokens"))
        price = price_for(call.get("model_id"), prices)
        if price:
            cost.usd += _cost_of(call.get("input_tokens"), call.get("output_tokens"), price)
        else:
            _unpriced(cost, call.get("model_id"))
    rest_in = max(_tokens(usage.get("input_tokens")) - seen_in, 0.0)
    rest_out = max(_tokens(usage.get("output_tokens")) - seen_out, 0.0)
    if rest_in or rest_out:
        cost.approximate = True
        last = detail[-1].get("model_id") if detail else (models[-1] if models else None)
        price = price_for(last, prices)
        if price:
            cost.usd += _cost_of(rest_in, rest_out, price)
        else:
            _unpriced(cost, last)
    if not detail and len(models) > 1:
        cost.approximate = True
    return cost


def merge(costs: list[Cost | None]) -> Cost | None:
    """A sum that is unknown (None) if any part is unknown, so a gap never reads as a smaller total."""
    total = Cost()
    for cost in costs:
        if cost is None:
            return None
        total.usd += cost.usd
        total.approximate = total.approximate or cost.approximate
        total.tokens_incomplete = total.tokens_incomplete or cost.tokens_incomplete
        for model_id in cost.unpriced_models:
            _unpriced(total, model_id)
    return total


def step_cost(usage: Any, prices: Prices | None) -> Cost | None:
    """None when the step made model calls but there are no prices to price them with."""
    if prices is None and isinstance(usage, dict) and usage.get("calls"):
        return None
    return cost_of_usage(usage, prices)


def audit_cost(record: dict[str, Any], prices: Prices | None) -> Cost | None:
    """A page audit record from before usage was stored has no usage key: unknown, not $0.00."""
    if "usage" not in record:
        return None
    return step_cost(record.get("usage"), prices)


def format_cost(cost: Cost | None) -> str:
    if cost is None:
        return "—"
    usd = cost.usd
    text = "$0.00" if usd == 0 else f"${usd:.4f}" if usd < 0.01 else f"${usd:.2f}"
    floor = bool(cost.unpriced_models) or cost.tokens_incomplete
    return f"{'≈' if cost.approximate else ''}{text}{'+' if floor else ''}"


def cost_note(cost: Cost | None) -> str:
    if cost is None:
        return "Prices were not available when this report was built"
    notes = []
    if cost.unpriced_models:
        notes.append(f"No price for {', '.join(cost.unpriced_models)}, so it is not counted")
    if cost.tokens_incomplete:
        notes.append("A call returned no token usage, so this is a floor")
    if cost.approximate:
        notes.append("Model split was not recorded for every call; part of this is estimated from the listed calls")
    return ". ".join(notes)
