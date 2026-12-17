// Estimated LLM cost from the tokens a run recorded and the registry's per-million prices.
//
// Nothing here is billed data: it is tokens x list price. A step that called no model costs
// exactly 0. A model with no price is never counted as free: it is reported as unpriced, so
// the total reads "or more" instead of silently dropping it. Cache read/write tokens and
// batch or priority discounts are not modelled.

// Inference-profile prefixes. A call can be recorded as "us.anthropic.x" while the registry
// lists "anthropic.x" (or the reverse), so match with the prefix removed as a second try.
const GEO_PREFIX = /^(us|eu|apac|global|us-gov|jp|au)\./

export function priceFor(modelId, prices) {
  if (!modelId || !prices) return null
  const exact = prices[modelId]
  if (exact) return exact
  const bare = String(modelId).replace(GEO_PREFIX, '')
  for (const [id, price] of Object.entries(prices)) {
    if (id.replace(GEO_PREFIX, '') === bare) return price
  }
  return null
}

const tokens = value => (typeof value === 'number' && Number.isFinite(value) && value > 0 ? value : 0)

// Dollars for one model's tokens at its per-million prices.
export function costOf(inputTokens, outputTokens, price) {
  return (tokens(inputTokens) * price.price_in + tokens(outputTokens) * price.price_out) / 1e6
}

const emptyCost = () => ({ usd: 0, unpriced_models: [], approximate: false, tokens_incomplete: false })

function addUnpriced(result, modelId) {
  const name = modelId || 'unknown model'
  if (!result.unpriced_models.includes(name)) result.unpriced_models.push(name)
}

// The cost of one step's recorded usage ({calls, input_tokens, output_tokens, models,
// by_model, detail, ...}). Prefers exact per-model totals (by_model), then per-call detail,
// then a single recorded model; anything coarser is flagged approximate.
export function costOfUsage(usage, prices) {
  const result = emptyCost()
  if (!usage || !usage.calls) return result
  result.tokens_incomplete = Boolean(usage.calls_without_usage)

  const byModel = usage.by_model && typeof usage.by_model === 'object' ? usage.by_model : null
  if (byModel && Object.keys(byModel).length) {
    for (const [modelId, bucket] of Object.entries(byModel)) {
      const price = priceFor(modelId, prices)
      if (price) result.usd += costOf(bucket.input_tokens, bucket.output_tokens, price)
      else addUnpriced(result, modelId)
    }
    return result
  }

  const detail = Array.isArray(usage.detail) ? usage.detail.filter(call => call && call.status === 'complete') : []
  const models = Array.isArray(usage.models) ? usage.models : []
  if (models.length === 1) {
    const price = priceFor(models[0], prices)
    if (price) result.usd += costOf(usage.input_tokens, usage.output_tokens, price)
    else addUnpriced(result, models[0])
    return result
  }

  // Several models and no per-model totals (a report from before they were recorded).
  // Price the calls listed; tokens beyond the list are priced at the last listed model.
  let inSeen = 0
  let outSeen = 0
  for (const call of detail) {
    inSeen += tokens(call.input_tokens)
    outSeen += tokens(call.output_tokens)
    const price = priceFor(call.model_id, prices)
    if (price) result.usd += costOf(call.input_tokens, call.output_tokens, price)
    else addUnpriced(result, call.model_id)
  }
  const restIn = Math.max(tokens(usage.input_tokens) - inSeen, 0)
  const restOut = Math.max(tokens(usage.output_tokens) - outSeen, 0)
  if (restIn || restOut) {
    result.approximate = true
    const lastModel = detail.length ? detail[detail.length - 1].model_id : models[models.length - 1]
    const price = priceFor(lastModel, prices)
    if (price) result.usd += costOf(restIn, restOut, price)
    else addUnpriced(result, lastModel)
  }
  if (!detail.length && models.length > 1) result.approximate = true
  return result
}

export function mergeCosts(costs) {
  const total = emptyCost()
  for (const cost of costs) {
    if (!cost) continue
    total.usd += cost.usd
    total.approximate = total.approximate || cost.approximate
    total.tokens_incomplete = total.tokens_incomplete || cost.tokens_incomplete
    for (const model of cost.unpriced_models) addUnpriced(total, model)
  }
  return total
}

// "$0.00" for nothing; four places under a cent so a small page does not round to zero.
export function formatCost(cost) {
  if (!cost) return '—'
  const usd = cost.usd
  const text = usd === 0 ? '$0.00' : usd < 0.01 ? `$${usd.toFixed(4)}` : `$${usd.toFixed(2)}`
  const floor = cost.unpriced_models.length || cost.tokens_incomplete
  return `${cost.approximate ? '≈' : ''}${text}${floor ? '+' : ''}`
}

// Why a figure carries a "+" or "≈", for a tooltip.
export function costNote(cost) {
  if (!cost) return ''
  const notes = []
  if (cost.unpriced_models.length) notes.push(`No price for ${cost.unpriced_models.join(', ')}, so it is not counted`)
  if (cost.tokens_incomplete) notes.push('A call returned no token usage, so this is a floor')
  if (cost.approximate) notes.push('Model split was not recorded for every call; part of this is estimated from the listed calls')
  return notes.join('. ')
}
