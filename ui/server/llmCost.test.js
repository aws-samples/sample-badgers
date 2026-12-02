import assert from 'node:assert/strict';
import test from 'node:test';
import { costNote, costOf, costOfUsage, formatCost, mergeCosts, priceFor } from './llmCost.js';

const prices = {
  'us.anthropic.claude-sonnet-4-6': { price_in: 3, price_out: 15 },
  'amazon.nova-lite-v1:0': { price_in: 0.1, price_out: 0.4 },
};

test('a model is priced by exact id, or by id with the geo prefix removed', () => {
  assert.equal(priceFor('us.anthropic.claude-sonnet-4-6', prices).price_in, 3);
  assert.equal(priceFor('global.anthropic.claude-sonnet-4-6', prices).price_in, 3);
  assert.equal(priceFor('us.amazon.nova-lite-v1:0', prices).price_in, 0.1);
  assert.equal(priceFor('mystery', prices), null);
  assert.equal(priceFor('', prices), null);
});

test('cost is tokens times the per-million price', () => {
  assert.equal(costOf(1_000_000, 1_000_000, { price_in: 3, price_out: 15 }), 18);
  assert.equal(costOf(null, undefined, { price_in: 3, price_out: 15 }), 0);
});

test('a step with no model call costs exactly $0.00', () => {
  for (const usage of [undefined, null, {}, { calls: 0 }]) {
    const cost = costOfUsage(usage, prices);
    assert.equal(cost.usd, 0);
    assert.equal(formatCost(cost), '$0.00');
  }
});

test('exact per-model totals are preferred', () => {
  const usage = {
    calls: 3, input_tokens: 3_000_000, output_tokens: 1_000_000,
    by_model: {
      'us.anthropic.claude-sonnet-4-6': { calls: 2, input_tokens: 2_000_000, output_tokens: 1_000_000 },
      'amazon.nova-lite-v1:0': { calls: 1, input_tokens: 1_000_000, output_tokens: 0 },
    },
  };
  const cost = costOfUsage(usage, prices);
  assert.ok(Math.abs(cost.usd - (6 + 15 + 0.1)) < 1e-9);
  assert.equal(cost.approximate, false);
});

test('a single recorded model prices the step totals', () => {
  const cost = costOfUsage({ calls: 2, input_tokens: 1_000_000, output_tokens: 0, models: ['us.anthropic.claude-sonnet-4-6'] }, prices);
  assert.equal(cost.usd, 3);
  assert.equal(cost.approximate, false);
});

test('an unpriced model is reported and never counted as free', () => {
  const cost = costOfUsage({ calls: 1, input_tokens: 500, output_tokens: 500, models: ['mystery'] }, prices);
  assert.equal(cost.usd, 0);
  assert.deepEqual(cost.unpriced_models, ['mystery']);
  assert.equal(formatCost(cost), '$0.00+');
  assert.match(costNote(cost), /No price for mystery/);
});

test('older records with several models are priced from the listed calls and marked approximate', () => {
  const usage = {
    calls: 3, input_tokens: 3_000_000, output_tokens: 0, models: ['us.anthropic.claude-sonnet-4-6', 'amazon.nova-lite-v1:0'],
    detail: [
      { status: 'complete', model_id: 'us.anthropic.claude-sonnet-4-6', input_tokens: 1_000_000, output_tokens: 0 },
      { status: 'complete', model_id: 'amazon.nova-lite-v1:0', input_tokens: 1_000_000, output_tokens: 0 },
    ],
  };
  const cost = costOfUsage(usage, prices);
  assert.ok(Math.abs(cost.usd - (3 + 0.1 + 0.1)) < 1e-9);
  assert.equal(cost.approximate, true);
  assert.match(formatCost(cost), /^≈/);
});

test('failed calls that returned no usage mark the figure a floor', () => {
  const cost = costOfUsage({ calls: 2, calls_without_usage: 1, input_tokens: 0, output_tokens: 0, models: ['us.anthropic.claude-sonnet-4-6'] }, prices);
  assert.equal(cost.tokens_incomplete, true);
  assert.equal(formatCost(cost), '$0.00+');
});

test('totals add the parts and keep every flag', () => {
  const a = costOfUsage({ calls: 1, input_tokens: 1_000_000, output_tokens: 0, models: ['us.anthropic.claude-sonnet-4-6'] }, prices);
  const b = costOfUsage({ calls: 1, input_tokens: 5, output_tokens: 5, models: ['mystery'] }, prices);
  const total = mergeCosts([a, b, null]);
  assert.equal(total.usd, 3);
  assert.deepEqual(total.unpriced_models, ['mystery']);
  assert.equal(formatCost(total), '$3.00+');
});

test('small amounts keep four places so they do not read as zero', () => {
  assert.equal(formatCost({ usd: 0.0042, unpriced_models: [], approximate: false, tokens_incomplete: false }), '$0.0042');
  assert.equal(formatCost({ usd: 12.345, unpriced_models: [], approximate: false, tokens_incomplete: false }), '$12.35');
  assert.equal(formatCost(null), '—');
});
