import { costOf, costOfUsage, formatCost, mergeCosts, priceFor } from './llmCost.js';
// Rebuilds the orchestrating agent's own timeline for one job from the OpenTelemetry spans
// AgentCore writes to the aws/spans log group: every model turn with the tokens Bedrock reported,
// every tool call with its duration, and the time left over. The specialists record their own
// calls on their job rows; this is the part of a run that nothing else records.
//
// Only a short allowlist of fields is ever read from a span (name, timing, token counts, model and
// tool names). Prompts and responses are never requested, stored or returned.

const SESSION_ID = /^[A-Za-z0-9._-]{1,128}$/;
const TRACE_ID = /^[0-9a-f]{32}$/;

const toBig = value => {
    try { return BigInt(String(value).split('.')[0]); } catch { return null; }
};
const toNumber = value => (value === undefined || value === null || value === '' ? null : Number(value));
const seconds = nanos => Number(nanos) / 1e9;
const round2 = value => Math.round(value * 100) / 100;

/** Logs Insights result rows ([{field, value}, ...]) as plain objects, without the internal @ptr. */
export function rowsToObjects(results) {
    return (results || []).map(row => Object.fromEntries(
        (row || []).filter(cell => cell.field !== '@ptr').map(cell => [cell.field, cell.value]),
    ));
}

/** The query that lists the traces a session produced (a session can hold several prompts). */
export function traceListQuery(sessionId) {
    if (!SESSION_ID.test(sessionId || '')) throw new Error('Invalid session id');
    return `fields traceId | filter attributes.session.id = "${sessionId}" `
        + '| stats count(*) as spans, min(startTimeUnixNano) as first, max(startTimeUnixNano) as last by traceId';
}

/** The query that returns just the model, tool and agent spans of one trace. */
export function traceSpansQuery(traceId) {
    if (!TRACE_ID.test(traceId || '')) throw new Error('Invalid trace id');
    return 'fields name, startTimeUnixNano, durationNano, attributes.gen_ai.request.model as model, '
        + 'attributes.gen_ai.usage.input_tokens as in_tokens, attributes.gen_ai.usage.output_tokens as out_tokens, '
        + 'attributes.gen_ai.tool.name as tool, attributes.gen_ai.operation.name as op '
        + `| filter traceId = "${traceId}" and (name like /^chat/ or name like /^execute_tool/ or name like /^invoke_agent/) `
        + '| sort startTimeUnixNano asc | limit 200';
}

/**
 * The trace that holds the job: the one whose spans cover the moment the job started (largest if
 * several do), else the nearest one within a minute, else the largest.
 */
export function pickTrace(candidates, jobStartMs) {
    const traces = (candidates || [])
        .map(row => ({ traceId: row.traceId, spans: Number(row.spans) || 0, first: toBig(row.first), last: toBig(row.last) }))
        .filter(trace => TRACE_ID.test(trace.traceId || ''));
    if (!traces.length) return null;
    const largest = list => [...list].sort((a, b) => b.spans - a.spans)[0].traceId;
    if (Number.isFinite(jobStartMs)) {
        const at = BigInt(Math.round(jobStartMs)) * 1000000n;
        const timed = traces.filter(t => t.first !== null && t.last !== null);
        const covering = timed.filter(t => at >= t.first && at <= t.last);
        if (covering.length) return largest(covering);
        const distance = t => (at < t.first ? t.first - at : at - t.last);
        const nearest = timed.filter(t => distance(t) <= 60n * 1000000000n)
            .sort((a, b) => (distance(a) < distance(b) ? -1 : 1))[0];
        if (nearest) return nearest.traceId;
    }
    return largest(traces);
}

/** "document-intake-router___route_document_input_tool" -> the specialist name the job rows use. */
export function specialistForTool(tool) {
    return String(tool || '').split('___')[0].replace(/-/g, '_');
}

/**
 * The agent's timeline from the spans of one trace.
 *
 * Each model call is traced twice (the agent framework's span and the Bedrock span), so calls with
 * the same token counts that start within a second of each other are one call. `complete` is true
 * only when the agent's own span is present and the model calls add up to the tokens it reports,
 * which is how a trace that is still arriving is told from a finished one.
 */
export function buildAgentTrace(rows, { traceId = '', sessionId = '' } = {}) {
    const spans = (rows || []).map(row => ({
        name: String(row.name || ''),
        start: toBig(row.startTimeUnixNano),
        duration: toBig(row.durationNano),
        model: row.model || '',
        input: toNumber(row.in_tokens),
        output: toNumber(row.out_tokens),
        tool: row.tool || '',
        op: row.op || '',
    })).filter(span => span.start !== null && span.duration !== null);

    const root = spans.find(span => span.op === 'invoke_agent' || span.name.startsWith('invoke_agent')) || null;
    const origin = root ? root.start : spans.reduce((min, span) => (min === null || span.start < min ? span.start : min), null);
    if (origin === null) return { available: false, reason: 'No agent spans were found for this job.' };

    const offset = span => round2(seconds(span.start - origin));
    const models = [];
    for (const span of spans.filter(s => s.op === 'chat' || s.name.startsWith('chat')).sort((a, b) => (a.start < b.start ? -1 : 1))) {
        const twin = models.find(kept => kept.input === span.input && kept.output === span.output
            && Math.abs(Number(span.start - kept.start)) < 1e9);
        if (twin) {
            if (span.duration > twin.duration) twin.duration = span.duration;
            twin.model = twin.model || span.model;
            continue;
        }
        models.push({ ...span });
    }
    const tools = spans.filter(s => s.op === 'execute_tool' || s.name.startsWith('execute_tool'));

    const events = [
        ...models.map(span => ({
            type: 'model', name: span.model || 'model', offset_seconds: offset(span), seconds: round2(seconds(span.duration)),
            input_tokens: span.input, output_tokens: span.output,
        })),
        ...tools.map(span => ({
            type: 'tool', name: span.tool || span.name.replace(/^execute_tool\s*/, ''), specialist: specialistForTool(span.tool),
            offset_seconds: offset(span), seconds: round2(seconds(span.duration)), input_tokens: null, output_tokens: null,
        })),
    ].sort((a, b) => a.offset_seconds - b.offset_seconds);

    const sum = (list, pick) => list.reduce((total, item) => total + (pick(item) || 0), 0);
    const modelInput = sum(models, m => m.input);
    const modelOutput = sum(models, m => m.output);
    const modelSeconds = round2(sum(models, m => seconds(m.duration)));
    const toolSeconds = round2(sum(tools, t => seconds(t.duration)));
    const agentSeconds = root ? round2(seconds(root.duration)) : null;
    const consistent = Boolean(root) && root.input === modelInput && root.output === modelOutput;

    return {
        available: true,
        source: 'aws/spans',
        trace_id: traceId,
        session_id: sessionId,
        started_at: new Date(Number(origin / 1000000n)).toISOString(),
        model_id: (models.find(m => m.model) || {}).model || '',
        events,
        totals: {
            agent_seconds: agentSeconds,
            model_calls: models.length,
            tool_calls: tools.length,
            input_tokens: modelInput,
            output_tokens: modelOutput,
            model_seconds: modelSeconds,
            tool_seconds: toolSeconds,
            other_seconds: agentSeconds === null ? null : round2(Math.max(agentSeconds - modelSeconds - toolSeconds, 0)),
        },
        complete: consistent,
    };
}

/**
 * Finds the job's trace for a session and rebuilds the agent's timeline.
 * `query(string, startMs, endMs)` runs a Logs Insights query over aws/spans and returns its result rows.
 */
export async function loadAgentTrace(query, { sessionId, windowStartMs, windowEndMs, jobStartMs }) {
    const candidates = rowsToObjects(await query(traceListQuery(sessionId), windowStartMs, windowEndMs));
    const traceId = pickTrace(candidates, jobStartMs);
    if (!traceId) {
        return { available: false, reason: 'No agent trace was found for this session yet. Traces can take a few minutes to arrive.' };
    }
    const rows = rowsToObjects(await query(traceSpansQuery(traceId), windowStartMs, windowEndMs));
    return buildAgentTrace(rows, { traceId, sessionId });
}

const escapeHtml = value => String(value ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const fmtSeconds = value => (typeof value !== 'number' || !Number.isFinite(value) ? '—' : value < 60 ? `${value.toFixed(1)} s` : `${Math.floor(value / 60)} m ${String(Math.round(value % 60)).padStart(2, '0')} s`);
const fmtCount = value => (typeof value === 'number' && Number.isFinite(value) ? value.toLocaleString('en-US') : '—');

export const AGENT_TRACE_MARKER = '<!--BADGERS_AGENT_TRACE-->';

/**
 * The agent timeline as HTML for the downloaded report, which is built before the trace exists.
 *
 * `costs` is `{ prices, steps }`: the registry's per-million prices (null when unreadable) and the
 * report's run-profile steps, which together give the LLM Cost of each turn, of the agent, and of
 * the whole document. Without it the figures show as unknown.
 */
export function agentTraceHtml(trace, costs = {}) {
    if (!trace || trace.available === false) {
        const reason = trace?.reason ? ` ${trace.reason}` : '';
        return `<article class="card audit-card"><h2>Agent timeline</h2><p class="muted">The agent's own model calls were not available when this report was downloaded.${escapeHtml(reason)}</p></article>`;
    }
    const totals = trace.totals || {};
    const scale = totals.agent_seconds > 0 ? totals.agent_seconds : null;
    const { prices = null, steps = [] } = costs || {};
    const agentPrice = prices ? priceFor(trace.model_id, prices) : null;
    const none = { usd: 0, unpriced_models: [], approximate: false, tokens_incomplete: false };
    // A turn with no tokens costs nothing; a model with no price is reported, never counted as free.
    const turnCost = event => {
        if (event.type !== 'model') return null;
        if (!event.input_tokens && !event.output_tokens) return none;
        if (!prices) return null;
        return agentPrice
            ? { ...none, usd: costOf(event.input_tokens, event.output_tokens, agentPrice) }
            : { ...none, unpriced_models: [trace.model_id || 'unknown model'] };
    };
    const known = list => (list.some(cost => cost === null) ? null : mergeCosts(list));
    const stepCost = usage => (prices || !usage?.calls ? costOfUsage(usage, prices || {}) : null);
    const agentCost = known((trace.events || []).filter(event => event.type === 'model').map(turnCost));
    const specialistCost = known(steps.map(step => stepCost(step.usage)));
    const documentCost = known([agentCost, specialistCost]);
    const tile = (label, value) => `<div class="stat"><label>${escapeHtml(label)}</label><b>${escapeHtml(value)}</b></div>`;
    const tiles = [
        tile('Agent time', fmtSeconds(totals.agent_seconds)), tile('Model turns', fmtCount(totals.model_calls)),
        tile('Tokens in', fmtCount(totals.input_tokens)), tile('Tokens out', fmtCount(totals.output_tokens)),
        tile('Agent LLM Cost', formatCost(agentCost)), tile('LLM Cost, whole document', formatCost(documentCost)),
        tile('Model time', fmtSeconds(totals.model_seconds)), tile('Tool time', fmtSeconds(totals.tool_seconds)),
        tile('Other', fmtSeconds(totals.other_seconds)),
    ].join('');
    const rows = (trace.events || []).map(event => {
        const left = scale ? Math.min(Math.max(event.offset_seconds / scale * 100, 0), 100) : 0;
        const width = scale ? Math.min(Math.max(event.seconds / scale * 100, 0.8), 100 - left) : 0;
        const kind = event.type === 'model' ? 'model' : 'tool';
        return `<tr><td>${event.type === 'model' ? 'Model turn' : 'Tool call'}</td><td>${escapeHtml(event.type === 'model' ? event.name : (event.specialist || event.name))}</td>`
            + `<td>+${escapeHtml(fmtSeconds(event.offset_seconds))}</td><td>${escapeHtml(fmtSeconds(event.seconds))}</td>`
            + `<td>${escapeHtml(fmtCount(event.input_tokens))}</td><td>${escapeHtml(fmtCount(event.output_tokens))}</td>`
            + `<td>${escapeHtml(event.type === 'model' ? formatCost(turnCost(event)) : '—')}</td>`
            + `<td class="tlcell"><div class="tl"><i class="${kind}" style="left:${left.toFixed(2)}%;width:${width.toFixed(2)}%"></i></div></td></tr>`;
    }).join('');
    const note = trace.complete ? '' : '<p class="muted">This trace may still have been arriving when the report was downloaded, so later turns could be missing.</p>';
    return `<article class="card audit-card"><h2>Agent timeline</h2><div class="stats">${tiles}</div>`
        + `<p class="muted">The orchestrating agent (${escapeHtml(trace.model_id || 'model')}) rebuilt from its own trace: each model turn with the tokens Bedrock reported, and each tool call. LLM Cost is an estimate: recorded tokens times list price per million tokens; a "+" means a model had no price or a call returned no usage.</p>${note}`
        + `<table class="tbl"><tr><th>Step</th><th>What</th><th>Start</th><th>Time</th><th>In</th><th>Out</th><th>LLM Cost</th><th></th></tr>${rows}</table></article>`;
}

/** Puts the agent timeline where the report left its marker; a report without the marker is unchanged. */
export function injectAgentTrace(html, trace, costs) {
    return String(html).includes(AGENT_TRACE_MARKER) ? String(html).replace(AGENT_TRACE_MARKER, () => agentTraceHtml(trace, costs)) : String(html);
}
