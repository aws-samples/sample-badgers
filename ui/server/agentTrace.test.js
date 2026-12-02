import assert from 'node:assert/strict';
import test from 'node:test';
import {
    AGENT_TRACE_MARKER, agentTraceHtml, buildAgentTrace, injectAgentTrace, loadAgentTrace, pickTrace,
    rowsToObjects, specialistForTool, traceListQuery, traceSpansQuery,
} from './agentTrace.js';

// The spans of a real run (job ddd8ff78, 2026-11-30): five Opus 4.7 turns and four tool calls. Every
// model call is traced twice, once as "chat" and once as "chat <model>".
const SPANS = [
    {"name": "invoke_agent PDFAnalysisAgent", "startTimeUnixNano": "1796063693852435412", "durationNano": "42427157237", "model": "us.anthropic.claude-opus-4-7", "in_tokens": "168112", "out_tokens": "2083", "op": "invoke_agent"},
    {"name": "chat", "startTimeUnixNano": "1796063693989670771", "durationNano": "3009741913", "model": "us.anthropic.claude-opus-4-7", "in_tokens": "31818", "out_tokens": "224", "op": "chat"},
    {"name": "chat us.anthropic.claude-opus-4-7", "startTimeUnixNano": "1796063694337298160", "durationNano": "2661229092", "model": "us.anthropic.claude-opus-4-7", "in_tokens": "31818", "out_tokens": "224", "op": "chat"},
    {"name": "execute_tool document-intake-router___route_document_input_tool", "startTimeUnixNano": "1796063697709981611", "durationNano": "866183612", "tool": "document-intake-router___route_document_input_tool", "op": "execute_tool"},
    {"name": "chat", "startTimeUnixNano": "1796063698700865795", "durationNano": "2793737481", "model": "us.anthropic.claude-opus-4-7", "in_tokens": "32527", "out_tokens": "287", "op": "chat"},
    {"name": "chat us.anthropic.claude-opus-4-7", "startTimeUnixNano": "1796063698702032614", "durationNano": "2791250032", "model": "us.anthropic.claude-opus-4-7", "in_tokens": "32527", "out_tokens": "287", "op": "chat"},
    {"name": "execute_tool xlsx-processor___process_xlsx_tool", "startTimeUnixNano": "1796063701556247898", "durationNano": "14817209076", "tool": "xlsx-processor___process_xlsx_tool", "op": "execute_tool"},
    {"name": "chat", "startTimeUnixNano": "1796063716510596620", "durationNano": "5774671927", "model": "us.anthropic.claude-opus-4-7", "in_tokens": "33572", "out_tokens": "710", "op": "chat"},
    {"name": "chat us.anthropic.claude-opus-4-7", "startTimeUnixNano": "1796063716511856419", "durationNano": "5768529907", "model": "us.anthropic.claude-opus-4-7", "in_tokens": "33572", "out_tokens": "710", "op": "chat"},
    {"name": "execute_tool document-finalizer___finalize_document_tool", "startTimeUnixNano": "1796063722363388963", "durationNano": "2117549592", "tool": "document-finalizer___finalize_document_tool", "op": "execute_tool"},
    {"name": "chat", "startTimeUnixNano": "1796063724648713068", "durationNano": "4557031836", "model": "us.anthropic.claude-opus-4-7", "in_tokens": "34625", "out_tokens": "585", "op": "chat"},
    {"name": "chat us.anthropic.claude-opus-4-7", "startTimeUnixNano": "1796063724650211134", "durationNano": "4553552957", "model": "us.anthropic.claude-opus-4-7", "in_tokens": "34625", "out_tokens": "585", "op": "chat"},
    {"name": "execute_tool html-report-specialist___generate_html_report_tool", "startTimeUnixNano": "1796063729297141479", "durationNano": "2883519682", "tool": "html-report-specialist___generate_html_report_tool", "op": "execute_tool"},
    {"name": "chat", "startTimeUnixNano": "1796063732315105290", "durationNano": "3894620757", "model": "us.anthropic.claude-opus-4-7", "in_tokens": "35570", "out_tokens": "277", "op": "chat"},
    {"name": "chat us.anthropic.claude-opus-4-7", "startTimeUnixNano": "1796063732316635180", "durationNano": "3891899635", "model": "us.anthropic.claude-opus-4-7", "in_tokens": "35570", "out_tokens": "277", "op": "chat"}
];
const TRACE = '6b0dc1cb24a5dcc04c01713430272ee6';
const SESSION = 'ws-session-48052e5f-98e4-4984-93f7-7f0872e2c728';

test('the agent timeline of a real run adds up to what the agent span reports', () => {
    const trace = buildAgentTrace(SPANS, { traceId: TRACE, sessionId: SESSION });
    assert.equal(trace.available, true);
    assert.equal(trace.complete, true, 'the model calls add up to the tokens the agent span reports');
    assert.equal(trace.model_id, 'us.anthropic.claude-opus-4-7');
    assert.deepEqual(
        { ...trace.totals },
        {
            agent_seconds: 42.43, model_calls: 5, tool_calls: 4, input_tokens: 168112, output_tokens: 2083,
            model_seconds: 20.03, tool_seconds: 20.68, other_seconds: 1.72,
        },
    );
    assert.deepEqual(trace.events.map(e => `${e.type}:${e.specialist || ''}`), [
        'model:', 'tool:document_intake_router', 'model:', 'tool:xlsx_processor', 'model:', 'tool:document_finalizer',
        'model:', 'tool:html_report_specialist', 'model:',
    ]);
    assert.deepEqual(trace.events.filter(e => e.type === 'model').map(e => e.input_tokens), [31818, 32527, 33572, 34625, 35570]);
    assert.equal(trace.events[3].seconds, 14.82, 'the workbook step took 14.82 s as the agent saw it');
    assert.match(trace.started_at, /^2026-11-30T18:3\d:\d\d\.\d{3}Z$/);
});

test('a trace that is still arriving is not called complete', () => {
    const missingLastTurn = SPANS.filter(span => span.in_tokens !== '35570');
    const trace = buildAgentTrace(missingLastTurn, { traceId: TRACE, sessionId: SESSION });
    assert.equal(trace.available, true);
    assert.equal(trace.totals.model_calls, 4);
    assert.equal(trace.complete, false, 'the agent span reports more tokens than the turns seen so far');
    assert.equal(buildAgentTrace(SPANS.filter(span => span.op !== 'invoke_agent'), {}).complete, false, 'no agent span yet');
});

test('no spans gives an explanation, not an empty timeline', () => {
    assert.equal(buildAgentTrace([], {}).available, false);
    assert.match(buildAgentTrace([], {}).reason, /No agent spans/);
});

test('the trace for a job is the one that was running when it started', () => {
    const rows = [
        { traceId: 'a'.repeat(32), spans: '20', first: '1796063680000000000', last: '1796063681000000000' },   // the warm-up
        { traceId: 'b'.repeat(32), spans: '850', first: '1796063693000000000', last: '1796063736000000000' },
    ];
    assert.equal(pickTrace(rows, 1796063697066), 'b'.repeat(32));
    assert.equal(pickTrace(rows, 1796063680500), 'a'.repeat(32), 'by time, not by size');
    assert.equal(pickTrace(rows, 1796063689000), 'b'.repeat(32), 'between two traces, the nearer one (4 s before b, 8 s after a)');
    assert.equal(pickTrace(rows, NaN), 'b'.repeat(32), 'without a start time, the largest');
    assert.equal(pickTrace([{ traceId: 'not-a-trace-id', spans: '5' }], 0), null);
    assert.equal(pickTrace([], 0), null);
});

test('only well-formed ids can reach a query string', () => {
    assert.match(traceListQuery(SESSION), /attributes\.session\.id = "ws-session-48052e5f/);
    assert.match(traceSpansQuery(TRACE), /traceId = "6b0dc1cb/);
    for (const bad of ['x" | stats count(*) #', 'a b', '', 'x'.repeat(200), 'a"b']) {
        assert.throws(() => traceListQuery(bad), /Invalid session id/);
    }
    for (const bad of ['', 'ABC', TRACE + 'x', TRACE.slice(1), '" or 1=1']) {
        assert.throws(() => traceSpansQuery(bad), /Invalid trace id/);
    }
});

test('the specialist a tool call ran is named the way the job rows name it', () => {
    assert.equal(specialistForTool('xlsx-processor___process_xlsx_tool'), 'xlsx_processor');
    assert.equal(specialistForTool(''), '');
});

test('Logs Insights rows become plain objects without the internal pointer', () => {
    assert.deepEqual(rowsToObjects([[{ field: 'name', value: 'chat' }, { field: '@ptr', value: 'x' }]]), [{ name: 'chat' }]);
    assert.deepEqual(rowsToObjects(undefined), []);
});

test('loading finds the sessions trace and then only that traces model and tool spans', async () => {
    const asked = [];
    const asRows = list => list.map(item => Object.entries(item).map(([field, value]) => ({ field, value: String(value) })));
    const query = async (text) => {
        asked.push(text);
        return text.includes('stats count')
            ? asRows([{ traceId: TRACE, spans: 850, first: SPANS[0].startTimeUnixNano, last: SPANS[0].startTimeUnixNano }])
            : asRows(SPANS);
    };
    const trace = await loadAgentTrace(query, {
        sessionId: SESSION, windowStartMs: 0, windowEndMs: 1, jobStartMs: Number(BigInt(SPANS[0].startTimeUnixNano) / 1000000n),
    });
    assert.equal(trace.complete, true);
    assert.equal(asked.length, 2);
    assert.ok(!asked.some(text => /gen_ai\.(prompt|completion)|message|content/.test(text)), 'no prompt or response field is ever requested');
    const none = await loadAgentTrace(async () => [], { sessionId: SESSION, windowStartMs: 0, windowEndMs: 1 });
    assert.equal(none.available, false);
});

test('the downloaded report gets the agent timeline, escaped, where it left its marker', () => {
    const trace = buildAgentTrace(SPANS, { traceId: TRACE, sessionId: SESSION });
    trace.model_id = '<img src=x onerror=alert(1)>';
    const html = injectAgentTrace(`<main>${AGENT_TRACE_MARKER}</main>`, trace);
    assert.ok(html.includes('Agent timeline') && html.includes('168,112') && html.includes('2,083'));
    assert.ok(!html.includes('<img src=x') && html.includes('&lt;img src=x'));
    assert.equal(injectAgentTrace('<main>no marker</main>', trace), '<main>no marker</main>');
    assert.match(agentTraceHtml({ available: false, reason: 'Traces <take> a while.' }), /were not available.*Traces &lt;take&gt; a while\./);
});

test('the downloaded agent timeline shows each turn, the agent and the whole document as LLM Cost', () => {
    const trace = buildAgentTrace(SPANS, { traceId: TRACE, sessionId: SESSION });
    const prices = { 'us.anthropic.claude-opus-4-7': { price_in: 5.5, price_out: 27.5 } };
    const steps = [
        { specialist: 'full_text_specialist', usage: { calls: 1, input_tokens: 1_000_000, output_tokens: 0, models: ['us.anthropic.claude-opus-4-7'] } },
        { specialist: 'docx_processor', usage: {} },
    ];
    const html = agentTraceHtml(trace, { prices, steps });
    assert.ok(html.includes('<th>LLM Cost</th>') && html.includes('Agent LLM Cost') && html.includes('LLM Cost, whole document'));
    // The agent's turns plus the specialist's one million tokens; a step with no model call adds nothing.
    const turns = trace.events.filter(event => event.type === 'model');
    const agentUsd = turns.reduce((sum, event) => sum + (event.input_tokens * 5.5 + event.output_tokens * 27.5) / 1e6, 0);
    assert.ok(html.includes(`$${(agentUsd + 5.5).toFixed(2)}`), 'whole-document total is agent plus specialists');
    // Unreadable prices leave model costs unknown, never zero.
    const unknown = agentTraceHtml(trace, { prices: null, steps });
    assert.ok(unknown.includes('<b>—</b>') && !unknown.includes('$0.00'));
    // A model with no price is listed as a floor, not as free.
    const unpriced = agentTraceHtml(trace, { prices: { other: { price_in: 1, price_out: 1 } }, steps: [] });
    assert.ok(unpriced.includes('$0.00+'));
});
