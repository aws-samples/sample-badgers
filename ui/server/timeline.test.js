import assert from 'node:assert/strict';
import test from 'node:test';
import { IDLE_GAP_MS, buildTimeline, formatClock, timelineHtml } from './timeline.js';
import { mergeAgentTraces, pickTraces, settleTrace, TRACE_SETTLE_MS } from './agentTrace.js';

// The shape of the real run (job 8068cb93): classify first, pages analysed in waves, correlation and
// keywords together, then a long wait before the finalizer and report from a second message.
const at = (hhmmss, ms = 0) => Date.parse(`2026-12-02T${hhmmss}.${String(ms).padStart(3, '0')}Z`);
const iso = (hhmmss) => new Date(at(hhmmss)).toISOString();
const step = (specialist, start, end, extra = {}) => ({
    specialist, kind: extra.kind || 'model', started_at: iso(start), completed_at: iso(end),
    seconds: (at(end) - at(start)) / 1000, usage: extra.usage || {},
});
const audit = (specialist, start) => ({ specialist, started_at: iso(start) });

const manifest = {
    run_profile: {
        // The job row's start is the LATE one; the timeline must ignore it.
        started_at: iso('15:39:33'),
        steps: [
            step('docx_processor', '14:47:13', '14:47:20', { kind: 'native' }),
            step('classify_pdf_content', '14:47:13', '14:48:12', { usage: { calls: 5, input_tokens: 51245, output_tokens: 9135, models: ['m'] } }),
            step('full_text_specialist', '14:48:30', '14:48:42', { usage: { calls: 1, input_tokens: 15379, output_tokens: 1533, models: ['m'] } }),
            step('elements_specialist', '14:48:30', '14:48:53'),
            step('full_text_specialist', '14:49:12', '14:49:21'),
            step('elements_specialist', '14:49:12', '14:49:30'),
            step('correlation_specialist', '14:51:00', '14:51:40'),
            step('correlation_specialist', '14:51:00', '14:51:50'),
            step('keyword_topic_specialist', '14:52:30', '14:52:59'),
            step('document_finalizer', '15:39:37', '15:39:41'),
            step('html_report_specialist', '15:39:51', '15:39:57'),
        ],
    },
    pages: [
        { page_number: '3', audit: [audit('classify_pdf_content', '14:47:13'), audit('full_text_specialist', '14:48:30'), audit('elements_specialist', '14:48:30'), audit('correlation_specialist', '14:51:00')] },
        { page_number: '5', audit: [audit('full_text_specialist', '14:49:12'), audit('elements_specialist', '14:49:12')] },
    ],
};

test('the run starts at its earliest step, not at the job row, and an idle wait is left out of the clock', () => {
    const model = buildTimeline({ manifest });
    assert.equal(model.available, true);
    assert.equal(model.summary.started_at, iso('14:47:13'));
    // 14:47:13 to 15:39:57 is 3164 s; the wait from 14:52:59 to 15:39:37 is 2798 s and is not work.
    assert.equal(model.summary.elapsed_seconds, 3164);
    assert.equal(model.summary.idle_seconds, 2798);
    assert.equal(model.summary.active_seconds, 366);
    assert.equal(model.idle.length, 1);
    assert.ok(model.idle[0].percent > 90 && model.idle[0].percent < 96, 'the break sits between the last two stretches');
});

test('work is laid out by page, with whole-document steps on their own lane', () => {
    const model = buildTimeline({ manifest });
    const keys = model.lanes.map(lane => lane.key);
    assert.deepEqual(keys, ['document', 'page:3', 'page:5']);
    const docLane = model.lanes[0].items.map(item => item.specialist);
    // classify is recorded against one page's image but covers every page, so it is not a page step.
    assert.ok(docLane.includes('classify_pdf_content') && docLane.includes('docx_processor') && docLane.includes('document_finalizer'));
    assert.ok(!model.lanes[1].items.some(item => item.specialist === 'classify_pdf_content'));
    assert.deepEqual(model.lanes[2].items.map(item => item.specialist).sort(), ['elements_specialist', 'full_text_specialist']);
});

test('steps that ran together sit side by side, and the busiest moment is counted', () => {
    const model = buildTimeline({ manifest });
    const [first, second] = model.lanes[1].items.filter(item => item.specialist.endsWith('_specialist') && item.phase === 'Page analysis');
    assert.equal(first.x0, second.x0, 'full_text and elements started together');
    assert.ok(model.summary.peak_parallel >= 2);
    assert.ok(model.summary.speedup >= 1);
    assert.ok(model.summary.work_seconds >= model.summary.steps, 'every step contributes its seconds to the work total');
});

test('the downloaded agent section leads with the timeline when it is given the manifest', async () => {
    const { agentTraceHtml } = await import('./agentTrace.js');
    const html = agentTraceHtml({ available: false, reason: 'later' }, { prices: null, steps: manifest.run_profile.steps, manifest });
    assert.ok(html.indexOf('<h2>Timeline</h2>') !== -1 && html.indexOf('<h2>Timeline</h2>') < html.indexOf('Agent timeline'));
    assert.ok(!agentTraceHtml({ available: false }, { prices: null, steps: [] }).includes('<h2>Timeline</h2>'), 'no manifest, no timeline card');
});

test('phases group the steps by what they do', () => {
    const names = buildTimeline({ manifest }).phases.map(phase => phase.name);
    assert.deepEqual(names, ['Intake and classification', 'Page analysis', 'Correlation', 'Keywords', 'Report']);
});

test('the agent’s model turns get their own lane when the trace is there', () => {
    const trace = { available: true, events: [
        { type: 'model', at_ms: at('14:46:48'), seconds: 3, input_tokens: 32521, output_tokens: 225 },
        { type: 'tool', at_ms: at('14:46:50'), seconds: 2 },
        { type: 'model', at_ms: at('15:39:33'), seconds: 18, input_tokens: 147451, output_tokens: 2098 },
    ] };
    const model = buildTimeline({ manifest, trace });
    assert.equal(model.lanes[0].key, 'agent');
    assert.equal(model.lanes[0].items.length, 2, 'only model turns, not tool calls');
    assert.equal(model.summary.started_at, iso('14:46:48'), 'the clock starts at the agent’s first turn');
    assert.equal(model.summary.agent_turns, 2);
    assert.equal(buildTimeline({ manifest }).summary.has_agent, false);
});

test('a short pause between waves is not idle', () => {
    assert.equal(IDLE_GAP_MS, 300000);
    const steady = { run_profile: { steps: [step('full_text_specialist', '10:00:00', '10:00:10'), step('elements_specialist', '10:03:00', '10:03:10')] }, pages: [] };
    const model = buildTimeline({ manifest: steady });
    assert.equal(model.summary.idle_seconds, 0);
    assert.equal(model.idle.length, 0);
});

test('with no timed steps there is no timeline, and the reader is told why', () => {
    const model = buildTimeline({ manifest: { run_profile: { steps: [] }, pages: [] } });
    assert.equal(model.available, false);
    assert.match(timelineHtml(model), /No timed steps/);
});

test('the downloaded timeline is escaped and carries every lane, the phases and the idle mark', () => {
    const html = timelineHtml(buildTimeline({ manifest }));
    assert.ok(html.includes('<h2>Timeline</h2>') && html.includes('Page 3') && html.includes('Page 5') && html.includes('Document-level steps'));
    assert.ok(html.includes('tlv-idle') && html.includes('Correlation'));
    assert.ok(html.includes('tlv-scroll') && html.includes('tlv-canvas'), 'the downloaded timeline preserves its width inside a horizontal viewport');
    assert.ok(html.includes('Idle time left out') && html.includes('46 m'), 'the wait is named, not counted');
    const hostile = { ...manifest, run_profile: { steps: [step('<img src=x onerror=1>', '10:00:00', '10:00:05')] }, pages: [] };
    const escaped = timelineHtml(buildTimeline({ manifest: hostile }));
    assert.ok(!escaped.includes('<img src=x') && escaped.includes('&lt;img src=x'));
});

test('clock text', () => {
    assert.equal(formatClock(7.44), '7.4 s');
    assert.equal(formatClock(366), '6 m 06 s');
    assert.equal(formatClock(3 * 3600 + 120), '3 h 02 m');
    assert.equal(formatClock(null), '—');
});

// ── Every message of the job, not just the last ─────────────────────────────

const ns = (hhmmss) => String(BigInt(at(hhmmss)) * 1000000n);
const candidate = (traceId, first, last, spans = 20) => ({ traceId, spans: String(spans), first: ns(first), last: ns(last) });
const A = 'a'.repeat(32);
const B = 'b'.repeat(32);
const C = 'c'.repeat(32);

test('every trace that overlaps the job is picked, oldest first, and one outside it is not', () => {
    const traces = [candidate(B, '15:39:33', '15:40:03'), candidate(A, '14:46:48', '14:53:04'), candidate(C, '13:00:00', '13:05:00')];
    const picked = pickTraces(traces, at('14:47:13'), at('15:39:57'));
    assert.deepEqual(picked, [A, B]);
});

test('the lead before the first step covers the routing the agent does before any step exists', () => {
    // The first trace began 25 s before the first step.
    assert.deepEqual(pickTraces([candidate(A, '14:46:48', '14:53:04')], at('14:47:13'), at('14:53:30')), [A]);
});

test('with nothing overlapping, the single best trace is used as before', () => {
    assert.deepEqual(pickTraces([candidate(A, '09:00:00', '09:05:00')], NaN, NaN), [A]);
    assert.deepEqual(pickTraces([], at('14:47:13'), at('15:39:57')), []);
});

const oneTrace = (id, startHms, turns, extra = {}) => ({
    available: true, trace_id: id, session_id: 's', started_at: iso(startHms), ended_ms: at(startHms) + turns.at(-1).seconds * 1000 + turns.at(-1).offset * 1000,
    model_id: 'm', complete: true,
    events: turns.map(turn => ({ type: 'model', name: 'm', offset_seconds: turn.offset, at_ms: at(startHms) + turn.offset * 1000, seconds: turn.seconds, input_tokens: turn.input, output_tokens: turn.output })),
    totals: { agent_seconds: turns.at(-1).offset + turns.at(-1).seconds, model_calls: turns.length, tool_calls: 0, input_tokens: turns.reduce((n, t) => n + t.input, 0), output_tokens: turns.reduce((n, t) => n + t.output, 0), model_seconds: turns.reduce((n, t) => n + t.seconds, 0), tool_seconds: 0, other_seconds: 0 },
    ...extra,
});

test('merging two messages keeps every turn, sums the totals and takes the wait out of the offsets', () => {
    const first = oneTrace(A, '14:46:48', [{ offset: 0, seconds: 3, input: 100, output: 10 }, { offset: 300, seconds: 5, input: 200, output: 20 }]);
    const second = oneTrace(B, '15:39:33', [{ offset: 0, seconds: 18, input: 400, output: 40 }]);
    const merged = mergeAgentTraces([second, first]);
    assert.equal(merged.trace_version, 2);
    assert.equal(merged.turns, 2);
    assert.equal(merged.started_at, iso('14:46:48'));
    assert.equal(merged.totals.model_calls, 3);
    assert.equal(merged.totals.input_tokens, 700);
    assert.equal(merged.totals.output_tokens, 70);
    assert.deepEqual(merged.events.map(event => event.input_tokens), [100, 200, 400]);
    // The second message starts 46 minutes later; that wait is not in its offset.
    assert.ok(merged.events[2].offset_seconds < 400 && merged.events[2].offset_seconds > 300, `got ${merged.events[2].offset_seconds}`);
    assert.ok(merged.idle_seconds > 2700);
    assert.equal(merged.complete, true);
});

test('a merged trace is complete only if every message’s trace is', () => {
    const first = oneTrace(A, '14:46:48', [{ offset: 0, seconds: 3, input: 1, output: 1 }]);
    const second = oneTrace(B, '15:39:33', [{ offset: 0, seconds: 3, input: 1, output: 1 }], { complete: false });
    assert.equal(mergeAgentTraces([first, second]).complete, false);
    assert.equal(mergeAgentTraces([{ available: false, reason: 'none' }]).available, false);
});

test('one-span traces (health checks and the like) are never picked, so they never cost a query', () => {
    const noise = Array.from({ length: 40 }, (_, i) => candidate(i.toString(16).padStart(32, '0'), '15:00:00', '15:00:00', 1));
    const picked = pickTraces([...noise, candidate(A, '14:46:48', '14:53:04', 4314)], at('14:47:13'), at('15:39:57'));
    assert.deepEqual(picked, [A]);
});

test('a trace that cannot be cross-checked settles after ten minutes and is marked unverified', () => {
    const ended = at('14:53:04');
    const trace = { available: true, complete: false, root_tokens_reported: false, ended_ms: ended };
    assert.equal(settleTrace(trace, ended + TRACE_SETTLE_MS - 1).complete, false, 'still fresh');
    const settled = settleTrace(trace, ended + TRACE_SETTLE_MS + 1);
    assert.equal(settled.complete, true);
    assert.equal(settled.unverified, true);
    // A trace that has token totals but they disagree is genuinely still arriving, however old.
    const arriving = { available: true, complete: false, root_tokens_reported: true, ended_ms: ended };
    assert.equal(settleTrace(arriving, ended + 3600000).complete, false);
    assert.equal(settleTrace({ available: false }, ended + 3600000).available, false);
});

test('a merged trace says when any message was accepted without a cross-check', () => {
    const first = { ...oneTrace(A, '14:46:48', [{ offset: 0, seconds: 3, input: 1, output: 1 }]), unverified: true };
    const second = oneTrace(B, '15:39:33', [{ offset: 0, seconds: 3, input: 1, output: 1 }]);
    assert.equal(mergeAgentTraces([first, second]).unverified, true);
    assert.equal(mergeAgentTraces([second]).unverified, false);
});

test('steps that overlap in one lane are stacked into rows, and ones that do not share a row', () => {
    const model = buildTimeline({ manifest });
    const page5 = model.lanes.find(lane => lane.key === 'page:5');
    // full_text and elements ran together, so they need two rows; their correlation and keyword steps do not.
    assert.equal(page5.rows, 2);
    assert.deepEqual(new Set(page5.items.slice(0, 2).map(item => item.row)), new Set([0, 1]));
    const doc = model.lanes.find(lane => lane.key === 'document');
    assert.ok(doc.rows >= 2, 'docx_processor and classify started together');
    const serial = buildTimeline({ manifest: { run_profile: { steps: [step('a_specialist', '10:00:00', '10:00:05'), step('b_specialist', '10:00:10', '10:00:15')] }, pages: [] } });
    assert.equal(serial.lanes[0].rows, 1);
    assert.match(timelineHtml(model), /top:16px/, 'the second row is drawn lower');
});
