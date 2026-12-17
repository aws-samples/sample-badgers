// One readable timeline for a run, built from what the report already records: each step's start and
// end (the job rows), the page each step ran for, and the agent's own model turns (the trace).
//
// Why a model and not a table: the old timeline measured from one row, showed one bar scale for
// everything and counted a 46 minute wait between two chat messages as part of the run. This builds
// the clock the reader needs: a single origin at the earliest thing that happened, idle gaps taken
// out and marked, one lane per page so parallel work is side by side, and plain summary numbers.
//
// Pure functions only. The Reports page (React) and the downloaded report (an HTML string) both draw
// from the model, so they cannot disagree.

import { costNote, costOfUsage, formatCost } from './llmCost.js';

// A stretch with nothing running for longer than this is idle, not work.
export const IDLE_GAP_MS = 5 * 60 * 1000;

// Work that belongs to the whole document, not to one page. classify and the native processors are
// recorded against one page's image but cover every page.
const DOCUMENT_LEVEL = new Set([
    'document_intake_router', 'docx_processor', 'pptx_processor', 'xlsx_processor', 'native_pdf_processor',
    'pdf_to_images_converter', 'classify_pdf_content', 'document_finalizer', 'html_report_specialist',
]);

const PHASES = [
    { name: 'Intake and classification', members: new Set(['document_intake_router', 'docx_processor', 'pptx_processor', 'xlsx_processor', 'native_pdf_processor', 'pdf_to_images_converter', 'classify_pdf_content']) },
    { name: 'Page analysis', members: null },
    { name: 'Correlation', members: new Set(['correlation_specialist']) },
    { name: 'Keywords', members: new Set(['keyword_topic_specialist']) },
    { name: 'Report', members: new Set(['document_finalizer', 'html_report_specialist']) },
];

const ms = value => {
    const parsed = Date.parse(value || '');
    return Number.isFinite(parsed) ? parsed : null;
};
const round1 = value => Math.round(value * 10) / 10;
const count = value => (typeof value === 'number' && Number.isFinite(value) ? value.toLocaleString('en-US') : '—');

/** "1 m 05 s" / "7.4 s" */
export function formatClock(totalSeconds) {
    if (typeof totalSeconds !== 'number' || !Number.isFinite(totalSeconds)) return '—';
    if (totalSeconds < 60) return `${round1(totalSeconds).toFixed(1)} s`;
    const whole = Math.round(totalSeconds);
    if (whole < 3600) return `${Math.floor(whole / 60)} m ${String(whole % 60).padStart(2, '0')} s`;
    return `${Math.floor(whole / 3600)} h ${String(Math.floor((whole % 3600) / 60)).padStart(2, '0')} m`;
}

const phaseOf = specialist => {
    const named = PHASES.find(phase => phase.members && phase.members.has(specialist));
    return (named || PHASES.find(phase => phase.members === null)).name;
};

const labelOf = specialist => String(specialist || 'step').replace(/_specialist$/, '').replace(/_/g, ' ');

/** The page number each recorded step ran for, from the pages' audit rows ("specialist|start" -> page). */
function pageIndex(manifest) {
    const index = new Map();
    for (const page of manifest?.pages || []) {
        for (const record of page.audit || []) {
            const started = ms(record.started_at);
            if (started !== null) index.set(`${record.specialist}|${started}`, String(page.page_number));
        }
    }
    return index;
}

/**
 * The timeline model.
 *
 * `manifest` is the report manifest (run_profile.steps and pages[].audit), `trace` the agent trace or
 * null, `prices` the registry prices or null (costs then show as unknown for model calls).
 */
export function buildTimeline({ manifest, trace = null, prices = null }) {
    const pages = pageIndex(manifest);
    const items = [];

    for (const step of manifest?.run_profile?.steps || []) {
        const start = ms(step.started_at);
        const end = ms(step.completed_at);
        if (start === null || end === null || end < start) continue;
        const specialist = String(step.specialist || '');
        const page = DOCUMENT_LEVEL.has(specialist) ? null : (pages.get(`${specialist}|${start}`) ?? null);
        const cost = prices || !step.usage?.calls ? costOfUsage(step.usage, prices || {}) : null;
        const calls = step.usage?.calls || 0;
        items.push({
            kind: 'step', specialist, label: labelOf(specialist), lane: page === null ? 'document' : `page:${page}`,
            page, start, end, seconds: round1((end - start) / 1000), calls, phase: phaseOf(specialist),
            native: step.kind === 'native', cost,
            tokens: calls ? { input: step.usage.input_tokens, output: step.usage.output_tokens } : null,
        });
    }
    for (const event of trace?.available ? trace.events || [] : []) {
        if (event.type !== 'model' || typeof event.at_ms !== 'number') continue;
        items.push({
            kind: 'turn', specialist: 'agent', label: 'model turn', lane: 'agent', page: null,
            start: event.at_ms, end: event.at_ms + Math.round((event.seconds || 0) * 1000), seconds: round1(event.seconds || 0),
            calls: 1, phase: null, native: false, cost: null,
            tokens: { input: event.input_tokens, output: event.output_tokens },
        });
    }
    if (!items.length) return { available: false, reason: 'No timed steps were recorded for this run.' };

    items.sort((a, b) => a.start - b.start || a.end - b.end);
    const origin = items[0].start;
    const last = Math.max(...items.map(item => item.end));

    // Busy stretches, then the idle gaps between them.
    const stretches = [];
    for (const item of items) {
        const open = stretches[stretches.length - 1];
        if (open && item.start <= open.end) open.end = Math.max(open.end, item.end);
        else stretches.push({ start: item.start, end: item.end });
    }
    const gaps = [];
    for (let i = 1; i < stretches.length; i += 1) {
        const gap = stretches[i].start - stretches[i - 1].end;
        if (gap > IDLE_GAP_MS) gaps.push({ start: stretches[i - 1].end, end: stretches[i].start, ms: gap });
    }
    const idleBefore = moment => gaps.reduce((sum, gap) => (gap.end <= moment ? sum + gap.ms : sum), 0);
    const idleTotal = gaps.reduce((sum, gap) => sum + gap.ms, 0);
    const activeMs = Math.max(last - origin - idleTotal, 1);
    const at = moment => (moment - origin - idleBefore(moment)) / activeMs * 100;

    const steps = items.filter(item => item.kind === 'step');
    for (const item of items) {
        item.x0 = Math.min(Math.max(at(item.start), 0), 100);
        item.x1 = Math.min(Math.max(at(item.end), item.x0 + 0.5), 100);
        item.offset_seconds = round1((item.start - origin - idleBefore(item.start)) / 1000);
        const where = item.page ? `page ${item.page}` : item.lane === 'agent' ? 'agent' : 'document';
        const tokens = item.tokens ? ` · ${count(item.tokens.input)} in / ${count(item.tokens.output)} out` : '';
        const cost = item.kind === 'step' ? ` · LLM Cost ${formatCost(item.cost)}` : '';
        item.tooltip = `${item.label} · ${where} · +${formatClock(item.offset_seconds)} · ${formatClock(item.seconds)}${item.calls ? ` · ${item.calls} model call${item.calls === 1 ? '' : 's'}` : ''}${tokens}${cost}`
            + (item.cost && costNote(item.cost) ? ` (${costNote(item.cost)})` : '');
    }

    // Lanes: the agent, the document, then the pages in order.
    const laneKeys = [...new Set(items.map(item => item.lane))];
    const rank = key => (key === 'agent' ? -2 : key === 'document' ? -1 : Number(key.split(':')[1]));
    laneKeys.sort((a, b) => rank(a) - rank(b));
    const lanes = laneKeys.map(key => {
        const laneItems = items.filter(item => item.lane === key);
        // Steps that overlap in one lane are stacked into sub-rows, so parallel work shows side by
        // side instead of hiding behind itself. Each goes in the first row that is free at its start.
        const rowEnds = [];
        for (const item of laneItems) {
            let row = rowEnds.findIndex(end => end <= item.start);
            if (row === -1) { row = rowEnds.length; rowEnds.push(0); }
            rowEnds[row] = item.end;
            item.row = row;
        }
        return {
            key,
            label: key === 'agent' ? 'Agent (model turns)' : key === 'document' ? 'Document-level steps' : `Page ${key.split(':')[1]}`,
            rows: Math.max(rowEnds.length, 1),
            items: laneItems,
        };
    });

    // Phases, from the steps that make them up.
    const phases = PHASES.map(phase => {
        const members = steps.filter(step => step.phase === phase.name);
        if (!members.length) return null;
        const start = Math.min(...members.map(step => step.start));
        const end = Math.max(...members.map(step => step.end));
        return { name: phase.name, steps: members.length, x0: Math.min(Math.max(at(start), 0), 100), x1: Math.min(Math.max(at(end), 0), 100), seconds: round1((end - start) / 1000) };
    }).filter(Boolean);

    // How many steps ran at once, at the busiest moment.
    const edges = steps.flatMap(step => [[step.start, 1], [step.end, -1]]).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    let running = 0;
    let peak = 0;
    for (const [, change] of edges) { running += change; peak = Math.max(peak, running); }

    const work = steps.reduce((sum, step) => sum + step.seconds, 0);
    const activeSeconds = round1(activeMs / 1000);
    const ticks = [0, 25, 50, 75, 100].map(percent => ({ percent, label: formatClock(activeMs * percent / 100 / 1000) }));
    const marks = gaps.map(gap => ({ percent: Math.min(Math.max(at(gap.start), 0), 100), seconds: round1(gap.ms / 1000) }));

    return {
        available: true,
        origin_ms: origin,
        lanes, phases, ticks, idle: marks,
        summary: {
            started_at: new Date(origin).toISOString(),
            elapsed_seconds: round1((last - origin) / 1000),
            idle_seconds: round1(idleTotal / 1000),
            active_seconds: activeSeconds,
            work_seconds: round1(work),
            speedup: activeSeconds > 0 && work > activeSeconds ? round1(work / activeSeconds) : 1,
            peak_parallel: peak,
            steps: steps.length,
            pages: lanes.filter(lane => lane.key.startsWith('page:')).length,
            agent_turns: items.filter(item => item.kind === 'turn').length,
            has_agent: items.some(item => item.kind === 'turn'),
        },
    };
}

const escapeHtml = value => String(value ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

/** The same timeline as a string, for the downloaded report. Classes are styled in renderer.py. */
export function timelineHtml(model) {
    if (!model?.available) {
        return `<article class="card audit-card"><h2>Timeline</h2><p class="muted">${escapeHtml(model?.reason || 'No timeline is available for this run.')}</p></article>`;
    }
    const s = model.summary;
    const tile = (label, value) => `<div class="stat"><label>${escapeHtml(label)}</label><b>${escapeHtml(value)}</b></div>`;
    const tiles = [
        tile('Elapsed (first step to last)', formatClock(s.elapsed_seconds)),
        tile('Active time', formatClock(s.active_seconds)),
        tile('Idle time left out', formatClock(s.idle_seconds)),
        tile('Specialist work', `${formatClock(s.work_seconds)}${s.speedup > 1 ? ` (×${s.speedup} parallel)` : ''}`),
        tile('Most steps at once', String(s.peak_parallel)),
    ].join('');
    const axis = model.ticks.map(t => `<span style="left:${t.percent}%">${escapeHtml(t.label)}</span>`).join('');
    const phases = model.phases.map(p => `<i title="${escapeHtml(`${p.name}: ${p.steps} step${p.steps === 1 ? '' : 's'}, ${formatClock(p.seconds)}`)}" style="left:${p.x0.toFixed(2)}%;width:${Math.max(p.x1 - p.x0, 0.8).toFixed(2)}%">${escapeHtml(p.name)}</i>`).join('');
    const breaks = model.idle.map(g => `<b class="tlv-idle" title="${escapeHtml(`${formatClock(g.seconds)} idle, not counted`)}" style="left:${g.percent.toFixed(2)}%"></b>`).join('');
    const lanes = model.lanes.map(lane => {
        const bars = lane.items.map(item => `<i class="${item.kind === 'turn' ? 'turn' : item.native ? 'native' : 'model'}" title="${escapeHtml(item.tooltip)}" style="left:${item.x0.toFixed(2)}%;width:${(item.x1 - item.x0).toFixed(2)}%;top:${2 + item.row * 14}px"></i>`).join('');
        return `<div class="tlv-lane"><span class="tlv-label">${escapeHtml(lane.label)}</span><div class="tlv-track" style="height:${lane.rows * 14 + 2}px">${breaks}${bars}</div></div>`;
    }).join('');
    const idleNote = s.idle_seconds > 0 ? ` Idle gaps (marked with a dashed line) are time when nothing was running, such as waiting for a later message; ${formatClock(s.idle_seconds)} is left out of the clock.` : '';
    return `<article class="card audit-card"><h2>Timeline</h2><div class="stats">${tiles}</div>`
        + `<div class="tlv-scroll" tabindex="0" role="region" aria-label="Timeline; scroll horizontally to inspect the full clock"><div class="tlv tlv-canvas"><div class="tlv-lane tlv-phases"><span class="tlv-label">Phases</span><div class="tlv-track">${phases}</div></div>${lanes}`
        + `<div class="tlv-lane tlv-axis"><span class="tlv-label"></span><div class="tlv-track">${axis}</div></div></div></div><p class="tlv-scroll-hint">↔ Scroll horizontally to inspect the full clock.</p>`
        + `<p class="muted">One clock from the first step. Each row is a page; bars that sit side by side ran at the same time. Hover a bar for its time, model calls, tokens and LLM Cost.${escapeHtml(idleNote)}</p></article>`;
}
