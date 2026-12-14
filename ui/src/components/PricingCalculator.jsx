import { useEffect, useState } from 'react'

const FALLBACK_ROUTE_ASSUMPTIONS = {
  supervisor: { input_tokens: 1500, output_tokens: 180 },
  elements: { input_tokens: 4200, output_tokens: 1500 },
  vision: { input_tokens: 6200, output_tokens: 2200 },
}

const FALLBACK_ROUTING_PROFILES = {
  native_first: {
    name: 'Native-first',
    description: 'Use native evidence wherever possible; inspect only the pages that look incomplete or risky.',
    native_evidence_rate: 85,
    ocr_evidence_rate: 15,
    supervisor_rate: 20,
    detail_rate: 5,
    vision_share_of_detail: 35,
  },
  balanced: {
    name: 'Balanced',
    description: 'A mixed batch of ordinary documents, forms, tables, and occasional visually complex pages.',
    native_evidence_rate: 60,
    ocr_evidence_rate: 25,
    supervisor_rate: 50,
    detail_rate: 15,
    vision_share_of_detail: 45,
  },
  vision_intensive: {
    name: 'Vision-intensive',
    description: 'Image-heavy, scanned, diagrammatic, or ambiguous material where more pages need visual adjudication.',
    native_evidence_rate: 25,
    ocr_evidence_rate: 35,
    supervisor_rate: 90,
    detail_rate: 45,
    vision_share_of_detail: 65,
  },
}

function fmt(n, decimals = 0) {
  return Number(n || 0).toLocaleString(undefined, {
    minimumFractionDigits: decimals,
    maximumFractionDigits: decimals,
  })
}

function currency(amount, maximumFractionDigits = 4) {
  const value = Number(amount || 0)
  const minimumFractionDigits = value < 0.01
    ? Math.min(4, maximumFractionDigits)
    : Math.min(2, maximumFractionDigits)
  return value.toLocaleString(undefined, {
    style: 'currency',
    currency: 'USD',
    minimumFractionDigits,
    maximumFractionDigits,
  })
}

function clamp(value, min, max) {
  return Math.max(min, Math.min(max, Number(value) || 0))
}

function ResultCard({ label, value, detail }) {
  return (
    <div className="card" style={{ padding: 10, textAlign: 'center', boxShadow: 'none' }}>
      <div style={{ fontSize: 11, color: 'var(--text-dim)' }}>{label}</div>
      <div style={{ fontSize: 15, fontWeight: 650, fontFamily: 'SF Mono, Menlo, monospace' }}>{value}</div>
      {detail && <div style={{ fontSize: 10, color: 'var(--text-dim)', marginTop: 2 }}>{detail}</div>}
    </div>
  )
}

function Field({ label, value, onChange, step = 1, min = 0, max, help }) {
  return (
    <div>
      <label style={{ fontSize: 11, color: 'var(--text-dim)', display: 'block', marginBottom: 3 }}>{label}</label>
      <input
        type="number"
        value={value}
        onChange={e => onChange(Number(e.target.value))}
        step={step}
        min={min}
        max={max}
      />
      {help && <div style={{ fontSize: 10, color: 'var(--text-dim)', marginTop: 3 }}>{help}</div>}
    </div>
  )
}

function PercentageField({ label, value, onChange, help, max = 100 }) {
  return (
    <div>
      <div style={{ display: 'flex', justifyContent: 'space-between', gap: 8, marginBottom: 3 }}>
        <label style={{ fontSize: 11, color: 'var(--text-dim)' }}>{label}</label>
        <span style={{ fontSize: 11, fontFamily: 'SF Mono, Menlo, monospace' }}>{fmt(value)}%</span>
      </div>
      <input
        type="range"
        min="0"
        max={max}
        step="1"
        value={value}
        onChange={e => onChange(clamp(e.target.value, 0, max))}
      />
      {help && <div style={{ fontSize: 10, color: 'var(--text-dim)', marginTop: 3 }}>{help}</div>}
    </div>
  )
}

function getModel(models, name) {
  return models.find(model => model.name === name) || models[0] || {
    name: 'No deployed model available',
    input_cost_per_million: 0,
    output_cost_per_million: 0,
  }
}

function callCost(model, calls, assumption) {
  const inputTokens = calls * (Number(assumption.input_tokens) || 0)
  const outputTokens = calls * (Number(assumption.output_tokens) || 0)
  const inputCost = (inputTokens / 1e6) * (Number(model.input_cost_per_million) || 0)
  const outputCost = (outputTokens / 1e6) * (Number(model.output_cost_per_million) || 0)
  return { calls, inputTokens, outputTokens, inputCost, outputCost, total: inputCost + outputCost }
}

function makeRunPlan({ documents, pagesPerDocument, routing, assumptions, supervisorModel, detailModel }) {
  const totalPages = Math.max(0, documents * pagesPerDocument)
  const nativeEvidencePages = Math.round(totalPages * routing.native_evidence_rate / 100)
  const ocrEvidencePages = Math.round(totalPages * routing.ocr_evidence_rate / 100)
  const supervisorPages = Math.round(totalPages * routing.supervisor_rate / 100)
  const detailPages = Math.min(supervisorPages, Math.round(totalPages * routing.detail_rate / 100))
  const visionPages = Math.round(detailPages * routing.vision_share_of_detail / 100)
  const elementsPages = Math.max(0, detailPages - visionPages)
  const supervisor = callCost(supervisorModel, supervisorPages, assumptions.supervisor)
  const elements = callCost(detailModel, elementsPages, assumptions.elements)
  const vision = callCost(detailModel, visionPages, assumptions.vision)

  return {
    totalPages,
    nativeEvidencePages,
    ocrEvidencePages,
    supervisorPages,
    detailPages,
    elementsPages,
    visionPages,
    supervisor,
    elements,
    vision,
    total: supervisor.total + elements.total + vision.total,
    totalInputTokens: supervisor.inputTokens + elements.inputTokens + vision.inputTokens,
    totalOutputTokens: supervisor.outputTokens + elements.outputTokens + vision.outputTokens,
  }
}

function PriceBasis({ label, model }) {
  return (
    <div className="card" style={{ padding: 10, boxShadow: 'none' }}>
      <div style={{ fontSize: 11, color: 'var(--text-dim)', marginBottom: 2 }}>{label}</div>
      <div style={{ fontSize: 12, fontWeight: 600 }}>{model.name}</div>
      <div style={{ fontSize: 10, color: 'var(--text-dim)', marginTop: 2 }}>
        {currency(model.input_cost_per_million, 2)}/M input · {currency(model.output_cost_per_million, 2)}/M output
      </div>
    </div>
  )
}

function RouteSummary({ plan }) {
  const rows = [
    ['Native evidence', plan.nativeEvidencePages, 'Extracted without a foundation-model call', null],
    ['Optional local OCR evidence', plan.ocrEvidencePages, 'Tesseract evidence when native text is insufficient; runtime cost is not included', null],
    ['Supervisor route decisions', plan.supervisorPages, `${fmt(plan.supervisor.inputTokens)} input · ${fmt(plan.supervisor.outputTokens)} output tokens`, plan.supervisor.total],
    ['Elements detail delegation', plan.elementsPages, `${fmt(plan.elements.inputTokens)} input · ${fmt(plan.elements.outputTokens)} output tokens`, plan.elements.total],
    ['Vision-enriched detail delegation', plan.visionPages, `${fmt(plan.vision.inputTokens)} input · ${fmt(plan.vision.outputTokens)} output tokens`, plan.vision.total],
  ]

  return (
    <div style={{ overflowX: 'auto' }}>
      <table style={{ width: '100%', minWidth: 560, borderCollapse: 'collapse', fontSize: 12 }}>
        <thead>
          <tr style={{ borderBottom: '1px solid var(--border)' }}>
            <th style={{ padding: '6px 4px', textAlign: 'left', color: 'var(--text-dim)' }}>Route stage</th>
            <th style={{ padding: '6px 4px', textAlign: 'right', color: 'var(--text-dim)' }}>Pages / calls</th>
            <th style={{ padding: '6px 4px', textAlign: 'left', color: 'var(--text-dim)' }}>Planning evidence</th>
            <th style={{ padding: '6px 4px', textAlign: 'right', color: 'var(--text-dim)' }}>Model cost</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([label, calls, detail, cost]) => (
            <tr key={label} style={{ borderBottom: '1px solid var(--border)' }}>
              <td style={{ padding: '7px 4px', fontWeight: 600 }}>{label}</td>
              <td style={{ padding: '7px 4px', textAlign: 'right', fontFamily: 'SF Mono, Menlo, monospace' }}>{fmt(calls)}</td>
              <td style={{ padding: '7px 8px', color: 'var(--text-dim)' }}>{detail}</td>
              <td style={{ padding: '7px 4px', textAlign: 'right', fontFamily: 'SF Mono, Menlo, monospace' }}>
                {cost === null ? 'Not priced' : currency(cost, 4)}
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  )
}

function Notice({ children, tone = 'info' }) {
  const tones = {
    info: { background: 'var(--accent-subtle)', border: 'var(--accent-border)' },
    caution: { background: 'var(--thinking-bg)', border: 'var(--thinking-border)' },
  }
  return (
    <div style={{
      padding: '9px 11px',
      borderRadius: 8,
      border: `1px solid ${tones[tone].border}`,
      background: tones[tone].background,
      color: 'var(--text-dim)',
      fontSize: 12,
      lineHeight: 1.45,
    }}>
      {children}
    </div>
  )
}

function BasicCalculator({ config }) {
  const presets = Object.values(config.presets || {})
  const models = Object.values(config.models || {})
  const routingProfiles = config.routing_profiles || FALLBACK_ROUTING_PROFILES
  const routeKeys = Object.keys(routingProfiles)
  const assumptions = { ...FALLBACK_ROUTE_ASSUMPTIONS, ...(config.route_assumptions || {}) }

  const [preset, setPreset] = useState(presets[0]?.name || '')
  const [documents, setDocuments] = useState(100)
  const [pagesPerDocument, setPagesPerDocument] = useState(config.ingestion?.avg_pages_per_document || 15)
  const [routeProfile, setRouteProfile] = useState(routeKeys[0] || 'native_first')
  const [modelName, setModelName] = useState(models[0]?.name || '')
  const [result, setResult] = useState(null)

  const model = getModel(models, modelName)
  const profile = routingProfiles[routeProfile] || routingProfiles[routeKeys[0]] || FALLBACK_ROUTING_PROFILES.native_first
  const selectedPreset = presets.find(item => item.name === preset)

  const applyPreset = (name) => {
    setPreset(name)
    const selected = presets.find(item => item.name === name)
    if (!selected) return
    setPagesPerDocument(selected.pages_per_document || pagesPerDocument)
    if (models.some(item => item.name === selected.recommended_model)) setModelName(selected.recommended_model)
    setResult(null)
  }

  useEffect(() => {
    if (presets[0]) applyPreset(presets[0].name)
  }, [])

  const calculate = () => {
    setResult(makeRunPlan({
      documents,
      pagesPerDocument,
      routing: profile,
      assumptions,
      supervisorModel: model,
      detailModel: model,
    }))
  }

  return (
    <div>
      <div style={{ marginBottom: 12 }}>
        <div style={{ fontSize: 15, fontWeight: 650, marginBottom: 4 }}>Document planning estimate</div>
        <div style={{ fontSize: 12, color: 'var(--text-dim)' }}>
          Estimate a realistic BADGERS run: native evidence first, optional local OCR evidence, then conditional supervisor and details work.
        </div>
      </div>

      <Notice>
        This is a Bedrock token-cost planning estimate, not a quote. Native adapters and local Tesseract are represented in the route plan but have no foundation-model token cost here. Storage, Lambda/ECS, image-enhancement compute, retries, and network costs are excluded.
      </Notice>

      <div className="card" style={{ padding: 12, marginTop: 12, marginBottom: 12 }}>
        <div style={{ fontSize: 12, fontWeight: 650, marginBottom: 8 }}>1. Describe the batch</div>
        <div style={{ display: 'grid', gridTemplateColumns: 'minmax(170px, 1fr) minmax(120px, .55fr) minmax(120px, .55fr)', gap: 10 }}>
          <div>
            <label style={{ fontSize: 11, color: 'var(--text-dim)', display: 'block', marginBottom: 3 }}>Document preset</label>
            <select value={preset} onChange={e => applyPreset(e.target.value)}>
              {presets.map(item => <option key={item.name} value={item.name}>{item.name}</option>)}
            </select>
            {selectedPreset?.description && <div style={{ fontSize: 10, color: 'var(--text-dim)', marginTop: 3 }}>{selectedPreset.description}</div>}
          </div>
          <Field label="Documents" value={documents} onChange={value => { setDocuments(value); setResult(null) }} min={1} />
          <Field label="Average pages / document" value={pagesPerDocument} onChange={value => { setPagesPerDocument(value); setResult(null) }} min={1} />
        </div>
      </div>

      <div className="card" style={{ padding: 12, marginBottom: 12 }}>
        <div style={{ fontSize: 12, fontWeight: 650, marginBottom: 8 }}>2. Choose the expected routing posture</div>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(190px, 1fr))', gap: 8 }}>
          {routeKeys.map(key => {
            const item = routingProfiles[key]
            const active = key === routeProfile
            return (
              <button
                key={key}
                onClick={() => { setRouteProfile(key); setResult(null) }}
                style={{
                  textAlign: 'left',
                  padding: 10,
                  borderColor: active ? 'var(--accent)' : 'var(--border)',
                  background: active ? 'var(--accent-subtle)' : 'var(--surface)',
                  boxShadow: active ? 'var(--focus-ring)' : 'none',
                }}
              >
                <div style={{ fontSize: 12, fontWeight: 650, marginBottom: 4 }}>{item.name}</div>
                <div style={{ fontSize: 11, color: 'var(--text-dim)', fontWeight: 400, lineHeight: 1.35 }}>{item.description}</div>
              </button>
            )
          })}
        </div>
      </div>

      <div className="card" style={{ padding: 12, marginBottom: 12 }}>
        <div style={{ fontSize: 12, fontWeight: 650, marginBottom: 8 }}>3. Select a model-price basis</div>
        <div style={{ display: 'grid', gridTemplateColumns: 'minmax(180px, 1fr) minmax(230px, 1fr)', gap: 10, alignItems: 'end' }}>
          <div>
            <label style={{ fontSize: 11, color: 'var(--text-dim)', display: 'block', marginBottom: 3 }}>Deployed model catalog</label>
            <select value={modelName} onChange={e => { setModelName(e.target.value); setResult(null) }}>
              {models.map(item => <option key={item.name} value={item.name}>{item.name}</option>)}
            </select>
          </div>
          <PriceBasis label="Used for supervisor and detail-agent estimate" model={model} />
        </div>
      </div>

      <div style={{ display: 'flex', gap: 8, marginBottom: 12 }}>
        <button className="primary" onClick={calculate} style={{ flex: 1 }}>Calculate route estimate</button>
      </div>

      {result ? (
        <div className="card" style={{ padding: 12, border: '1px solid var(--accent)' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', gap: 12, alignItems: 'baseline', marginBottom: 8, flexWrap: 'wrap' }}>
            <div style={{ fontSize: 13, fontWeight: 650 }}>Expected plan for {fmt(result.totalPages)} pages</div>
            <div style={{ fontSize: 11, color: 'var(--text-dim)' }}>{profile.name} posture</div>
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(132px, 1fr))', gap: 7, marginBottom: 12 }}>
            <ResultCard label="Expected model cost" value={currency(result.total, 4)} />
            <ResultCard label="Planning range" value={`${currency(result.total * 0.75, 4)}–${currency(result.total * 1.35, 4)}`} detail="Routing uncertainty" />
            <ResultCard label="Cost / document" value={currency(documents ? result.total / documents : 0, 4)} />
            <ResultCard label="Cost / page" value={currency(result.totalPages ? result.total / result.totalPages : 0, 4)} />
          </div>
          <RouteSummary plan={result} />
        </div>
      ) : (
        <div className="card" style={{ padding: 24, textAlign: 'center', color: 'var(--text-dim)', fontSize: 12 }}>
          Choose the batch and routing posture, then calculate the expected run plan.
        </div>
      )}
    </div>
  )
}

function AdvancedCalculator({ config }) {
  const models = Object.values(config.models || {})
  const routeAssumptions = { ...FALLBACK_ROUTE_ASSUMPTIONS, ...(config.route_assumptions || {}) }
  const profile = (config.routing_profiles || FALLBACK_ROUTING_PROFILES).balanced || FALLBACK_ROUTING_PROFILES.balanced

  const [documents, setDocuments] = useState(100)
  const [pagesPerDocument, setPagesPerDocument] = useState(config.ingestion?.avg_pages_per_document || 15)
  const [routing, setRouting] = useState({
    native_evidence_rate: profile.native_evidence_rate,
    ocr_evidence_rate: profile.ocr_evidence_rate,
    supervisor_rate: profile.supervisor_rate,
    detail_rate: profile.detail_rate,
    vision_share_of_detail: profile.vision_share_of_detail,
  })
  const [assumptions, setAssumptions] = useState(routeAssumptions)
  const [supervisorModelName, setSupervisorModelName] = useState(models[0]?.name || '')
  const [detailModelName, setDetailModelName] = useState(models[0]?.name || '')
  const [result, setResult] = useState(null)

  const supervisorModel = getModel(models, supervisorModelName)
  const detailModel = getModel(models, detailModelName)

  const updateRouting = (field, value) => {
    setResult(null)
    setRouting(current => {
      const next = { ...current, [field]: value }
      if (field === 'supervisor_rate') next.detail_rate = Math.min(next.detail_rate, value)
      if (field === 'detail_rate') next.detail_rate = Math.min(value, next.supervisor_rate)
      return next
    })
  }

  const updateAssumption = (stage, field, value) => {
    setResult(null)
    setAssumptions(current => ({
      ...current,
      [stage]: { ...current[stage], [field]: Math.max(0, Number(value) || 0) },
    }))
  }

  const calculate = () => {
    setResult(makeRunPlan({
      documents,
      pagesPerDocument,
      routing,
      assumptions,
      supervisorModel,
      detailModel,
    }))
  }

  const reset = () => {
    setDocuments(100)
    setPagesPerDocument(config.ingestion?.avg_pages_per_document || 15)
    setRouting({
      native_evidence_rate: profile.native_evidence_rate,
      ocr_evidence_rate: profile.ocr_evidence_rate,
      supervisor_rate: profile.supervisor_rate,
      detail_rate: profile.detail_rate,
      vision_share_of_detail: profile.vision_share_of_detail,
    })
    setAssumptions(routeAssumptions)
    setSupervisorModelName(models[0]?.name || '')
    setDetailModelName(models[0]?.name || '')
    setResult(null)
  }

  return (
    <div>
      <div style={{ marginBottom: 12 }}>
        <div style={{ fontSize: 15, fontWeight: 650, marginBottom: 4 }}>Run-plan estimator</div>
        <div style={{ fontSize: 12, color: 'var(--text-dim)' }}>
          Model the conditional path through native evidence, optional OCR, supervisor routing, Elements, and vision enrichment.
        </div>
      </div>

      <Notice tone="caution">
        This is a simulation of expected routing, not a way to change deployment routing or model assignments. It deliberately does not assume every specialist runs on every page. Use a report’s recorded LLM cost to reconcile an estimate with an actual run.
      </Notice>

      <div className="card" style={{ padding: 12, marginTop: 12, marginBottom: 12 }}>
        <div style={{ fontSize: 12, fontWeight: 650, marginBottom: 8 }}>Volume and deployed price basis</div>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(160px, 1fr))', gap: 10 }}>
          <Field label="Documents" value={documents} onChange={value => { setDocuments(value); setResult(null) }} min={1} />
          <Field label="Average pages / document" value={pagesPerDocument} onChange={value => { setPagesPerDocument(value); setResult(null) }} min={1} />
          <div>
            <label style={{ fontSize: 11, color: 'var(--text-dim)', display: 'block', marginBottom: 3 }}>Supervisor price basis</label>
            <select value={supervisorModelName} onChange={e => { setSupervisorModelName(e.target.value); setResult(null) }}>
              {models.map(item => <option key={item.name} value={item.name}>{item.name}</option>)}
            </select>
          </div>
          <div>
            <label style={{ fontSize: 11, color: 'var(--text-dim)', display: 'block', marginBottom: 3 }}>Details price basis</label>
            <select value={detailModelName} onChange={e => { setDetailModelName(e.target.value); setResult(null) }}>
              {models.map(item => <option key={item.name} value={item.name}>{item.name}</option>)}
            </select>
          </div>
        </div>
      </div>

      <div className="card" style={{ padding: 12, marginBottom: 12 }}>
        <div style={{ fontSize: 12, fontWeight: 650, marginBottom: 4 }}>Expected routing rates</div>
        <div style={{ fontSize: 11, color: 'var(--text-dim)', marginBottom: 10 }}>
          Rates are percentages of all pages, except the vision share, which is a percentage of detail delegations. Detail work cannot exceed supervisor-reviewed pages.
        </div>
        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: '12px 18px' }}>
          <PercentageField label="Native evidence coverage" value={routing.native_evidence_rate} onChange={value => updateRouting('native_evidence_rate', value)} help="Format-aware extraction captured usable evidence." />
          <PercentageField label="Optional local OCR evidence" value={routing.ocr_evidence_rate} onChange={value => updateRouting('ocr_evidence_rate', value)} help="Tesseract supports uncertain pages; it is not a gate." />
          <PercentageField label="Supervisor review" value={routing.supervisor_rate} onChange={value => updateRouting('supervisor_rate', value)} help="Pages where evidence needs a routing or quality decision." />
          <PercentageField label="Details delegation" value={routing.detail_rate} max={routing.supervisor_rate} onChange={value => updateRouting('detail_rate', value)} help="Pages sent to the current BADGERS details runtime." />
          <PercentageField label="Vision-enriched share of details" value={routing.vision_share_of_detail} onChange={value => updateRouting('vision_share_of_detail', value)} help="The remaining detail calls use the Elements path." />
        </div>
      </div>

      <div className="card" style={{ padding: 12, marginBottom: 12 }}>
        <div style={{ fontSize: 12, fontWeight: 650, marginBottom: 4 }}>Per-call token assumptions</div>
        <div style={{ fontSize: 11, color: 'var(--text-dim)', marginBottom: 10 }}>
          These are transparent planning assumptions, not prompt-length claims. Adjust them when a measured run establishes a better local baseline.
        </div>
        <div style={{ overflowX: 'auto' }}>
          <table style={{ width: '100%', minWidth: 520, borderCollapse: 'collapse', fontSize: 12 }}>
            <thead>
              <tr style={{ borderBottom: '1px solid var(--border)' }}>
                <th style={{ padding: '6px 4px', textAlign: 'left', color: 'var(--text-dim)' }}>Route stage</th>
                <th style={{ padding: '6px 4px', textAlign: 'right', color: 'var(--text-dim)' }}>Input tokens / call</th>
                <th style={{ padding: '6px 4px', textAlign: 'right', color: 'var(--text-dim)' }}>Output tokens / call</th>
              </tr>
            </thead>
            <tbody>
              {[
                ['supervisor', 'Supervisor route decision'],
                ['elements', 'Elements detail delegation'],
                ['vision', 'Vision-enriched detail delegation'],
              ].map(([key, label]) => (
                <tr key={key} style={{ borderBottom: '1px solid var(--border)' }}>
                  <td style={{ padding: '7px 4px', fontWeight: 600 }}>{label}</td>
                  <td style={{ padding: '7px 4px' }}>
                    <input aria-label={`${label} input tokens`} type="number" min="0" step="100" value={assumptions[key].input_tokens} onChange={e => updateAssumption(key, 'input_tokens', e.target.value)} style={{ textAlign: 'right', fontFamily: 'SF Mono, Menlo, monospace' }} />
                  </td>
                  <td style={{ padding: '7px 4px' }}>
                    <input aria-label={`${label} output tokens`} type="number" min="0" step="100" value={assumptions[key].output_tokens} onChange={e => updateAssumption(key, 'output_tokens', e.target.value)} style={{ textAlign: 'right', fontFamily: 'SF Mono, Menlo, monospace' }} />
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div style={{ display: 'flex', gap: 8, marginBottom: 12 }}>
        <button className="primary" onClick={calculate} style={{ flex: 1 }}>Calculate run plan</button>
        <button onClick={reset}>Reset</button>
      </div>

      {result ? (
        <div className="card" style={{ padding: 12, border: '1px solid var(--accent)' }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', gap: 12, alignItems: 'baseline', flexWrap: 'wrap', marginBottom: 9 }}>
            <div style={{ fontSize: 13, fontWeight: 650 }}>Expected route plan for {fmt(result.totalPages)} pages</div>
            <div style={{ fontSize: 11, color: 'var(--text-dim)' }}>{supervisorModel.name} → supervisor · {detailModel.name} → details</div>
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(132px, 1fr))', gap: 7, marginBottom: 12 }}>
            <ResultCard label="Model cost" value={currency(result.total, 4)} />
            <ResultCard label="Input tokens" value={fmt(result.totalInputTokens)} />
            <ResultCard label="Output tokens" value={fmt(result.totalOutputTokens)} />
            <ResultCard label="Detail delegations" value={fmt(result.detailPages)} detail={`${fmt(result.elementsPages)} Elements · ${fmt(result.visionPages)} vision`} />
          </div>
          <RouteSummary plan={result} />
        </div>
      ) : (
        <div className="card" style={{ padding: 24, textAlign: 'center', color: 'var(--text-dim)', fontSize: 12 }}>
          Tune the expected routing rates, then calculate the conditional run plan.
        </div>
      )}
    </div>
  )
}

export default function PricingCalculator() {
  const [config, setConfig] = useState(null)
  const [tab, setTab] = useState('basic')
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    fetch('/api/pricing-config')
      .then(response => response.json())
      .then(setConfig)
      .catch(() => setConfig(null))
      .finally(() => setLoading(false))
  }, [])

  if (loading) return <div className="card" style={{ padding: 40, textAlign: 'center', color: 'var(--text-dim)' }}>Loading pricing catalog...</div>
  if (!config) return <div className="card" style={{ padding: 40, textAlign: 'center', color: 'var(--text-dim)' }}>Failed to load the pricing catalog</div>

  return (
    <div>
      <div style={{ marginBottom: 12 }}>
        <div style={{ fontSize: 18, fontWeight: 700, marginBottom: 3 }}>Pricing planner</div>
        <div style={{ fontSize: 12, color: 'var(--text-dim)' }}>
          Forecast conditional BADGERS processing with prices from the currently deployed model catalog.
        </div>
      </div>
      <div style={{ display: 'flex', gap: 6, marginBottom: 12 }}>
        <button onClick={() => setTab('basic')} className={tab === 'basic' ? 'tab-active' : ''} style={{ fontSize: 12 }}>
          Document planning estimate
        </button>
        <button onClick={() => setTab('advanced')} className={tab === 'advanced' ? 'tab-active' : ''} style={{ fontSize: 12 }}>
          Run-plan estimator
        </button>
      </div>
      {tab === 'basic' ? <BasicCalculator config={config} /> : <AdvancedCalculator config={config} />}
    </div>
  )
}
