import { useState, useEffect, useCallback } from 'react'
import ShikiHighlighter from 'react-shiki'

const DEFAULT_LIKERT = ['Failed', 'Major errors', 'Partial success', 'Minor issues', 'Perfect']
const EXTENSION_LANGUAGES = { xml: 'xml', json: 'json', html: 'html', htm: 'html' }

function languageFor(filename) {
  const extension = String(filename || '').split('.').pop().toLowerCase()
  return EXTENSION_LANGUAGES[extension] || null
}

function ResultOutput({ content, filename }) {
  if (!content) return <pre className="eval-result-output">No content</pre>
  const language = languageFor(filename)
  if (!language) return <pre className="eval-result-output">{content}</pre>
  return <div className="eval-result-output"><ShikiHighlighter language={language} theme="github-dark">{content}</ShikiHighlighter></div>
}

function rubricFrom(evaluation) {
  const questions = evaluation?.questions || {}
  const core = Array.isArray(questions.core) ? questions.core : []
  const toolSpecific = Array.isArray(questions.tool_specific) ? questions.tool_specific : []
  return {
    labels: Array.isArray(evaluation?.likert_labels) && evaluation.likert_labels.length === 5
      ? evaluation.likert_labels
      : DEFAULT_LIKERT,
    passThreshold: Number.isFinite(evaluation?.pass_threshold) ? evaluation.pass_threshold : null,
    questions: [
      ...core.map(question => ({ ...question, group: 'Core review' })),
      ...toolSpecific.map((question, index) => ({ ...question, group: 'Specialist review', legacyField: `tool_q${index + 1}` })),
    ].filter(question => question?.id && question?.text),
  }
}

function ratingFor(rating, question, index) {
  if (rating[question.id] != null) return rating[question.id]
  // Older reviews stored specialist questions by position. Keep those answers
  // visible while new reviews use the manifest's stable question IDs.
  if (question.group === 'Specialist review') return rating[question.legacyField]
  return undefined
}

function scorecard(rating, rubric) {
  const likert = rubric.questions
    .map((question, index) => ({ question, value: ratingFor(rating, question, index) }))
    .filter(({ question, value }) => question.type === 'likert' && Number.isFinite(value))
    .map(({ value }) => value)
  const answered = rubric.questions.filter((question, index) => {
    const value = ratingFor(rating, question, index)
    return typeof value === 'string' ? Boolean(value.trim()) : value != null
  }).length
  const average = likert.length ? likert.reduce((total, value) => total + value, 0) / likert.length : null
  return { answered, average }
}

export default function Evaluator() {
  const [sessions, setSessions] = useState([])
  const [loading, setLoading] = useState(false)
  const [selected, setSelected] = useState('')
  const [results, setResults] = useState([])
  const [run, setRun] = useState(null)
  const [allRatings, setAllRatings] = useState({})
  const [index, setIndex] = useState(0)
  const [content, setContent] = useState('')
  const [loadingContent, setLoadingContent] = useState(false)
  const [rubric, setRubric] = useState(() => rubricFrom(null))
  const [saving, setSaving] = useState(false)
  const [saveMsg, setSaveMsg] = useState('')

  const currentResult = results[index] || null
  const currentRating = currentResult ? (allRatings[currentResult.artifact_id] || {}) : {}
  const currentScore = scorecard(currentRating, rubric)

  const refreshSessions = async () => {
    setLoading(true)
    try {
      const response = await fetch('/api/eval/sessions')
      if (!response.ok) throw new Error('Could not load evaluation runs')
      setSessions(await response.json())
    } catch {
      setSessions([])
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => { refreshSessions() }, [])

  const loadSession = async (sessionId) => {
    setSelected(sessionId)
    setIndex(0)
    setContent('')
    setRun(null)
    setRubric(rubricFrom(null))
    setSaveMsg('')
    try {
      const response = await fetch(`/api/eval/sessions/${encodeURIComponent(sessionId)}`)
      if (!response.ok) throw new Error('Could not load this evaluation run')
      const data = await response.json()
      setResults(data.results || [])
      setRun(data.run || null)
      setAllRatings(data.ratings || {})
    } catch {
      setResults([])
      setAllRatings({})
    }
  }

  const loadResult = useCallback(async (result) => {
    if (!result || !selected) {
      setContent('')
      setRubric(rubricFrom(null))
      return
    }
    setLoadingContent(true)
    try {
      const [outputResponse, manifestResponse] = await Promise.all([
        fetch(`/api/eval/sessions/${encodeURIComponent(selected)}/results/${result.result_index}`),
        fetch(`/api/eval/manifest-eval/${encodeURIComponent(result.specialist)}`),
      ])
      const output = outputResponse.ok ? await outputResponse.json() : { content: 'Error loading artifact' }
      const manifest = manifestResponse.ok ? await manifestResponse.json() : { evaluation: null }
      setContent(output.content || '')
      setRubric(rubricFrom(manifest.evaluation))
    } catch {
      setContent('Error loading artifact')
      setRubric(rubricFrom(null))
    } finally {
      setLoadingContent(false)
    }
  }, [selected])

  useEffect(() => {
    if (currentResult) loadResult(currentResult)
  }, [currentResult, loadResult])

  const setField = (field, value) => {
    if (!currentResult) return
    setAllRatings(previous => ({
      ...previous,
      [currentResult.artifact_id]: { ...(previous[currentResult.artifact_id] || {}), [field]: value },
    }))
  }

  const save = async ({ quiet = false } = {}) => {
    if (!selected || !currentResult) return true
    const responses = allRatings[currentResult.artifact_id] || {}
    if (!Object.keys(responses).length) return true
    if (!quiet) {
      setSaving(true)
      setSaveMsg('')
    }
    try {
      const response = await fetch(`/api/eval/sessions/${encodeURIComponent(selected)}/ratings`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ result_index: currentResult.result_index, responses }),
      })
      const data = await response.json()
      if (!response.ok || !data.ok) throw new Error(data.error || 'Could not save evaluation')
      if (!quiet) setSaveMsg('Saved')
      return true
    } catch (error) {
      if (!quiet) setSaveMsg(`Not saved: ${error.message}`)
      return false
    } finally {
      if (!quiet) setSaving(false)
    }
  }

  const navigate = async (direction) => {
    if (!await save({ quiet: true })) {
      setSaveMsg('Not saved — stay on this artifact and retry.')
      return
    }
    setSaveMsg('')
    setIndex(previous => Math.max(0, Math.min(results.length - 1, previous + direction)))
  }

  const reviewedArtifacts = results.reduce((total, result) => (
    total + (Object.keys(allRatings[result.artifact_id] || {}).length ? 1 : 0)
  ), 0)

  return (
    <div className="evaluation-bench">
      <div className="evaluation-bench-header">
        <div>
          <span className="evaluation-kicker">REVIEW WORKBENCH</span>
          <h2>Evaluation Bench</h2>
          <p>Review real specialist artifacts with their declared rubric. Use Reports alongside this view for source evidence and the canonical spine.</p>
        </div>
        <button onClick={refreshSessions} disabled={loading}>{loading ? 'Loading…' : 'Refresh runs'}</button>
      </div>

      <div className="evaluation-selector card">
        <label htmlFor="evaluation-session">Completed run</label>
        <select id="evaluation-session" value={selected} onChange={event => event.target.value && loadSession(event.target.value)}>
          <option value="">Select a run to review…</option>
          {sessions.map(session => <option key={session} value={session}>{session}</option>)}
        </select>
      </div>

      {selected && run && (
        <div className="evaluation-metrics">
          <Metric label="Artifacts" value={run.artifact_count} />
          <Metric label="Specialists" value={run.specialist_count} />
          <Metric label="Pages represented" value={run.page_count || '—'} />
          <Metric label="Artifacts reviewed" value={`${reviewedArtifacts}/${results.length}`} />
        </div>
      )}

      {results.length > 0 && currentResult && (
        <>
          <div className="evaluation-navigation">
            <div>
              <b>{currentResult.specialist}</b>
              <span>{currentResult.page_number ? `Page ${currentResult.page_number}` : 'Document-level'} · {currentResult.output_type?.toUpperCase()} · {currentResult.filename}</span>
            </div>
            <select aria-label="Select artifact" value={index} onChange={event => setIndex(Number(event.target.value))}>
              {results.map((result, resultIndex) => (
                <option key={result.artifact_id} value={resultIndex}>
                  {resultIndex + 1}. {result.specialist}{result.page_number ? ` · p${result.page_number}` : ''} · {result.output_type}
                </option>
              ))}
            </select>
            <button onClick={() => navigate(-1)} disabled={index === 0}>Previous</button>
            <span>{index + 1} / {results.length}</span>
            <button onClick={() => navigate(1)} disabled={index >= results.length - 1}>Next</button>
          </div>

          <div className="evaluation-grid">
            <section className="card evaluation-output">
              <div className="evaluation-section-heading">
                <div><span>ARTIFACT</span><h3>Specialist output</h3></div>
                <small>Compare this with the page evidence and canonical spine in Reports.</small>
              </div>
              {loadingContent ? <div className="evaluation-loading">Loading artifact and rubric…</div> : <ResultOutput content={content} filename={currentResult.filename} />}
            </section>

            <section className="card evaluation-rubric">
              <div className="evaluation-section-heading">
                <div><span>RUBRIC</span><h3>Review judgement</h3></div>
                <div className="evaluation-score"><b>{currentScore.answered}/{rubric.questions.length || '—'}</b><small>answered</small></div>
              </div>

              {rubric.passThreshold && <div className="evaluation-note">Pass threshold: {rubric.passThreshold}/5. {currentScore.average != null && `Current average: ${currentScore.average.toFixed(1)}/5${currentScore.average >= rubric.passThreshold ? ' — meets threshold.' : ' — below threshold.'}`}</div>}
              {!loadingContent && !rubric.questions.length && <div className="evaluation-empty">This specialist has no declared evaluation rubric. Add one to its manifest before using this artifact for a scored review.</div>}

              {rubric.questions.map((question, questionIndex) => (
                <RubricQuestion key={question.id} question={question} labels={rubric.labels} value={ratingFor(currentRating, question, questionIndex)} onChange={setField} />
              ))}

              <div className="evaluation-save">
                <button className="primary" onClick={() => save()} disabled={saving || !rubric.questions.length}>{saving ? 'Saving…' : 'Save review'}</button>
                {saveMsg && <span>{saveMsg}</span>}
              </div>
            </section>
          </div>
        </>
      )}

      {!results.length && <div className="card evaluation-empty-state">{selected ? 'This run has no reviewable XML, JSON, HTML, or text specialist artifacts.' : 'Choose a completed run to review its specialist artifacts.'}</div>}
    </div>
  )
}

function Metric({ label, value }) {
  return <div className="card evaluation-metric"><span>{label}</span><b>{value}</b></div>
}

function RubricQuestion({ question, labels, value, onChange }) {
  if (question.type === 'text') {
    return <div className="evaluation-question"><label htmlFor={`evaluation-${question.id}`}>{question.text}</label><textarea id={`evaluation-${question.id}`} rows={3} value={value || ''} onChange={event => onChange(question.id, event.target.value)} /></div>
  }

  return (
    <div className="evaluation-question">
      <label>{question.text}</label>
      <div className="evaluation-likert" role="group" aria-label={question.text}>
        {labels.map((label, index) => {
          const score = index + 1
          return <button key={label} type="button" className={value === score ? 'selected' : ''} onClick={() => onChange(question.id, score)} title={label}>{score}</button>
        })}
        <span>{value ? labels[value - 1] : 'Not scored'}</span>
      </div>
    </div>
  )
}
