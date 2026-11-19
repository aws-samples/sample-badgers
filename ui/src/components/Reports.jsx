import React, { useCallback, useEffect, useMemo, useState } from 'react'
import ShikiHighlighter from 'react-shiki'
import CopyButton from './CopyButton'

const VIEW_TABS = [
  ['overview', '▦ Overview'],
  ['reader', '◫ Page Reader'],
  ['audit', '✓ Audit Trail'],
]

function formatDate(value) {
  if (!value) return '—'
  try { return new Date(value).toLocaleString() } catch { return value }
}

function duration(start, end) {
  if (!start || !end) return '—'
  const ms = new Date(end).getTime() - new Date(start).getTime()
  if (!Number.isFinite(ms) || ms < 0) return '—'
  return ms < 60000 ? `${Math.round(ms / 1000)}s` : `${Math.floor(ms / 60000)}m ${Math.round((ms % 60000) / 1000)}s`
}

export default function Reports() {
  const [reports, setReports] = useState([])
  const [reportId, setReportId] = useState('')
  const [manifest, setManifest] = useState(null)
  const [loadedReportId, setLoadedReportId] = useState('')
  const [view, setView] = useState('overview')
  const [pageIndex, setPageIndex] = useState(0)
  const [spineTab, setSpineTab] = useState('rendered')
  const [imageUrl, setImageUrl] = useState('')
  // Empty unless the run enhanced this page. Drives whether the image pane offers
  // tabs at all rather than showing an empty "Enhanced" view.
  const [enhancedImageUrl, setEnhancedImageUrl] = useState('')
  const [inspectionUrls, setInspectionUrls] = useState({})
  const [selectedInspectionIndex, setSelectedInspectionIndex] = useState(null)
  const [imageTab, setImageTab] = useState('original')
  const [xml, setXml] = useState('')
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  const currentPage = manifest?.pages?.[pageIndex] || null

  const refresh = useCallback(async () => {
    setLoading(true)
    setError('')
    try {
      const response = await fetch('/api/reports')
      const data = await response.json()
      if (!response.ok) throw new Error(data.error || 'Could not load reports')
      const next = data.reports || []
      setReports(next)
      setReportId(previous => previous && next.some(item => item.report_id === previous) ? previous : (next[0]?.report_id || ''))
    } catch (e) {
      setReports([])
      setError(e.message)
    }
    setLoading(false)
  }, [])

  useEffect(() => { refresh() }, [refresh])

  useEffect(() => {
    if (!reportId) {
      setManifest(null)
      setLoadedReportId('')
      setImageUrl('')
      setEnhancedImageUrl('')
      setInspectionUrls({})
      setSelectedInspectionIndex(null)
      setXml('')
      return
    }
    let cancelled = false
    setManifest(null)
    setLoadedReportId('')
    setImageUrl('')
    setEnhancedImageUrl('')
    setInspectionUrls({})
    setSelectedInspectionIndex(null)
    setXml('')
    setLoading(true)
    setError('')
    fetch(`/api/reports/${encodeURIComponent(reportId)}/manifest`)
      .then(async response => {
        const data = await response.json()
        if (!response.ok) throw new Error(data.error || 'Could not load report')
        if (!cancelled) {
          setManifest(data)
          setLoadedReportId(reportId)
          setPageIndex(0)
          setView('overview')
        }
      })
      .catch(e => { if (!cancelled) setError(e.message) })
      .finally(() => { if (!cancelled) setLoading(false) })
    return () => { cancelled = true }
  }, [reportId])

  useEffect(() => {
    if (!reportId || !currentPage || loadedReportId !== reportId) {
      setImageUrl('')
      setEnhancedImageUrl('')
      setInspectionUrls({})
      setSelectedInspectionIndex(null)
      setXml('')
      return
    }
    setImageUrl('')
    setEnhancedImageUrl('')
    setInspectionUrls({})
    setSelectedInspectionIndex(null)
    setImageTab('original')
    setXml('')
    let cancelled = false
    const objectUrls = []
    const base = `/api/reports/${encodeURIComponent(reportId)}/pages/${encodeURIComponent(currentPage.page_number)}`
    // Only requested when the manifest declares one, so an un-enhanced page (or a
    // report generated before enhanced copies were kept) costs no extra request.
    const hasEnhanced = Boolean(currentPage.enhanced_image_key)
    const hasPageImage = Boolean(currentPage.image_key)
    const inspections = currentPage.inspections || []
    const cropRequests = inspections.map((inspection, index) => {
      if (!inspection.crop_image_key) return Promise.resolve(null)
      return fetch(`${base}/inspections/${index}/image`)
        .then(response => (response.ok ? response.blob() : null))
        .catch(() => null)
    })
    Promise.all([
      hasPageImage
        ? fetch(`${base}/image`).then(async response => {
            if (!response.ok) throw new Error('Could not load page image')
            return response.blob()
          })
        : Promise.resolve(null),
      fetch(`${base}/xml`).then(async response => {
        if (!response.ok) throw new Error('Could not load page spine')
        return response.text()
      }),
      // Supplementary images resolve to null on failure so a missing enhanced
      // image or crop cannot stop the page and its remaining evidence rendering.
      hasEnhanced
        ? fetch(`${base}/enhanced-image`)
            .then(response => (response.ok ? response.blob() : null))
            .catch(() => null)
        : Promise.resolve(null),
      Promise.all(cropRequests),
    ]).then(([blob, pageXml, enhancedBlob, cropBlobs]) => {
      if (cancelled) return
      if (blob) {
        const url = URL.createObjectURL(blob)
        objectUrls.push(url)
        setImageUrl(url)
      }
      setXml(pageXml)
      if (enhancedBlob) {
        const enhancedUrl = URL.createObjectURL(enhancedBlob)
        objectUrls.push(enhancedUrl)
        setEnhancedImageUrl(enhancedUrl)
      }
      const nextInspectionUrls = {}
      cropBlobs.forEach((cropBlob, index) => {
        if (!cropBlob) return
        const cropUrl = URL.createObjectURL(cropBlob)
        objectUrls.push(cropUrl)
        nextInspectionUrls[index] = cropUrl
      })
      setInspectionUrls(nextInspectionUrls)
    }).catch(e => { if (!cancelled) setError(e.message) })
    return () => {
      cancelled = true
      for (const url of objectUrls) URL.revokeObjectURL(url)
    }
  }, [reportId, currentPage, loadedReportId])

  useEffect(() => {
    const handler = event => {
      if (view !== 'reader' || !manifest?.pages?.length) return
      if (event.key === 'ArrowLeft') setPageIndex(index => Math.max(0, index - 1))
      if (event.key === 'ArrowRight') setPageIndex(index => Math.min(manifest.pages.length - 1, index + 1))
      if (event.key === 'Home') setView('overview')
    }
    window.addEventListener('keydown', handler)
    return () => window.removeEventListener('keydown', handler)
  }, [view, manifest])

  const pageSpecialists = useMemo(() => currentPage?.specialists || [], [currentPage])
  const documentSpine = useMemo(() => {
    if (!manifest?.pages) return ''
    // Reports made since the index was widened carry it ready-made (outline, element counts,
    // keywords and topics); older reports only have each page's summary to show.
    if (manifest.document_index) return manifest.document_index
    return `<document_spine job_id="${manifest.job_id || manifest.report_id}" pages="${manifest.pages.length}">\n${manifest.pages.map(page => `  <page number="${page.page_number}" source="${page.spine_key}">\n    <summary>${page.summary || ''}</summary>\n  </page>`).join('\n')}\n</document_spine>`
  }, [manifest])

  const openPage = index => {
    setPageIndex(index)
    setSpineTab('rendered')
    setView('reader')
  }

  const download = async () => {
    if (!reportId || loadedReportId !== reportId) return
    try {
      const response = await fetch(`/api/reports/${encodeURIComponent(reportId)}/download`)
      if (!response.ok) throw new Error('Could not download report')
      const blob = await response.blob()
      const url = URL.createObjectURL(blob)
      const link = document.createElement('a')
      link.href = url
      link.download = `${reportId}.html`
      link.click()
      URL.revokeObjectURL(url)
    } catch (e) { setError(e.message) }
  }

  // Removes the job behind this report: its job rows, the report, the document package
  // and every result file. The source upload stays, since other jobs read it.
  const deleteJob = async () => {
    if (!reportId || loadedReportId !== reportId) return
    const jobId = manifest?.job_id || reportId
    if (!window.confirm('Delete this job?\n\nThis permanently removes the job record, its report, and all of its specialist result files from S3. The uploaded document is kept. This cannot be undone.')) return
    try {
      let response = await fetch(`/api/jobs/${encodeURIComponent(jobId)}`, { method: 'DELETE' })
      if (response.status === 409 && window.confirm('This job is still marked as running. Delete it anyway?')) {
        response = await fetch(`/api/jobs/${encodeURIComponent(jobId)}?force=1`, { method: 'DELETE' })
      }
      if (!response.ok && response.status !== 409) {
        throw new Error((await response.json().catch(() => ({}))).error || `HTTP ${response.status}`)
      }
      if (response.status === 409) return
      setReportId('')
      await refresh()
    } catch (e) { setError(e.message) }
  }

  if (loading && !manifest && reports.length === 0) {
    return <div className="card report-empty">Loading reports...</div>
  }

  return (
    <div className="reports-root">
      <div className="report-toolbar">
        <select value={reportId} onChange={event => setReportId(event.target.value)}>
          <option value="">Select a completed report...</option>
          {reports.map(report => <option key={report.report_id} value={report.report_id}>{report.title} — {formatDate(report.created_at)}</option>)}
        </select>
        <button onClick={refresh}>🔄 Refresh</button>
        <button className="primary" onClick={download} disabled={!manifest || loadedReportId !== reportId}>⇩ Download HTML</button>
        <button className="danger" onClick={deleteJob} disabled={!manifest || loadedReportId !== reportId}>🗑 Delete job</button>
      </div>

      {error && <div className="report-error">❌ {error}</div>}
      {!loading && reports.length === 0 && !error && <div className="card report-empty">No generated reports yet. Complete a document analysis to create one.</div>}

      {manifest && <>
        <div className="card report-context">
          <span className="report-status">COMPLETE</span>
          <div><b>{manifest.title}</b><small>{manifest.page_count} pages · {manifest.invocation_count} specialist invocations · {manifest.session_id} · {formatDate(manifest.created_at)}</small></div>
        </div>
        <div className="report-subtabs">
          {VIEW_TABS.map(([id, label]) => <button key={id} className={view === id ? 'tab-active' : ''} onClick={() => setView(id)}>{label}</button>)}
        </div>

        {view === 'overview' && <ReportOverview manifest={manifest} openPage={openPage} />}
        {view === 'reader' && currentPage && <PageReader
          manifest={manifest}
          page={currentPage}
          pageIndex={pageIndex}
          setPageIndex={setPageIndex}
          imageUrl={imageUrl}
          enhancedImageUrl={enhancedImageUrl}
          inspectionUrls={inspectionUrls}
          selectedInspectionIndex={selectedInspectionIndex}
          setSelectedInspectionIndex={setSelectedInspectionIndex}
          imageTab={imageTab}
          setImageTab={setImageTab}
          xml={xml}
          spineTab={spineTab}
          setSpineTab={setSpineTab}
          pageSpecialists={pageSpecialists}
          onIndex={() => setView('overview')}
        />}
        {view === 'audit' && <AuditTrail manifest={manifest} documentSpine={documentSpine} openPage={openPage} />}
      </>}
    </div>
  )
}

function ReportOverview({ manifest, openPage }) {
  return <>
    <div className="report-summary-grid">
      <div className="card report-summary"><span>ANALYSIS SUMMARY</span><h2>{manifest.title}</h2><p>{manifest.summary}</p><div className="report-chips"><i>{manifest.page_count} pages correlated</i><i>{manifest.specialist_count} unique specialists</i><i>{manifest.element_count} structured elements</i><i>Page spines retained</i></div></div>
      <div className="card report-metrics"><Metric label="Pages" value={manifest.page_count} /><Metric label="Invocations" value={manifest.invocation_count} /><Metric label="Complete" value={manifest.complete_count} /><Metric label="Failed" value={manifest.failed_count} /></div>
    </div>
    <div className="report-section-title">Document pages <span>Compare each analysis image with its canonical page spine</span></div>
    <div className="report-page-grid">{(manifest.pages || []).map((page, index) => <div className="card report-page-card" key={page.page_number}><div className="report-page-preview">📄<b>Page {page.page_number}</b></div><div className="report-page-meta"><div><b>Page {page.page_number}</b><em>COMPLETE</em></div><p>{page.summary}</p><div className="report-dots">{(page.specialists || []).map((_, dot) => <i key={dot} />)}</div><button onClick={() => openPage(index)}>Open page comparison</button></div></div>)}</div>
  </>
}

function Metric({ label, value }) {
  return <div><label>{label}</label><b>{value ?? 0}</b></div>
}

// One specialist's result as the report was built from it, in a modal. The server is asked for
// it by position in the manifest's list, so the browser never names a key or URI.
const MAX_HIGHLIGHT_CHARS = 1500000

function SpecialistOutputModal({ reportId, pageNumber, index, specialist, onClose }) {
  const [text, setText] = useState('')
  const [error, setError] = useState('')
  const [wrap, setWrap] = useState(false)
  const closeRef = React.useRef(null)

  useEffect(() => {
    let cancelled = false
    setText('')
    setError('')
    fetch(`/api/reports/${encodeURIComponent(reportId)}/pages/${encodeURIComponent(pageNumber)}/specialists/${index}/output`)
      .then(async response => {
        if (!response.ok) throw new Error((await response.json().catch(() => ({}))).error || `HTTP ${response.status}`)
        return response.text()
      })
      .then(body => { if (!cancelled) setText(body) })
      .catch(e => { if (!cancelled) setError(e.message) })
    return () => { cancelled = true }
  }, [reportId, pageNumber, index])

  useEffect(() => {
    closeRef.current?.focus()
    const onKey = event => { if (event.key === 'Escape') onClose() }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  const trimmed = text.trimStart()
  const isJson = trimmed.startsWith('{') || trimmed.startsWith('[')
  const filename = `${specialist.name || 'specialist'}-page-${pageNumber}.${isJson ? 'json' : 'xml'}`

  const download = () => {
    const url = URL.createObjectURL(new Blob([text], { type: 'text/plain' }))
    const link = document.createElement('a')
    link.href = url
    link.download = filename
    link.click()
    setTimeout(() => URL.revokeObjectURL(url), 1000)
  }

  let body
  if (error) body = <p className="report-output-note">Could not load this output: {error}</p>
  else if (!text) body = <p className="report-output-note">Loading…</p>
  else if (text.length > MAX_HIGHLIGHT_CHARS) body = <pre className={wrap ? 'wrap' : ''}>{text}</pre>
  else {
    try {
      body = <ShikiHighlighter language={isJson ? 'json' : 'xml'} theme="github-dark">{text}</ShikiHighlighter>
    } catch {
      body = <pre className={wrap ? 'wrap' : ''}>{text}</pre>
    }
  }

  return (
    <div className="report-output-backdrop" onMouseDown={event => { if (event.target === event.currentTarget) onClose() }}>
      <div className="report-output-modal" role="dialog" aria-modal="true" aria-label={`${specialist.name} output, page ${pageNumber}`}>
        <div className="report-output-head">
          <b>{specialist.name} · page {pageNumber}</b>
          <span>{specialist.output_bytes ? `${specialist.output_bytes.toLocaleString()} bytes` : ''}</span>
          <button onClick={() => setWrap(value => !value)} aria-pressed={wrap}>Wrap</button>
          <CopyButton getText={() => text} label="Copy output" />
          <button onClick={download} disabled={!text}>Download</button>
          <button ref={closeRef} onClick={onClose}>Close</button>
        </div>
        <small className="report-output-source">{specialist.s3_uri}</small>
        <div className={`report-output-body${wrap ? ' wrap' : ''}`}>{body}</div>
      </div>
    </div>
  )
}

// The copy control sits outside the scrolling element so it stays pinned to the
// visible corner instead of scrolling away with the document.
function XmlPane({ xml }) {
  if (!xml) return <pre className="report-code">Loading XML...</pre>

  let body
  try {
    body = <ShikiHighlighter language="xml" theme="github-dark">{xml}</ShikiHighlighter>
  } catch {
    // Highlighting is cosmetic; unreadable XML is not worth losing the pane over.
    body = <pre>{xml}</pre>
  }

  return (
    <div className="report-xml-pane">
      <div className="report-xml-copy">
        <CopyButton getText={() => xml} label="Copy raw XML" />
      </div>
      <div className="report-code report-xml-scroll">{body}</div>
    </div>
  )
}

function formatDimensions(value) {
  return Array.isArray(value) && value.length === 2 ? `${value[0]}×${value[1]} px` : '—'
}

function InspectionCards({ inspections, inspectionUrls, selectedIndex, onSelect }) {
  if (!inspections.length) return <p className="report-muted">No region inspections were recorded for this page.</p>
  return <div className="report-inspection-grid">{inspections.map((inspection, index) => {
    const cropUrl = inspectionUrls[index]
    const selected = selectedIndex === index
    return <button
      type="button"
      className={`report-inspection-card${selected ? ' selected' : ''}`}
      key={`${inspection.region_id || 'region'}-${index}`}
      onClick={() => cropUrl && onSelect(index)}
      disabled={!cropUrl}
    >
      <div className="report-inspection-thumb">
        {cropUrl ? <img src={cropUrl} alt={`Inspected crop ${inspection.region_id || index + 1}`} /> : <span>{inspection.error || 'Crop unavailable'}</span>}
      </div>
      <div className="report-inspection-body">
        <div className="report-inspection-title"><b>{inspection.region_id || `Region ${index + 1}`}</b><em>{inspection.confidence || (inspection.error ? 'ERROR' : 'UNRATED')}{inspection.capped ? ' · CAPPED' : ''}</em></div>
        {inspection.reading && <p><strong>Blind reading</strong>{inspection.reading}</p>}
        {inspection.concern && <p><strong>Original concern</strong>{inspection.concern}</p>}
        <dl>
          <dt>Source</dt><dd>{formatDimensions(inspection.source_px_size)}</dd>
          <dt>Output</dt><dd>{formatDimensions(inspection.output_px_size)}</dd>
          <dt>Scale</dt><dd>{inspection.scale_factor == null ? '—' : `${inspection.scale_factor}×`} · {inspection.detail || '—'}</dd>
          <dt>Flagged by</dt><dd>{inspection.flagged_by || '—'}</dd>
        </dl>
        {(inspection.notes || []).map((note, noteIndex) => <small key={noteIndex}>{note}</small>)}
      </div>
    </button>
  })}</div>
}

function PageReader({ manifest, page, pageIndex, setPageIndex, imageUrl, enhancedImageUrl, inspectionUrls, selectedInspectionIndex, setSelectedInspectionIndex, imageTab, setImageTab, xml, spineTab, setSpineTab, pageSpecialists, onIndex }) {
  const [outputIndex, setOutputIndex] = useState(-1)
  useEffect(() => { setOutputIndex(-1) }, [page.page_number])
  const inspections = page.inspections || []
  const selectedInspection = selectedInspectionIndex == null ? null : inspections[selectedInspectionIndex]
  const selectedInspectionUrl = selectedInspectionIndex == null ? '' : inspectionUrls[selectedInspectionIndex]
  const tabs = [['rendered', 'Rendered Spine'], ['inspections', `Inspections (${inspections.length})`], ['xml', 'Raw XML'], ['results', 'Specialists'], ['audit', 'Audit']]
  const selectInspection = index => {
    setSelectedInspectionIndex(index)
    setImageTab('inspection')
  }
  const imageTabs = [
    ['original', 'Page'],
    ...(enhancedImageUrl ? [['enhanced', 'Enhanced']] : []),
    ...(selectedInspectionUrl ? [['inspection', 'Inspection']] : []),
  ]

  return <>
    <div className="report-page-nav"><button onClick={onIndex}>⌂ Index</button><button disabled={pageIndex === 0} onClick={() => setPageIndex(pageIndex - 1)}>◀ Previous</button><b>Page {page.page_number} of {manifest.pages.length}</b><button disabled={pageIndex >= manifest.pages.length - 1} onClick={() => setPageIndex(pageIndex + 1)}>Next ▶</button></div>
    <div className="report-page-context">Spine: <code>{page.spine_key}</code> · {pageSpecialists.length} specialists · Keyboard ← → navigates pages</div>
    <div className="report-reader-grid">
      <div className="card report-image-pane">
        <div className="report-pane-head">🖼 Analysis Image <span>{imageTab === 'inspection' && selectedInspection ? selectedInspection.region_id : page.processing_mode === 'native_docx' || page.processing_mode === 'native_xlsx' ? `native ${page.processing_mode === 'native_xlsx' ? 'XLSX' : 'DOCX'} extraction; Vision image not required` : 'durable report copy'}</span></div>
        {imageTabs.length > 1 && <div className="report-spine-tabs">
          {imageTabs.map(([id, label]) => <button key={id} className={imageTab === id ? 'active' : ''} onClick={() => setImageTab(id)}>{label}</button>)}
        </div>}
        <div className="report-image-canvas">
          {imageTab === 'inspection' && selectedInspectionUrl
            ? <img src={selectedInspectionUrl} alt={`Inspected crop ${selectedInspection?.region_id || ''}`} />
            : imageTab === 'enhanced' && enhancedImageUrl
              ? <img src={enhancedImageUrl} alt={`Enhanced page ${page.page_number}`} />
              : imageUrl
                ? <img src={imageUrl} alt={`Page ${page.page_number} as analysed`} />
                : page.processing_mode === 'native_docx' || page.processing_mode === 'native_xlsx'
                  ? <span>Native {page.processing_mode === 'native_xlsx' ? 'XLSX' : 'DOCX'} extraction was sufficient for this page. No Vision image was created.</span>
                  : <span>Loading image...</span>}
        </div>
      </div>
      <div className="card report-spine-pane"><div className="report-pane-head">🌳 Correlated Page Spine <span>schema v2.0</span></div><div className="report-spine-tabs">{tabs.map(([id, label]) => <button key={id} className={spineTab === id ? 'active' : ''} onClick={() => setSpineTab(id)}>{label}</button>)}</div>
        {spineTab === 'rendered' && <div className="report-spine-scroll"><div className="report-callout"><b>Page {page.page_number} synthesis</b><br />{page.summary}</div><div className="report-tree">{(page.elements || []).map((element, index) => <div className="report-tree-node" key={element.id || index} style={{ marginLeft: Math.min(element.depth || 0, 5) * 16 }}><span>{element.tag || 'P'}</span>{element.text}<small>{element.id}</small></div>)}</div></div>}
        {spineTab === 'inspections' && <div className="report-spine-scroll"><InspectionCards inspections={inspections} inspectionUrls={inspectionUrls} selectedIndex={selectedInspectionIndex} onSelect={selectInspection} /></div>}
        {spineTab === 'xml' && <XmlPane xml={xml} />}
        {spineTab === 'results' && <div className="report-spine-scroll">{pageSpecialists.map((specialist, index) => <div className="report-result" key={`${specialist.name}-${index}`}><b>{specialist.name}</b><em>✓ COMPLETE</em>{specialist.output_key ? <button className="report-view-xml" onClick={() => setOutputIndex(index)}>View XML</button> : <small>{specialist.output_status ? `Output not retained (${specialist.output_status})` : 'Output was not copied into this older report'}</small>}<small>{specialist.s3_uri || 'Artifact retained'}</small></div>)}{outputIndex >= 0 && pageSpecialists[outputIndex] && <SpecialistOutputModal reportId={manifest.report_id} pageNumber={page.page_number} index={outputIndex} specialist={pageSpecialists[outputIndex]} onClose={() => setOutputIndex(-1)} />}</div>}
        {spineTab === 'audit' && <div className="report-spine-scroll">{(page.audit || []).length ? page.audit.map((record, index) => {
          const attempts = record.attempts || []
          const retried = attempts.length > 1
          return <div className="report-result" key={`${record.specialist}-${index}`}>
            <b>{record.specialist}</b>
            <em className={record.status === 'FAILED' ? 'failed' : ''}>{record.status}{retried ? ` after ${attempts.length} attempts` : ''}</em>
            {retried
              ? attempts.map((attempt, number) => <small className={attempt.status === 'FAILED' ? 'attempt failed' : 'attempt'} key={number}>Attempt {number + 1}: {attempt.status} · {formatDate(attempt.started_at)} → {formatDate(attempt.completed_at)} · {duration(attempt.started_at, attempt.completed_at)}{attempt.error ? ` · ${attempt.error}` : ''}</small>)
              : <small>{formatDate(record.started_at)} → {formatDate(record.completed_at)} · {duration(record.started_at, record.completed_at)}{record.error ? ` · ${record.error}` : ''}</small>}
          </div>
        }) : <p className="report-muted">No page timing records available.</p>}</div>}
      </div>
    </div>
  </>
}

function AuditTrail({ manifest, documentSpine, openPage }) {
  return <div className="report-audit-grid"><div><div className="card report-audit-card"><h3>Overall execution</h3><div className="report-audit-stats"><Metric label="Invocations" value={manifest.invocation_count} /><Metric label="Complete" value={manifest.complete_count} /><Metric label="Failed" value={manifest.failed_count} /><Metric label="Retried" value={manifest.retried_count} /><Metric label="Page Spines" value={manifest.page_count} /></div></div><div className="card report-audit-card"><h3>Per-page breakdown</h3>{(manifest.pages || []).map((page, index) => <div className="report-audit-row" key={page.page_number}><b>P{page.page_number}</b><span>{page.specialists?.length || 0} specialists · {page.elements?.length || 0} elements · canonical page spine retained</span><button onClick={() => openPage(index)}>View →</button></div>)}</div><div className="card report-audit-card"><h3>Document-wide correlated index</h3><pre className="report-code compact">{documentSpine}</pre></div></div><aside><div className="card report-audit-card"><h3>Run identity</h3><dl><dt>User</dt><dd>{manifest.user_name}</dd><dt>Session</dt><dd>{manifest.session_id}</dd><dt>Job</dt><dd>{manifest.job_id || manifest.report_id}</dd><dt>Document</dt><dd>{manifest.doc_id || '—'}</dd><dt>Generated</dt><dd>{formatDate(manifest.created_at)}</dd></dl></div><div className="card report-audit-card"><h3>Source</h3><p className="report-muted">{manifest.source_document_path}</p><h3>Specialists</h3><div className="report-chips">{(manifest.specialists || []).map(name => <i key={name}>{name}</i>)}</div></div></aside></div>
}
