import React, { useCallback, useEffect, useMemo, useState } from 'react'
import ShikiHighlighter from 'react-shiki'
import CopyButton from './CopyButton'
import { costNote, costOf, costOfUsage, formatCost, mergeCosts, priceFor } from '../llmCost.js'
import { buildTimeline, formatClock } from '../timeline.js'

// Per-million-token prices, read once per page load. null while loading or when the prices
// cannot be read: costs then show "—" instead of a made-up figure (a step that made no model
// call is still $0.00, which needs no price).
let modelPricesPromise = null
function useModelPrices() {
  const [prices, setPrices] = useState(null)
  useEffect(() => {
    let cancelled = false
    if (!modelPricesPromise) {
      modelPricesPromise = fetch('/api/model-prices')
        .then(response => (response.ok ? response.json() : Promise.reject(new Error(`HTTP ${response.status}`))))
        .then(body => body.models || {})
        .catch(() => { modelPricesPromise = null; return null })
    }
    modelPricesPromise.then(models => { if (!cancelled) setPrices(models) })
    return () => { cancelled = true }
  }, [])
  return prices
}

// The cost of one step's usage; null when there are model calls but no prices to price them.
const costFor = (usage, prices) => (prices || !usage?.calls ? costOfUsage(usage, prices || {}) : null)
// A sum that is unknown if any part is unknown, so a missing price never reads as a smaller total.
const sumCosts = costs => (costs.some(cost => cost === null) ? null : mergeCosts(costs))
const CostCell = ({ cost }) => <td title={costNote(cost)}>{formatCost(cost)}</td>
// A page audit record from before usage was stored has no usage field at all: unknown, not $0.00.
const auditCost = (record, prices) => (record.usage === undefined ? null : costFor(record.usage, prices))
const pageCost = (page, prices) => sumCosts((page.audit || []).map(record => auditCost(record, prices)))
const auditKey = record => `${record.specialist}|${record.started_at}|${record.result_s3_key || ''}`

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

function downloadFilename(manifest, reportId) {
  const raw = typeof manifest?.download_filename === 'string' ? manifest.download_filename : ''
  const cleaned = raw.replace(/[^A-Za-z0-9._-]+/g, '-').replace(/^[._-]+|[._-]+$/g, '').slice(0, 128)
  return cleaned.endsWith('.html') ? cleaned : `${cleaned || reportId}.html`
}

function archiveFilename(manifest, reportId) {
  const raw = typeof manifest?.archive_download_filename === 'string' ? manifest.archive_download_filename : ''
  const cleaned = raw.replace(/[^A-Za-z0-9._-]+/g, '-').replace(/^[._-]+|[._-]+$/g, '').slice(0, 128)
  return cleaned.endsWith('.zip') ? cleaned : `${cleaned || reportId}.zip`
}

function ReportThumbnail({ report, compact = false }) {
  const [imageUrl, setImageUrl] = useState('')

  useEffect(() => {
    let cancelled = false
    let objectUrl = ''
    setImageUrl('')
    fetch(`/api/reports/${encodeURIComponent(report.report_id)}/thumbnail`)
      .then(async response => {
        if (response.status === 204) return null
        if (!response.ok) return null
        return response.blob()
      })
      .then(blob => {
        if (!blob || cancelled) return
        objectUrl = URL.createObjectURL(blob)
        setImageUrl(objectUrl)
      })
      .catch(() => {
        // A missing thumbnail should never make the report catalog unusable.
      })
    return () => {
      cancelled = true
      if (objectUrl) URL.revokeObjectURL(objectUrl)
    }
  }, [report.report_id])

  const name = report.document_name || report.title || 'Untitled document'
  return <div className={`report-catalog-thumbnail${compact ? ' compact' : ''}`}>
    {imageUrl
      ? <img src={imageUrl} alt={`First page of ${name}`} />
      : <span aria-hidden="true">{report.document_type || 'Document'}</span>}
  </div>
}

function ReportCatalog({ reports, catalogView, setCatalogView, onOpen, onRefresh, loading }) {
  return <section className="report-catalog" aria-label="Completed reports">
    <div className="report-catalog-toolbar">
      <div>
        <h2>Completed reports</h2>
        <p>{reports.length ? `${reports.length} report${reports.length === 1 ? '' : 's'} available` : 'Reports appear here when an analysis completes.'}</p>
      </div>
      <div className="report-catalog-actions">
        <div className="report-view-toggle" role="group" aria-label="Report view">
          <button className={catalogView === 'gallery' ? 'tab-active' : ''} onClick={() => setCatalogView('gallery')} aria-pressed={catalogView === 'gallery'}>▦ Gallery</button>
          <button className={catalogView === 'list' ? 'tab-active' : ''} onClick={() => setCatalogView('list')} aria-pressed={catalogView === 'list'}>☷ List</button>
        </div>
        <button onClick={onRefresh} disabled={loading}>🔄 Refresh</button>
      </div>
    </div>

    {reports.length === 0
      ? <div className="card report-empty">No generated reports yet. Complete a document analysis to create one.</div>
      : catalogView === 'gallery'
        ? <div className="report-gallery">
          {reports.map(report => {
            const name = report.document_name || report.title || report.report_id
            return <button className="card report-gallery-card" key={report.report_id} onClick={() => onOpen(report.report_id)}>
              <ReportThumbnail report={report} />
              <div className="report-gallery-copy">
                <b title={name}>{name}</b>
                <span>{report.document_type || 'Document'}</span>
                <small>Run {formatDate(report.created_at)}</small>
                <small>{report.page_count || 0} page{Number(report.page_count) === 1 ? '' : 's'}</small>
              </div>
            </button>
          })}
        </div>
        : <div className="card report-list" role="list">
          {reports.map(report => {
            const name = report.document_name || report.title || report.report_id
            return <button className="report-list-row" role="listitem" key={report.report_id} onClick={() => onOpen(report.report_id)}>
              <ReportThumbnail report={report} compact />
              <b title={name}>{name}</b>
              <span>{report.document_type || 'Document'}</span>
              <time dateTime={report.created_at || undefined}>Run {formatDate(report.created_at)}</time>
              <small>{report.page_count || 0} page{Number(report.page_count) === 1 ? '' : 's'}</small>
            </button>
          })}
        </div>}
  </section>
}

export default function Reports() {
  const [reports, setReports] = useState([])
  const [reportId, setReportId] = useState('')
  const [catalogView, setCatalogView] = useState('gallery')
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
  const [pictureUrls, setPictureUrls] = useState({})
  const [selectedInspectionIndex, setSelectedInspectionIndex] = useState(null)
  const [imageTab, setImageTab] = useState('original')
  const [xml, setXml] = useState('')
  const [loading, setLoading] = useState(true)
  const [downloading, setDownloading] = useState(false)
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
      // A catalog is the Reports landing view. Keep an explicitly opened report
      // selected through refresh, but never turn the newest result into an
      // implicit selection.
      setReportId(previous => previous && next.some(item => item.report_id === previous) ? previous : '')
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
      setPictureUrls({})
      setSelectedInspectionIndex(null)
      setXml('')
      return
    }
    setImageUrl('')
    setEnhancedImageUrl('')
    setInspectionUrls({})
    setPictureUrls({})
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
    // The pictures Vision analyzed in a workbook; one failing leaves its card without a thumbnail.
    const pictureRequests = (currentPage.workbook_pictures || []).map((picture, index) => {
      if (!picture.image_key) return Promise.resolve(null)
      return fetch(`${base}/pictures/${index}/image`)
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
      Promise.all(pictureRequests),
    ]).then(([blob, pageXml, enhancedBlob, cropBlobs, pictureBlobs]) => {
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
      const nextPictureUrls = {}
      pictureBlobs.forEach((pictureBlob, index) => {
        if (!pictureBlob) return
        const pictureUrl = URL.createObjectURL(pictureBlob)
        objectUrls.push(pictureUrl)
        nextPictureUrls[index] = pictureUrl
      })
      setPictureUrls(nextPictureUrls)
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
    if (!reportId || loadedReportId !== reportId || downloading) return
    // The server adds the agent's timeline to the file first, which can take a few seconds the
    // first time; the button says so instead of looking stuck.
    setDownloading(true)
    try {
      const archiveAvailable = Boolean(manifest?.archive_key)
      const suffix = archiveAvailable ? '/download.zip' : '/download'
      const response = await fetch(`/api/reports/${encodeURIComponent(reportId)}${suffix}`)
      if (!response.ok) throw new Error('Could not download report')
      const blob = await response.blob()
      const url = URL.createObjectURL(blob)
      const link = document.createElement('a')
      link.href = url
      link.download = archiveAvailable ? archiveFilename(manifest, reportId) : downloadFilename(manifest, reportId)
      link.click()
      URL.revokeObjectURL(url)
    } catch (e) { setError(e.message) } finally { setDownloading(false) }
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

  const selectedReport = reports.find(report => report.report_id === reportId)

  return (
    <div className="reports-root">
      {error && <div className="report-error">❌ {error}</div>}

      {!reportId && <ReportCatalog
        reports={reports}
        catalogView={catalogView}
        setCatalogView={setCatalogView}
        onOpen={setReportId}
        onRefresh={refresh}
        loading={loading}
      />}

      {reportId && <div className="report-toolbar">
        <button onClick={() => setReportId('')}>← All reports</button>
        <div className="report-toolbar-title" title={selectedReport?.document_name || manifest?.title || ''}>
          <b>{selectedReport?.document_name || manifest?.title || 'Loading report…'}</b>
          <small>{selectedReport?.document_type || 'Document'}{selectedReport?.created_at ? ` · Run ${formatDate(selectedReport.created_at)}` : ''}</small>
        </div>
        <button onClick={refresh}>🔄 Refresh</button>
        <button className="primary" onClick={download} disabled={!manifest || loadedReportId !== reportId || downloading} aria-busy={downloading}>{downloading ? <><Spinner /> Preparing package…</> : manifest?.archive_key ? '⇩ Download report ZIP' : '⇩ Download HTML'}</button>
        <button className="danger" onClick={deleteJob} disabled={!manifest || loadedReportId !== reportId}>🗑 Delete job</button>
      </div>}

      {reportId && loading && !manifest && !error && <div className="card report-empty">Loading report…</div>}

      {manifest && <>
        <div className="card report-context">
          <span className="report-status">COMPLETE</span>
          <div><b>{manifest.title}</b><small>{manifest.page_count} pages · {executionHeadline(manifest)} · {manifest.session_id} · {formatDate(manifest.created_at)}</small></div>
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
          pictureUrls={pictureUrls}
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

// What the analysis made of a PowerPoint deck as a whole: slides, hidden slides and notes, charts read from the
// file, pictures described or not (with why), the Vision calls, and the text on the masters and layouts.
function DeckSummary({ deck }) {
  if (!deck || deck.kind !== 'pptx') return null
  const pictures = deck.pictures || {}
  const vision = deck.vision || {}
  const hidden = Number(deck.hidden_slides || 0)
  const rows = [
    ['Slides', `${deck.slides ?? 0} in the deck · ${deck.included_slides ?? 0} analyzed`],
    ['Hidden slides', hidden ? `${hidden} hidden · ${deck.hidden_slides_excluded ? 'left out of the analysis' : 'read'} (slide numbers are in each page's raw XML)` : 'none'],
    ['Speaker notes', deck.notes_excluded ? 'left out' : 'read'],
    ['Charts read from the file', formatCount(deck.charts_read_from_file)],
    ['Pictures', `${formatCount(pictures.described)} described from their original bytes · ${formatCount(pictures.not_analyzed)} not analyzed`],
    ['Vision', `${vision.model_id || '—'} · ${formatCount(vision.calls)} calls (${formatCount(vision.calls_failed)} failed) · ${formatCount(vision.input_tokens)} tokens in · ${formatCount(vision.output_tokens)} out`],
  ]
  return <div className="card report-audit-card">
    <h3>PowerPoint deck</h3>
    <dl>{rows.map(([label, value]) => <React.Fragment key={label}><dt>{label}</dt><dd>{value}</dd></React.Fragment>)}</dl>
    {(pictures.not_analyzed_items || []).length > 0 && <>
      <h3>Pictures not analyzed</h3>
      <ul>{pictures.not_analyzed_items.map((item, index) => <li key={index}>{item.name} (slide{(item.slides || []).length === 1 ? '' : 's'} {(item.slides || []).join(', ')}) — {item.reason || 'no reason recorded'}</li>)}</ul>
    </>}
    {(deck.template_text || []).length > 0 && <>
      <h3>Text on the masters and layouts (listed once)</h3>
      <ul>{deck.template_text.map((item, index) => <li key={index}><b>{item.source}</b> {item.text}</li>)}</ul>
    </>}
  </div>
}

// A few facts the processor recorded about an element, under it in the tree: where it is, how much of it shows, and
// for a picture what Vision made of it.
function elementBadges(element) {
  const a = element.attrs
  if (!a) return ''
  const out = []
  if (a.bbox) {
    const v = a.bbox.split(',').map(Number)
    if (v.length === 4 && v.every(Number.isFinite)) out.push(`at ${v[0].toFixed(2)}, ${v[1].toFixed(2)} · ${v[2].toFixed(2)}×${v[3].toFixed(2)}`)
  }
  if (a.visible_share && Number(a.visible_share) < 1) out.push(`${Math.round(Number(a.visible_share) * 100)}% visible`)
  if (a.classification) out.push(`${a.classification}${a.confidence_percent ? ` ${a.confidence_percent}%` : ''}`)
  if (a.requires_human_review === 'true') out.push('review')
  if (a.chart_read === 'incomplete') out.push('chart not fully read')
  return out.join(' · ')
}

function ReportOverview({ manifest, openPage }) {
  const execution = executionSummary(manifest)
  return <>
    <div className="report-summary-grid">
      <div className="card report-summary"><span>ANALYSIS SUMMARY</span><h2>{manifest.title}</h2><p>{manifest.summary}</p><div className="report-chips"><i>{manifest.page_count} pages correlated</i><i>{manifest.specialist_count} unique specialists</i><i>{manifest.element_count} structured elements</i><i>Page spines retained</i></div></div>
      <div className="card report-metrics"><Metric label="Pages" value={manifest.page_count} /><Metric label={execution ? 'Processor invocations' : 'Tracked invocations'} value={execution?.processor_invocations ?? manifest.invocation_count} />{execution && <><Metric label="Native page evidence" value={execution.native_page_evidence_records} /><Metric label="Orchestration records" value={execution.orchestration_records} /></>}<Metric label="Complete" value={manifest.complete_count} /><Metric label="Failed" value={manifest.failed_count} /></div>
    </div>
    <DeckSummary deck={manifest.deck_summary} />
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

// The pictures Vision analyzed in a workbook, with what Vision said about each one. Same card
// layout as the inspections; clicking a card shows that picture in the image pane.
function PictureCards({ pictures, pictureUrls, selectedIndex, onSelect }) {
  if (!pictures.length) return <p className="report-muted">No pictures were analyzed on this page.</p>
  return <div className="report-inspection-grid">{pictures.map((picture, index) => {
    const url = pictureUrls[index]
    const review = String(picture.requires_human_review).toLowerCase() === 'true'
    const confidence = picture.confidence_grade ? `${picture.confidence_grade}${picture.confidence_percent ? ` · ${picture.confidence_percent}%` : ''}` : 'UNRATED'
    return <button
      type="button"
      className={`report-inspection-card${selectedIndex === index ? ' selected' : ''}`}
      key={`${picture.element_id || picture.object_id || 'picture'}-${index}`}
      onClick={() => url && onSelect(index)}
      disabled={!url}
    >
      <div className="report-inspection-thumb">
        {url ? <img src={url} alt={`${picture.slide != null ? 'Slide' : 'Workbook'} picture ${picture.object_id || index + 1}`} /> : <span>{picture.status === 'not_analyzed' && !picture.image_key ? 'No image shown' : 'Picture unavailable'}</span>}
      </div>
      <div className="report-inspection-body">
        <div className="report-inspection-title"><b>{picture.object_id || `Picture ${index + 1}`}</b><em>{picture.status === 'not_analyzed' ? 'NOT DESCRIBED' : confidence}{review ? ' · REVIEW' : ''}</em></div>
        {picture.status === 'not_analyzed' && <p><strong>Not described</strong>{picture.reason || 'no reason recorded'}</p>}
        {picture.visual_summary && <p><strong>Vision summary</strong>{picture.visual_summary}</p>}
        {picture.relationship_to_covered_cells && <p><strong>Relation to cells</strong>{picture.relationship_to_covered_cells}</p>}
        {picture.slide != null && <p><strong>Author alt text</strong>{picture.alt_text
          ? `${picture.alt_text}${picture.alt_text_is_filename ? ' (a file name)' : ''} — ${picture.alt_text_assessment || 'not assessed'}${picture.alt_text_note ? `: ${picture.alt_text_note}` : ''}`
          : 'none'}</p>}
        {picture.visible_text && picture.visible_text.length > 0 && <p><strong>Visible text</strong>{picture.visible_text.join(' · ')}</p>}
        {picture.image_note && <p><strong>Image</strong>{picture.image_note}</p>}
        {picture.slide != null ? <dl>
          <dt>Slide</dt><dd>{picture.slide}{picture.shared_with_slides && picture.shared_with_slides.length ? ` (also on ${picture.shared_with_slides.join(', ')}; described once)` : ''}</dd>
          <dt>Position</dt><dd>{picture.position || '—'}{picture.visible_share != null ? ` · ${Math.round(picture.visible_share * 100)}% visible` : ''}</dd>
          <dt>Kind</dt><dd>{picture.classification || '—'}</dd>
          <dt>Element</dt><dd>{picture.element_id || '—'}</dd>
        </dl> : <dl>
          <dt>Sheet</dt><dd>{picture.sheet_name || '—'}</dd>
          <dt>Cells</dt><dd>{picture.grid_span || '—'}</dd>
          <dt>Kind</dt><dd>{picture.object_kind || '—'}{picture.classification ? ` · ${picture.classification}` : ''}</dd>
          <dt>Element</dt><dd>{picture.element_id || '—'}</dd>
        </dl>}
      </div>
    </button>
  })}</div>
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

function PageReader({ manifest, page, pageIndex, setPageIndex, imageUrl, enhancedImageUrl, pictureUrls, inspectionUrls, selectedInspectionIndex, setSelectedInspectionIndex, imageTab, setImageTab, xml, spineTab, setSpineTab, pageSpecialists, onIndex }) {
  const [outputIndex, setOutputIndex] = useState(-1)
  const [selectedPicture, setSelectedPicture] = useState(0)
  const prices = useModelPrices()
  useEffect(() => { setOutputIndex(-1); setSelectedPicture(0) }, [page.page_number])
  const pictures = page.workbook_pictures || []
  const hasPictures = pictures.length > 0
  // A workbook page has no page image, so its pictures are what the image pane should open on.
  const activeTab = imageTab === 'original' && !imageUrl && hasPictures ? 'pictures' : imageTab
  const pictureNote = hasPictures ? `${pictures.length} picture${pictures.length === 1 ? '' : 's'} ${page.processing_mode === 'native_pptx' ? 'described from the original image bytes' : 'analyzed by Vision'}` : ''
  const inspections = page.inspections || []
  const selectedInspection = selectedInspectionIndex == null ? null : inspections[selectedInspectionIndex]
  const selectedInspectionUrl = selectedInspectionIndex == null ? '' : inspectionUrls[selectedInspectionIndex]
  const tabs = [['rendered', 'Rendered Spine'], ...(hasPictures ? [['pictures', `Pictures (${pictures.length})`]] : []), ['inspections', `Inspections (${inspections.length})`], ['xml', 'Raw XML'], ['results', 'Specialists'], ['audit', 'Audit']]
  const selectInspection = index => {
    setSelectedInspectionIndex(index)
    setImageTab('inspection')
  }
  const selectPicture = index => {
    setSelectedPicture(index)
    setImageTab('pictures')
  }
  const hasBeforeAfter = Boolean(imageUrl && enhancedImageUrl)
  const imageTabs = [
    ['original', 'Original'],
    ...(hasPictures ? [['pictures', `Pictures (${pictures.length})`]] : []),
    ...(enhancedImageUrl ? [['enhanced', 'Enhanced']] : []),
    ...(hasBeforeAfter ? [['compare', 'Before / after']] : []),
    ...(selectedInspectionUrl ? [['inspection', 'Inspection']] : []),
  ]

  return <>
    <div className="report-page-nav"><button onClick={onIndex}>⌂ Index</button><button disabled={pageIndex === 0} onClick={() => setPageIndex(pageIndex - 1)}>◀ Previous</button><b>Page {page.page_number} of {manifest.pages.length}</b><button disabled={pageIndex >= manifest.pages.length - 1} onClick={() => setPageIndex(pageIndex + 1)}>Next ▶</button></div>
    <div className="report-page-context">Spine: <code>{page.spine_key}</code> · {pageSpecialists.length} specialists · Keyboard ← → navigates pages</div>
    <div className="report-reader-grid">
      <div className="card report-image-pane">
        <div className="report-pane-head">🖼 Analysis Image <span>{imageTab === 'compare' ? 'original and enhanced evidence' : imageTab === 'inspection' && selectedInspection ? selectedInspection.region_id : page.processing_mode === 'native_pdf' ? 'deterministic PDF preview; Vision not invoked' : pictureNote && ['native_xlsx', 'native_pptx'].includes(page.processing_mode) ? `native ${page.processing_mode === 'native_pptx' ? 'PPTX' : 'XLSX'} extraction; ${pictureNote}` : ['native_docx', 'native_xlsx', 'native_pptx'].includes(page.processing_mode) ? `native ${{ native_xlsx: 'XLSX', native_pptx: 'PPTX' }[page.processing_mode] || 'DOCX'} extraction; Vision image not required` : 'durable report copy'}</span></div>
        {imageTabs.length > 1 && <div className="report-spine-tabs">
          {imageTabs.map(([id, label]) => <button key={id} className={activeTab === id ? 'active' : ''} onClick={() => setImageTab(id)}>{label}</button>)}
        </div>}
        <div className="report-image-canvas">
          {imageTab === 'compare' && hasBeforeAfter
            ? <div className="report-image-compare">
                <figure><figcaption>Before · original</figcaption><img src={imageUrl} alt={`Original page ${page.page_number}`} /></figure>
                <figure><figcaption>After · enhanced</figcaption><img src={enhancedImageUrl} alt={`Enhanced page ${page.page_number}`} /></figure>
              </div>
            : activeTab === 'pictures' && hasPictures
            ? (pictureUrls[selectedPicture]
              ? <img src={pictureUrls[selectedPicture]} alt={`Workbook picture ${pictures[selectedPicture]?.object_id || selectedPicture + 1}`} />
              : <span>Picture unavailable</span>)
            : imageTab === 'inspection' && selectedInspectionUrl
            ? <img src={selectedInspectionUrl} alt={`Inspected crop ${selectedInspection?.region_id || ''}`} />
            : imageTab === 'enhanced' && enhancedImageUrl
              ? <img src={enhancedImageUrl} alt={`Enhanced page ${page.page_number}`} />
              : imageUrl
                ? <img src={imageUrl} alt={`Original page ${page.page_number}`} />
                : ['native_docx', 'native_xlsx', 'native_pptx'].includes(page.processing_mode)
                  ? <span>Native {{ native_xlsx: 'XLSX', native_pptx: 'PPTX' }[page.processing_mode] || 'DOCX'} extraction was sufficient for this page. No page image was created{hasPictures ? `; ${pictureNote} (see the Pictures tab)` : ' and no Vision call was needed'}.</span>
                  : page.processing_mode === 'native_pdf'
                    ? <span>Native PDF preview is unavailable for this older analysis. Re-run the document to retain its deterministic page preview.</span>
                    : <span>Loading image...</span>}
        </div>
      </div>
      <div className="card report-spine-pane"><div className="report-pane-head">🌳 Correlated Page Spine <span>schema v2.0</span></div><div className="report-spine-tabs">{tabs.map(([id, label]) => <button key={id} className={spineTab === id ? 'active' : ''} onClick={() => setSpineTab(id)}>{label}</button>)}</div>
        {spineTab === 'rendered' && <div className="report-spine-scroll"><div className="report-callout"><b>Page {page.page_number} synthesis</b><br />{page.summary}</div><div className="report-tree">{(page.elements || []).map((element, index) => <div className="report-tree-node" key={element.id || index} style={{ marginLeft: Math.min(element.depth || 0, 5) * 16 }}><span>{element.tag || 'P'}</span>{element.text}<small>{element.id}</small>{elementBadges(element) && <em className="report-muted"> {elementBadges(element)}</em>}</div>)}</div></div>}
        {spineTab === 'pictures' && <div className="report-spine-scroll"><PictureCards pictures={pictures} pictureUrls={pictureUrls} selectedIndex={selectedPicture} onSelect={selectPicture} /></div>}
        {spineTab === 'inspections' && <div className="report-spine-scroll"><InspectionCards inspections={inspections} inspectionUrls={inspectionUrls} selectedIndex={selectedInspectionIndex} onSelect={selectInspection} /></div>}
        {spineTab === 'xml' && <XmlPane xml={xml} />}
        {spineTab === 'results' && <div className="report-spine-scroll">{pageSpecialists.map((specialist, index) => <div className="report-result" key={`${specialist.name}-${index}`}><b>{specialist.name}</b><em>✓ COMPLETE</em>{specialist.output_key ? <button className="report-view-xml" onClick={() => setOutputIndex(index)}>View XML</button> : <small>{specialist.output_status === 'no_uri' ? 'No separate output file; its result is part of the page spine (see Raw XML)' : specialist.output_status ? `Output not retained (${specialist.output_status})` : 'Output was not copied into this older report'}</small>}{(specialist.s3_uri || specialist.output_status !== 'no_uri') && <small>{specialist.s3_uri || 'Artifact retained'}</small>}</div>)}{outputIndex >= 0 && pageSpecialists[outputIndex] && <SpecialistOutputModal reportId={manifest.report_id} pageNumber={page.page_number} index={outputIndex} specialist={pageSpecialists[outputIndex]} onClose={() => setOutputIndex(-1)} />}</div>}
        {spineTab === 'audit' && <div className="report-spine-scroll">{(page.audit || []).length > 0 && <div className="report-callout" title={costNote(pageCost(page, prices))}><b>Page {page.page_number} LLM Cost</b>: {formatCost(pageCost(page, prices))} <small className="report-muted">estimated from recorded tokens and list prices; steps that call no model are $0.00</small></div>}{(page.audit || []).length ? page.audit.map((record, index) => {
          const attempts = record.attempts || []
          const retried = attempts.length > 1
          const recordCost = auditCost(record, prices)
          return <div className="report-result" key={`${record.specialist}-${index}`}>
            <b>{record.specialist}</b>
            <em className={record.status === 'FAILED' ? 'failed' : ''}>{record.status}{retried ? ` after ${attempts.length} attempts` : ''}</em>
            <small title={costNote(recordCost)}>LLM Cost {formatCost(recordCost)}</small>
            {retried
              ? attempts.map((attempt, number) => <small className={attempt.status === 'FAILED' ? 'attempt failed' : 'attempt'} key={number}>Attempt {number + 1}: {attempt.status} · {formatDate(attempt.started_at)} → {formatDate(attempt.completed_at)} · {duration(attempt.started_at, attempt.completed_at)}{attempt.error ? ` · ${attempt.error}` : ''}</small>)
              : <small>{formatDate(record.started_at)} → {formatDate(record.completed_at)} · {duration(record.started_at, record.completed_at)}{record.error ? ` · ${record.error}` : ''}</small>}
          </div>
        }) : <p className="report-muted">No page timing records available.</p>}</div>}
      </div>
    </div>
  </>
}

const KIND_LABELS = {
  native: 'Python (no model)',
  model: 'Model specialists',
  assembly: 'Report assembly',
  vision: 'Vision (Bedrock)',
  storage: 'Storage',
  other: 'Other',
}

function formatSeconds(value) {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—'
  if (value < 60) return `${value.toFixed(1)} s`
  const total = Math.round(value)
  return `${Math.floor(total / 60)} m ${String(total % 60).padStart(2, '0')} s`
}

const formatCount = value => (typeof value === 'number' && Number.isFinite(value) ? value.toLocaleString() : '—')

const plural = (count, singular, pluralForm = `${singular}s`) => `${count} ${count === 1 ? singular : pluralForm}`

function executionSummary(manifest) {
  const summary = manifest?.execution_summary
  if (!summary || !Number.isFinite(summary.processor_invocations) || !Number.isFinite(summary.native_page_evidence_records) || !Number.isFinite(summary.orchestration_records)) return null
  return summary
}

function executionHeadline(manifest) {
  const summary = executionSummary(manifest)
  if (!summary) return plural(manifest.invocation_count ?? 0, 'tracked invocation')
  return [
    plural(summary.processor_invocations, 'processor invocation'),
    plural(summary.native_page_evidence_records, 'native page-evidence record'),
    plural(summary.orchestration_records, 'orchestration record'),
  ].join(' · ')
}

function pageExecution(summary, pageNumber) {
  return (summary?.pages || []).find(entry => String(entry.page_number) === String(pageNumber)) || null
}

function pageExecutionText(summary, page) {
  const execution = pageExecution(summary, page.page_number)
  if (!execution) return plural(page.specialists?.length || 0, 'specialist')
  return [
    plural(execution.processor_invocations || 0, 'processor invocation'),
    ...(execution.native_page_evidence_records ? [plural(execution.native_page_evidence_records, 'native page-evidence record')] : []),
  ].join(' · ')
}

function ProfileTiles({ tiles }) {
  return <div className="report-profile-tiles">{tiles.map(([label, value]) => <div key={label}><label>{label}</label><b>{value}</b></div>)}</div>
}

// How the run's time split across its steps, from the job records the steps wrote themselves.
function RunTimeline({ run, prices }) {
  const steps = run?.steps || []
  if (!steps.length) return null
  const stepCosts = steps.map(step => costFor(step.usage, prices))
  const specialistCost = sumCosts(stepCosts)
  const wall = run.wall_seconds
  const scale = typeof wall === 'number' && wall > 0 ? wall : null
  const tiles = [['Active time', formatSeconds(wall)], ...(run.idle_seconds > 0 ? [['Idle time left out', formatSeconds(run.idle_seconds)]] : []), ...Object.entries(run.seconds_by_kind || {}).map(([kind, seconds]) => [KIND_LABELS[kind] || kind, formatSeconds(seconds)]), ['Between steps', formatSeconds(run.between_steps_seconds)]]
  const model = run.model_totals || {}
  if (model.calls) {
    const floor = model.tokens_incomplete ? ' or more' : ''
    tiles.push(['Specialist model calls', formatCount(model.calls)], [`Tokens in${floor}`, formatCount(model.input_tokens)], [`Tokens out${floor}`, formatCount(model.output_tokens)])
  }
  tiles.push(['Specialist LLM Cost', formatCost(specialistCost)])
  return <div className="card report-audit-card">
    <h3>Run timeline</h3>
    <ProfileTiles tiles={tiles} />
    <p className="report-muted">Each step as its own job record shows it; steps can overlap. Kinds are assigned by step name. “Between steps” is wall time outside every recorded step: the orchestrating agent ran then, and its model calls and tokens are not itemized here.</p>
    <div className="report-table-scroll" tabIndex="0" role="region" aria-label="Run timeline detail table">
      <table className="report-profile-table">
        <thead><tr><th>Step</th><th>Kind</th><th>Start</th><th>Time</th><th>Calls</th><th>In</th><th>Out</th><th>LLM Cost</th><th /></tr></thead>
        <tbody>{steps.map((step, index) => {
        const left = scale ? Math.min(Math.max((step.offset_seconds || 0) / scale * 100, 0), 100) : 0
        const width = scale ? Math.min(Math.max((step.seconds || 0) / scale * 100, 0.8), 100 - left) : 0
        const kind = KIND_LABELS[step.kind] ? step.kind : 'other'
        return <tr key={`${step.specialist}-${index}`}>
          <td>{step.specialist}{step.attempts > 1 ? ` (${step.attempts} attempts)` : ''}</td>
          <td>{KIND_LABELS[kind]}</td>
          <td>+{formatSeconds(step.offset_seconds)}</td>
          <td>{formatSeconds(step.seconds)}</td>
          <td>{step.usage?.calls ? formatCount(step.usage.calls) : '—'}</td>
          <td>{step.usage?.calls ? formatCount(step.usage.input_tokens) : '—'}</td>
          <td>{step.usage?.calls ? formatCount(step.usage.output_tokens) : '—'}</td>
          <CostCell cost={stepCosts[index]} />
          <td className="report-profile-bar"><div><i className={kind} style={{ left: `${left}%`, width: `${width}%` }} /></div></td>
        </tr>
        })}</tbody>
      </table>
    </div>
  </div>
}

// What the workbook step read natively, what it sent to Vision, and what each call took and cost.
function WorkbookProfile({ page }) {
  const profile = page.processing_profile
  const native = profile.native || {}
  const vision = profile.vision || {}
  const totals = vision.totals || {}
  const byKind = profile.seconds_by_kind || {}
  const tiles = [
    ['Total', formatSeconds(profile.total_seconds)],
    ['Python', formatSeconds(byKind.native)],
    ['Vision', formatSeconds(byKind.vision)],
    ['Calls', formatCount(totals.calls)],
    ['Tokens in', formatCount(totals.input_tokens)],
    ['Tokens out', formatCount(totals.output_tokens)],
  ]
  return <div className="card report-audit-card">
    <h3>{profile.specialist === 'pptx_processor' ? `PowerPoint processing · whole deck (shown with page ${page.page_number})` : `Workbook processing · page ${page.page_number}`}</h3>
    <ProfileTiles tiles={tiles} />
    <p className="report-muted">
      Model {vision.model_id || '—'} · configuration release {profile.config_release || '—'} · {totals.calls_complete ?? 0} of {totals.calls ?? 0} Vision calls completed · longest call {formatSeconds(totals.call_seconds_longest)}
      {totals.tokens_complete === false ? ' · a call returned no usage, so the token totals are a floor' : ''}. Total excludes the final writes of the analysis files.
    </p>
    <h3>Read natively (Python, no model)</h3>
    <dl>{Object.entries(native).map(([key, value]) => <React.Fragment key={key}><dt>{key.replace(/_/g, ' ')}</dt><dd>{formatCount(value)}</dd></React.Fragment>)}</dl>
    <h3>Phases</h3>
    <table className="report-profile-table">
      <thead><tr><th>Phase</th><th>Kind</th><th>Time</th></tr></thead>
      <tbody>{(profile.phases || []).map((phase, index) => <tr key={`${phase.name}-${index}`}><td>{phase.name}</td><td>{KIND_LABELS[phase.kind] || phase.kind}</td><td>{formatSeconds(phase.seconds)}</td></tr>)}</tbody>
    </table>
    <h3>Vision calls</h3>
    <table className="report-profile-table">
      <thead><tr><th>Picture</th><th>{profile.specialist === 'pptx_processor' ? 'Slide' : 'Sheet'}</th><th>Status</th><th>Time</th><th>In</th><th>Out</th></tr></thead>
      <tbody>{(vision.calls || []).map((call, index) => <tr key={`${call.object_id}-${index}`}><td>{call.object_id}</td><td>{call.sheet_name}</td><td>{call.status}</td><td>{formatSeconds(call.seconds)}</td><td>{formatCount(call.input_tokens)}</td><td>{formatCount(call.output_tokens)}</td></tr>)}</tbody>
    </table>
  </div>
}

// The orchestrating agent's own timeline, rebuilt by the server from the agent's trace: each model
// turn with the tokens Bedrock reported, each tool call, and the specialist step that ran inside it.
const AGENT_TRACE_RETRY_MS = 15000
const AGENT_TRACE_MAX_RETRIES = 6

function Spinner() {
  return <span className="report-spinner" role="status" aria-label="Working" />
}

// Shown while the agent's trace is still arriving (it can lag the run by a minute or two): the
// card re-checks on its own a few times, then offers a button.
function RecheckNote({ tries, onCheck }) {
  return tries < AGENT_TRACE_MAX_RETRIES
    ? <p className="report-muted report-waiting"><Spinner /> Checking again in {AGENT_TRACE_RETRY_MS / 1000} seconds (re-check {tries + 1} of {AGENT_TRACE_MAX_RETRIES}).</p>
    : <p className="report-muted"><button type="button" onClick={onCheck}>Check again</button></p>
}

function useAgentTrace(manifest) {
  const [trace, setTrace] = useState(null)
  const [error, setError] = useState('')
  const [tries, setTries] = useState(0)   // automatic re-checks so far
  const [nonce, setNonce] = useState(0)   // bumped by the Check again button
  const checkAgain = () => { setError(''); setTries(0); setNonce(value => value + 1) }

  useEffect(() => { setTrace(null); setError(''); setTries(0) }, [manifest.report_id])

  useEffect(() => {
    let cancelled = false
    let timer = null
    fetch(`/api/reports/${encodeURIComponent(manifest.report_id)}/agent-trace`)
      .then(async response => {
        if (!response.ok) throw new Error((await response.json().catch(() => ({}))).error || `HTTP ${response.status}`)
        return response.json()
      })
      .then(body => {
        if (cancelled) return
        setTrace(body)
        setError('')
        // A trace that is not there yet, or not all there, is checked again after a pause.
        if ((body.available === false || body.complete === false) && tries < AGENT_TRACE_MAX_RETRIES) {
          timer = setTimeout(() => { if (!cancelled) setTries(value => value + 1) }, AGENT_TRACE_RETRY_MS)
        }
      })
      .catch(e => { if (!cancelled) setError(e.message) })
    return () => { cancelled = true; if (timer) clearTimeout(timer) }
  }, [manifest.report_id, tries, nonce])
  return { trace, error, tries, checkAgain }
}

// The run on one clock: a lane per page so parallel work is side by side, the phases above, the
// agent's own turns, and the idle wait between messages marked instead of counted.
function TimelineCard({ manifest, trace }) {
  const prices = useModelPrices()
  const model = useMemo(() => buildTimeline({ manifest, trace, prices }), [manifest, trace, prices])
  if (!model.available) return <div className="card report-audit-card"><h3>Timeline</h3><p className="report-muted">{model.reason}</p></div>
  const s = model.summary
  const tiles = [
    ['Elapsed (first step to last)', formatClock(s.elapsed_seconds)],
    ['Active time', formatClock(s.active_seconds)],
    ['Idle time left out', formatClock(s.idle_seconds)],
    ['Specialist work', `${formatClock(s.work_seconds)}${s.speedup > 1 ? ` (×${s.speedup} parallel)` : ''}`],
    ['Most steps at once', String(s.peak_parallel)],
  ]
  return <div className="card report-audit-card">
    <h3>Timeline</h3>
    <ProfileTiles tiles={tiles} />
    <div className="tlv-scroll" tabIndex="0" role="region" aria-label="Timeline; scroll horizontally to inspect the full clock">
      <div className="tlv tlv-canvas">
        <div className="tlv-lane tlv-phases"><span className="tlv-label">Phases</span><div className="tlv-track">{model.phases.map(phase => <i key={phase.name} title={`${phase.name}: ${phase.steps} step${phase.steps === 1 ? '' : 's'}, ${formatClock(phase.seconds)}`} style={{ left: `${phase.x0}%`, width: `${Math.max(phase.x1 - phase.x0, 0.8)}%` }}>{phase.name}</i>)}</div></div>
        {model.lanes.map(lane => <div className="tlv-lane" key={lane.key}>
          <span className="tlv-label">{lane.label}</span>
          <div className="tlv-track" style={{ height: lane.rows * 14 + 2 }}>
            {model.idle.map((gap, index) => <b key={index} className="tlv-idle" title={`${formatClock(gap.seconds)} idle, not counted`} style={{ left: `${gap.percent}%` }} />)}
            {lane.items.map((item, index) => <i key={index} className={item.kind === 'turn' ? 'turn' : item.native ? 'native' : 'model'} title={item.tooltip} style={{ left: `${item.x0}%`, width: `${item.x1 - item.x0}%`, top: 2 + item.row * 14 }} />)}
          </div>
        </div>)}
        <div className="tlv-lane tlv-axis"><span className="tlv-label" /><div className="tlv-track">{model.ticks.map(tick => <span key={tick.percent} style={{ left: `${tick.percent}%` }}>{tick.label}</span>)}</div></div>
      </div>
    </div>
    <p className="tlv-scroll-hint">↔ Scroll horizontally to inspect the full clock.</p>
    <p className="report-muted">
      One clock from the first step. Each row is a page, so bars side by side ran at the same time. Hover a bar for its time, model calls, tokens and LLM Cost.
      {s.idle_seconds > 0 ? ` The dashed line marks idle time when nothing was running, such as waiting for a later message; ${formatClock(s.idle_seconds)} is left out of the clock.` : ''}
      {!s.has_agent ? ' The agent’s own model turns are not shown until its trace has loaded.' : ''}
    </p>
  </div>
}

function AgentTimeline({ manifest, traceState }) {
  const { trace, error, tries, checkAgain } = traceState
  const prices = useModelPrices()

  if (error) return <div className="card report-audit-card"><h3>Agent timeline</h3><p className="report-muted">Could not load the agent timeline: {error}</p><p className="report-muted"><button type="button" onClick={checkAgain}>Check again</button></p></div>
  if (!trace) return <div className="card report-audit-card"><h3>Agent timeline</h3><p className="report-muted report-waiting"><Spinner /> Reading the agent’s trace. This can take about 10 seconds the first time; the result is saved, so opening it again is instant.</p></div>
  if (trace.available === false) return <div className="card report-audit-card"><h3>Agent timeline</h3><p className="report-muted">{trace.reason || 'The agent timeline is not available for this job.'}</p><RecheckNote tries={tries} onCheck={checkAgain} /></div>

  const totals = trace.totals || {}
  const scale = totals.agent_seconds > 0 ? totals.agent_seconds : null
  const specialists = manifest.run_profile?.model_totals || {}
  const steps = manifest.run_profile?.steps || []
  // The k-th call of a specialist's tool is the k-th step of that specialist (a document with
  // several pages calls the same tool once per page).
  const seen = {}
  const stepFor = event => {
    if (event.type !== 'tool') return null
    const index = seen[event.specialist] || 0
    seen[event.specialist] = index + 1
    return steps.filter(step => step.specialist === event.specialist)[index] || null
  }
  // The agent's own turns, priced at the trace's model. A turn with no tokens costs nothing; a
  // trace whose model has no price is reported as unpriced rather than counted as free.
  const agentPrice = prices ? priceFor(trace.model_id, prices) : null
  const turnCost = event => {
    if (event.type !== 'model') return null
    if (!event.input_tokens && !event.output_tokens) return costOfUsage(null, {})
    if (!prices) return null
    return agentPrice
      ? { usd: costOf(event.input_tokens, event.output_tokens, agentPrice), unpriced_models: [], approximate: false, tokens_incomplete: false }
      : { usd: 0, unpriced_models: [trace.model_id || 'unknown model'], approximate: false, tokens_incomplete: false }
  }
  const turnCosts = (trace.events || []).filter(event => event.type === 'model').map(turnCost)
  const agentCost = sumCosts(turnCosts)
  const specialistCost = sumCosts(steps.map(step => costFor(step.usage, prices)))
  const documentCost = sumCosts([agentCost, specialistCost])
  const tiles = [
    ['Agent time', formatSeconds(totals.agent_seconds)],
    ['Model turns', formatCount(totals.model_calls)],
    ['Tokens in', formatCount(totals.input_tokens)],
    ['Tokens out', formatCount(totals.output_tokens)],
    ['Agent LLM Cost', formatCost(agentCost)],
    ['Model time', formatSeconds(totals.model_seconds)],
    ['Tool time', formatSeconds(totals.tool_seconds)],
    ['Other', formatSeconds(totals.other_seconds)],
  ]
  const wholeRun = [
    ['Model calls, whole run', formatCount((totals.model_calls || 0) + (specialists.calls || 0))],
    [`Tokens in, whole run${specialists.tokens_incomplete ? ' (or more)' : ''}`, formatCount((totals.input_tokens || 0) + (specialists.input_tokens || 0))],
    [`Tokens out, whole run${specialists.tokens_incomplete ? ' (or more)' : ''}`, formatCount((totals.output_tokens || 0) + (specialists.output_tokens || 0))],
    ['LLM Cost, whole document', formatCost(documentCost)],
  ]
  return <div className="card report-audit-card">
    <h3>Agent timeline</h3>
    <ProfileTiles tiles={tiles} />
    <ProfileTiles tiles={wholeRun} />
    <p className="report-muted">
      The orchestrating agent ({trace.model_id || 'model'}) rebuilt from its own trace: each model turn with the tokens Bedrock reported, and each tool call with the specialist step that ran inside it. Whole run adds the specialists’ own model calls.
      {trace.complete ? '' : ' This trace may still be arriving, so later turns could be missing.'}
      {trace.unverified ? ' One message’s own agent record did not report its token total, so its model calls could not be cross-checked against it.' : ''}
    </p>
    <p className="report-muted">
      LLM Cost is an estimate: recorded tokens times list price per million tokens, per model. A step that calls no model is $0.00. A “+” means a model had no price or a call returned no usage, so the figure is a floor. Cache and discount pricing are not modelled.
    </p>
    {!trace.complete && <RecheckNote tries={tries} onCheck={checkAgain} />}
    <div className="report-table-scroll" tabIndex="0" role="region" aria-label="Agent timeline detail table">
      <table className="report-profile-table">
        <thead><tr><th>Step</th><th>What</th><th>Start</th><th>Time</th><th>In</th><th>Out</th><th>LLM Cost</th><th>Inside the tool</th><th /></tr></thead>
        <tbody>{(trace.events || []).map((event, index) => {
        const left = scale ? Math.min(Math.max(event.offset_seconds / scale * 100, 0), 100) : 0
        const width = scale ? Math.min(Math.max(event.seconds / scale * 100, 0.8), 100 - left) : 0
        const step = stepFor(event)
        // A model turn is priced from its own tokens; a tool call from the specialist step inside it.
        const eventCost = event.type === 'model' ? turnCost(event) : costFor(step?.usage, prices)
        return <tr key={`${event.type}-${index}`}>
          <td>{event.type === 'model' ? 'Model turn' : 'Tool call'}</td>
          <td>{event.type === 'model' ? event.name : (event.specialist || event.name)}</td>
          <td>+{formatSeconds(event.offset_seconds)}</td>
          <td>{formatSeconds(event.seconds)}</td>
          <td>{event.type === 'model' ? formatCount(event.input_tokens) : '—'}</td>
          <td>{event.type === 'model' ? formatCount(event.output_tokens) : '—'}</td>
          <CostCell cost={eventCost} />
          <td>{step ? `${formatSeconds(step.seconds)} in the step${step.usage?.calls ? ` · ${formatCount(step.usage.calls)} model calls · ${formatCount(step.usage.input_tokens)} in` : ''}` : '—'}</td>
          <td className="report-profile-bar"><div><i className={event.type} style={{ left: `${left}%`, width: `${width}%` }} /></div></td>
        </tr>
        })}</tbody>
      </table>
    </div>
  </div>
}

function RunProfile({ manifest }) {
  const prices = useModelPrices()
  const workbook = (manifest.pages || []).filter(page => page.processing_profile && Object.keys(page.processing_profile).length)
  if (!(manifest.run_profile?.steps || []).length && !workbook.length) {
    return <div className="card report-audit-card"><h3>Run profile</h3><p className="report-muted">This report was built before run profiling existed, so it has no timeline.</p></div>
  }
  return <>
    <RunTimeline run={manifest.run_profile} prices={prices} />
    {workbook.map(page => <WorkbookProfile key={page.page_number} page={page} />)}
  </>
}

function ToolScope({ scope }) {
  if (!scope || scope.version !== 1 || !Array.isArray(scope.effective_targets) || !scope.effective_targets.length) return null
  const requested = Array.isArray(scope.requested_targets) ? scope.requested_targets : []
  const unavailable = Array.isArray(scope.unavailable_requested_targets) ? scope.unavailable_requested_targets : []
  const restricted = scope.requested_mode === 'restricted'
  return <div className="card report-audit-card"><h3>Tool availability</h3><p className="report-muted">What the runtime could call for this run, not tools it necessarily used.</p><dl><dt>Operator selection</dt><dd>{restricted ? 'Restricted selection' : 'All deployed tools'}</dd>{restricted && requested.length > 0 && <><dt>Requested targets</dt><dd><div className="report-chips">{requested.map(name => <i key={name}>{name}</i>)}</div></dd></>}<dt>Runtime available</dt><dd><div className="report-chips">{scope.effective_targets.map(name => <i key={name}>{name}</i>)}</div></dd>{unavailable.length > 0 && <><dt>Requested but unavailable</dt><dd><div className="report-chips">{unavailable.map(name => <i key={name}>{name}</i>)}</div></dd></>}<dt>Configuration release</dt><dd>{scope.config_release || '—'}</dd><dt>Audit schema</dt><dd>v{scope.version}</dd></dl></div>
}

function AuditTrail({ manifest, documentSpine, openPage }) {
  const prices = useModelPrices()
  const traceState = useAgentTrace(manifest)
  const execution = executionSummary(manifest)
  // Each recorded step counted once, however many pages list it. What no page lists (document-level
  // work such as intake, the report build or a deck-wide vision pass) is the run's total minus that.
  const seenAudit = new Set()
  const pageOnly = (manifest.pages || []).map(page => (page.audit || []).filter(record => {
    const key = auditKey(record)
    if (seenAudit.has(key)) return false
    seenAudit.add(key)
    return true
  }))
  const pagedTotal = sumCosts(pageOnly.flat().map(record => auditCost(record, prices)))
  const runTotal = sumCosts((manifest.run_profile?.steps || []).map(step => costFor(step.usage, prices)))
  const unpaged = pagedTotal && runTotal && (manifest.run_profile?.steps || []).length
    ? { ...runTotal, usd: Math.max(runTotal.usd - pagedTotal.usd, 0) }
    : null
  return <div className="report-audit-grid"><div><div className="card report-audit-card"><h3>Overall execution</h3><div className="report-audit-stats"><Metric label={execution ? 'Processor invocations' : 'Tracked invocations'} value={execution?.processor_invocations ?? manifest.invocation_count} />{execution && <><Metric label="Native page evidence" value={execution.native_page_evidence_records} /><Metric label="Orchestration records" value={execution.orchestration_records} /></>}<Metric label="Complete" value={manifest.complete_count} /><Metric label="Failed" value={manifest.failed_count} /><Metric label="Retried" value={manifest.retried_count} /><Metric label="Page Spines" value={manifest.page_count} /></div>{execution && <p className="report-muted">Processor invocations exclude native per-page evidence and the orchestration tracking row.</p>}</div><TimelineCard manifest={manifest} trace={traceState.trace} /><AgentTimeline manifest={manifest} traceState={traceState} /><ToolScope scope={manifest.tool_scope} /><RunProfile manifest={manifest} /><div className="card report-audit-card"><h3>Per-page breakdown</h3>{(manifest.pages || []).map((page, index) => <div className="report-audit-row" key={page.page_number}><b>P{page.page_number}</b><span>{pageExecutionText(execution, page)} · {page.elements?.length || 0} elements · canonical page spine retained · <span title={costNote(pageCost(page, prices))}>LLM Cost {formatCost(pageCost(page, prices))}</span></span><button onClick={() => openPage(index)}>View →</button></div>)}{unpaged && <div className="report-audit-row"><b>Doc</b><span title={costNote(unpaged)}>{execution?.document_processor_invocations ? `${plural(execution.document_processor_invocations, 'document-level processor invocation')} · ` : ''}Not tied to a page (intake, report build, deck-wide steps) · LLM Cost {formatCost(unpaged)}</span></div>}</div><div className="card report-audit-card"><h3>Document-wide correlated index</h3><pre className="report-code compact">{documentSpine}</pre></div></div><aside><div className="card report-audit-card"><h3>Run identity</h3><dl><dt>User</dt><dd>{manifest.user_name}</dd><dt>Session</dt><dd>{manifest.session_id}</dd><dt>Job</dt><dd>{manifest.job_id || manifest.report_id}</dd><dt>Document</dt><dd>{manifest.doc_id || '—'}</dd><dt>Generated</dt><dd>{formatDate(manifest.created_at)}</dd></dl></div><div className="card report-audit-card"><h3>Source</h3><p className="report-muted">{manifest.source_document_path}</p><h3>Specialists</h3><div className="report-chips">{(manifest.specialists || []).map(name => <i key={name}>{name}</i>)}</div></div></aside></div>
}
