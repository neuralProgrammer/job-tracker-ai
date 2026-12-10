import { useCallback, useEffect, useState } from 'react'
import {
  STATUSES,
  createApplication,
  deleteApplication,
  listApplications,
  updateApplication,
} from './api'
import ApplicationForm from './ApplicationForm'

// job_url is user-supplied text. Rendering it straight into an href would
// allow a `javascript:` URL to run on click, so only http(s) becomes a link
// and anything else is shown as plain text.
export function safeUrl(value) {
  if (!value) return null
  try {
    const parsed = new URL(value)
    return parsed.protocol === 'http:' || parsed.protocol === 'https:' ? parsed.href : null
  } catch {
    return null
  }
}

function formatWhen(isoString) {
  const date = new Date(isoString)
  if (Number.isNaN(date.getTime())) return ''
  return date.toLocaleString(undefined, { dateStyle: 'medium', timeStyle: 'short' })
}

export default function Dashboard() {
  const [applications, setApplications] = useState([])
  const [status, setStatus] = useState('') // '' means no filter
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(null)

  // null = form closed, 'new' = create, otherwise the application being edited.
  const [editing, setEditing] = useState(null)
  // id of the row currently being mutated, so only its own controls disable.
  const [rowBusy, setRowBusy] = useState(null)
  const [flash, setFlash] = useState(null)

  const load = useCallback(async (filterStatus) => {
    setLoading(true)
    setError(null)
    try {
      const rows = await listApplications(filterStatus)
      setApplications(rows)
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : 'Could not load applications.')
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    load(status)
  }, [load, status])

  // Success messages clear themselves so they cannot pile up during a demo.
  useEffect(() => {
    if (!flash) return undefined
    const timer = setTimeout(() => setFlash(null), 4000)
    return () => clearTimeout(timer)
  }, [flash])

  // Every mutation reloads from the server rather than patching local state.
  // The server owns sort order (newest touched first, and PATCH moves a row to
  // the top), so a local edit would have to re-implement that ordering and
  // would drift from the truth.
  async function handleCreate(payload) {
    await createApplication(payload)
    setEditing(null)
    setFlash('Application added.')
    await load(status)
  }

  async function handleEdit(payload) {
    const target = editing
    await updateApplication(target.id, payload)
    setEditing(null)
    setFlash('Application updated.')
    await load(status)
  }

  async function handleStatusChange(application, nextStatus) {
    if (nextStatus === application.status) return
    setRowBusy(application.id)
    setError(null)
    try {
      await updateApplication(application.id, { status: nextStatus })
      setFlash(`Moved ${application.company} to "${nextStatus}".`)
      await load(status)
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : 'Could not change the status.')
    } finally {
      setRowBusy(null)
    }
  }

  async function handleDelete(application) {
    const confirmed = window.confirm(
      `Delete ${application.company} - ${application.role}? This cannot be undone.`
    )
    if (!confirmed) return

    setRowBusy(application.id)
    setError(null)
    try {
      await deleteApplication(application.id)
      setFlash('Application deleted.')
      await load(status)
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : 'Could not delete the application.')
    } finally {
      setRowBusy(null)
    }
  }

  const filters = [{ value: '', label: 'All' }].concat(
    STATUSES.map((value) => ({ value, label: value }))
  )

  return (
    <section>
      <div className="toolbar">
        {filters.map((filter) => (
          <button
            key={filter.value || 'all'}
            type="button"
            className={status === filter.value ? 'chip active' : 'chip'}
            onClick={() => setStatus(filter.value)}
            disabled={loading}
          >
            {filter.label}
          </button>
        ))}

        <span className="toolbar-spacer" />

        {editing === null && (
          <button type="button" onClick={() => setEditing('new')} className="chip primary">
            + Add application
          </button>
        )}

        {loading && <span className="muted small">Loading...</span>}
      </div>

      {flash && <p className="notice flash">{flash}</p>}

      {editing === 'new' && (
        <ApplicationForm
          onSubmit={handleCreate}
          onCancel={() => setEditing(null)}
          submitLabel="Save application"
        />
      )}

      {editing && editing !== 'new' && (
        <ApplicationForm
          /* key forces a remount when a different row is edited: the form
             seeds its state from `initial` once, so without this, switching
             rows would keep the previous row's values. */
          key={editing.id}
          initial={editing}
          onSubmit={handleEdit}
          onCancel={() => setEditing(null)}
          submitLabel="Save changes"
        />
      )}

      {error && (
        <div className="card">
          <p className="error" style={{ marginTop: 0 }}>
            {error}
          </p>
          <button type="button" onClick={() => load(status)}>
            Try again
          </button>
        </div>
      )}

      {!error && loading && applications.length === 0 && (
        <div className="card empty muted">Loading your applications...</div>
      )}

      {!error && !loading && applications.length === 0 && (
        <div className="card empty">
          <p className="muted" style={{ margin: 0 }}>
            {status
              ? `No applications with status "${status}".`
              : 'No applications yet. Add your first one to get started.'}
          </p>
        </div>
      )}

      {!error && applications.length > 0 && (
        <ul className="list">
          {applications.map((application) => (
            <li key={application.id} className="card">
              <ApplicationRow
                application={application}
                busy={rowBusy === application.id}
                onStatusChange={handleStatusChange}
                onEdit={setEditing}
                onDelete={handleDelete}
              />
            </li>
          ))}
        </ul>
      )}
    </section>
  )
}

function ApplicationRow({ application, busy, onStatusChange, onEdit, onDelete }) {
  const link = safeUrl(application.job_url)

  return (
    <div className="row">
      <div className="row-main">
        <h3>{application.company}</h3>
        <p className="meta">
          {application.role}
          {application.location ? ` - ${application.location}` : ''}
        </p>
        <p className="meta">Updated {formatWhen(application.updated_at)}</p>
        {link && (
          <p className="meta">
            <a href={link} target="_blank" rel="noopener noreferrer">
              Job posting
            </a>
          </p>
        )}
        {application.notes && <p className="notes">{application.notes}</p>}
      </div>

      <div className="row-actions">
        <select
          aria-label={`Status for ${application.company}`}
          value={application.status}
          disabled={busy}
          onChange={(event) => onStatusChange(application, event.target.value)}
        >
          {STATUSES.map((value) => (
            <option key={value} value={value}>
              {value}
            </option>
          ))}
        </select>

        <button type="button" className="secondary" disabled={busy} onClick={() => onEdit(application)}>
          Edit
        </button>

        <button
          type="button"
          className="secondary danger"
          disabled={busy}
          onClick={() => onDelete(application)}
        >
          {busy ? '...' : 'Delete'}
        </button>
      </div>
    </div>
  )
}
