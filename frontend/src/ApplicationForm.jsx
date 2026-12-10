import { useState } from 'react'
import { STATUSES } from './api'

const EMPTY = {
  company: '',
  role: '',
  location: '',
  job_url: '',
  notes: '',
  status: 'saved',
}

// ApplicationOut returns null for absent optional fields, but a controlled
// input needs a string. This converts in that direction only.
function toFormState(application) {
  if (!application) return { ...EMPTY }
  return {
    company: application.company || '',
    role: application.role || '',
    location: application.location || '',
    job_url: application.job_url || '',
    notes: application.notes || '',
    status: application.status || 'saved',
  }
}

// Both ApplicationCreate and ApplicationUpdate set additionalProperties:false,
// so sending id, created_at or updated_at back would be rejected with a 422.
// Only the six editable fields are ever sent.
//
// Empty optional fields are sent as null rather than "", which is what lets a
// user clear a field they previously filled in. company, role and status are
// never sent as null: they are NOT NULL columns on the server.
function buildPayload(form) {
  const optional = (value) => {
    const trimmed = value.trim()
    return trimmed === '' ? null : trimmed
  }

  return {
    company: form.company.trim(),
    role: form.role.trim(),
    location: optional(form.location),
    job_url: optional(form.job_url),
    notes: optional(form.notes),
    status: form.status,
  }
}

export default function ApplicationForm({ initial, onSubmit, onCancel, submitLabel }) {
  const [form, setForm] = useState(() => toFormState(initial))
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState(null)

  function update(field, value) {
    setForm((current) => ({ ...current, [field]: value }))
  }

  async function handleSubmit(event) {
    event.preventDefault()
    setError(null)

    if (!form.company.trim() || !form.role.trim()) {
      setError('Company and role are both required.')
      return
    }

    setBusy(true)
    try {
      // The parent reloads the list and unmounts this form on success, so a
      // thrown error is the only thing this component has to handle.
      await onSubmit(buildPayload(form))
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : 'Could not save.')
    } finally {
      // Runs even though the parent may have unmounted us on success; React
      // tolerates a set on an unmounted component as a no-op.
      setBusy(false)
    }
  }

  return (
    <form className="card form" onSubmit={handleSubmit}>
      <div className="form-grid">
        <div>
          <label htmlFor="company">Company *</label>
          <input
            id="company"
            required
            maxLength={200}
            disabled={busy}
            value={form.company}
            onChange={(event) => update('company', event.target.value)}
          />
        </div>

        <div>
          <label htmlFor="role">Role *</label>
          <input
            id="role"
            required
            maxLength={200}
            disabled={busy}
            value={form.role}
            onChange={(event) => update('role', event.target.value)}
          />
        </div>

        <div>
          <label htmlFor="location">Location</label>
          <input
            id="location"
            maxLength={200}
            disabled={busy}
            value={form.location}
            onChange={(event) => update('location', event.target.value)}
          />
        </div>

        <div>
          <label htmlFor="status">Status</label>
          <select
            id="status"
            disabled={busy}
            value={form.status}
            onChange={(event) => update('status', event.target.value)}
          >
            {STATUSES.map((value) => (
              <option key={value} value={value}>
                {value}
              </option>
            ))}
          </select>
        </div>
      </div>

      <label htmlFor="job_url">Job posting URL</label>
      <input
        id="job_url"
        type="url"
        maxLength={2000}
        disabled={busy}
        placeholder="https://example.com/jobs/123"
        value={form.job_url}
        onChange={(event) => update('job_url', event.target.value)}
      />

      <label htmlFor="notes">Notes</label>
      <textarea
        id="notes"
        rows={3}
        maxLength={10000}
        disabled={busy}
        value={form.notes}
        onChange={(event) => update('notes', event.target.value)}
      />

      {error && <p className="error">{error}</p>}

      <div className="form-actions">
        <button type="submit" disabled={busy}>
          {busy ? 'Saving...' : submitLabel}
        </button>
        <button type="button" className="secondary" onClick={onCancel} disabled={busy}>
          Cancel
        </button>
      </div>
    </form>
  )
}
