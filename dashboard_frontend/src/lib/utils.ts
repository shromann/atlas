import { format, formatDistanceToNow } from 'date-fns'

export function fmtPct(v: number | null | undefined, decimals = 1): string {
  if (v == null || Number.isNaN(v)) return '—'
  return (v * 100).toFixed(decimals) + '%'
}

export function fmtNum(v: number | null | undefined, decimals = 2): string {
  if (v == null || Number.isNaN(v)) return '—'
  return v.toFixed(decimals)
}

export function fmtIC(v: number | null | undefined): string {
  if (v == null || Number.isNaN(v)) return '—'
  return v.toFixed(3)
}

export function fmtDate(v: string | null | undefined): string {
  if (!v) return '—'
  try {
    return format(new Date(v), 'MMM dd, yyyy')
  } catch {
    return v
  }
}

export function fmtRel(v: string | null | undefined): string {
  if (!v) return '—'
  try {
    return formatDistanceToNow(new Date(v), { addSuffix: true })
  } catch {
    return v
  }
}

export function statusColor(status: string): string {
  const s = (status || '').toLowerCase()
  if (s.includes('replicat') || s.includes('completed') || s.includes('supported')) return 'text-green-400'
  if (s.includes('active') || s.includes('in_progress')) return 'text-blue-400'
  if (s.includes('failed') || s.includes('rejected')) return 'text-red-400'
  if (s.includes('pending') || s.includes('proposed') || s.includes('draft')) return 'text-amber-400'
  return 'text-slate-400'
}

export function statusBadge(status: string): string {
  const s = (status || '').toLowerCase()
  if (s.includes('replicat') || s.includes('completed') || s.includes('supported')) return 'badge badge-ok'
  if (s.includes('active') || s.includes('in_progress')) return 'badge badge-neutral'
  if (s.includes('failed') || s.includes('rejected')) return 'badge badge-bad'
  if (s.includes('pending') || s.includes('proposed') || s.includes('draft')) return 'badge badge-warn'
  return 'badge badge-neutral'
}

export function truncate(s: string | null | undefined, n = 40): string {
  if (!s) return ''
  return s.length > n ? s.slice(0, n) + '…' : s
}
