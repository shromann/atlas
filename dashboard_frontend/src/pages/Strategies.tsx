import { useEffect, useState } from 'react'
import { Search, RefreshCw } from 'lucide-react'
import {
  PageHeader,
  EmptyState,
} from '@/components/layout'
import { fmtNum, fmtIC, truncate, statusBadge } from '@/lib/utils'
import { fetchStrategies, StrategySummary } from '@/lib/api'

const COLUMNS: { key: string; label: string; sortable: boolean }[] = [
  { key: 'strategy_name', label: 'Strategy', sortable: true },
  { key: 'strategy_family', label: 'Family', sortable: false },
  { key: 'instruments', label: 'Instruments', sortable: false },
  { key: 'validation_stage', label: 'Stage', sortable: false },
  { key: 'oos_ic', label: 'OOS IC', sortable: true },
  { key: 'sharpe_ratio', label: 'Sharpe', sortable: true },
  { key: 'max_drawdown', label: 'Max DD', sortable: true },
  { key: 'win_rate', label: 'Win Rate', sortable: true },
  { key: 'turnover', label: 'Turnover', sortable: true },
  { key: 'capacity', label: 'Capacity', sortable: true },
  { key: 'last_evaluated', label: 'Last Evaluated', sortable: true },
  { key: 'actions', label: '', sortable: false },
]

export default function StrategiesPage() {
  const [strategies, setStrategies] = useState<StrategySummary[]>([])
  const [loading, setLoading] = useState(true)
  const [filters, setFilters] = useState({
    search: '',
    family: '',
    instrument: '',
    stage: '',
  })
  const [sort, setSort] = useState<{ key: string; dir: 'asc' | 'desc' } | null>(null)

  useEffect(() => {
    fetchStrategies({ page_size: 100 })
      .then(setStrategies)
      .catch(() => setStrategies([]))
      .finally(() => setLoading(false))
  }, [])

  const families = Array.from(new Set(strategies.map((s) => s.strategy_family))).sort()
  const instruments = Array.from(
    new Set(strategies.flatMap((s) => s.instruments).filter(Boolean)),
  ).sort()
  const stages = Array.from(new Set(strategies.map((s) => s.validation_stage))).sort()

  let data = strategies
  if (filters.search) {
    const q = filters.search.toLowerCase()
    data = data.filter(
      (s) =>
        s.strategy_name.toLowerCase().includes(q) ||
        s.strategy_id.toLowerCase().includes(q),
    )
  }
  if (filters.family) data = data.filter((s) => s.strategy_family === filters.family)
  if (filters.instrument)
    data = data.filter((s) => s.instruments.includes(filters.instrument))
  if (filters.stage) data = data.filter((s) => s.validation_stage === filters.stage)

  if (sort) {
    data = [...data].sort((a, b) => {
      const av = (a as any)[sort.key]
      const bv = (b as any)[sort.key]
      if (av == null && bv == null) return 0
      if (av == null) return sort.dir === 'asc' ? 1 : -1
      if (bv == null) return sort.dir === 'asc' ? -1 : 1
      const cmp = String(av).localeCompare(String(bv))
      return sort.dir === 'asc' ? cmp : -cmp
    })
  }

  const handleSort = (key: string) => {
    if (sort?.key === key) {
      setSort({ key, dir: sort.dir === 'asc' ? 'desc' : 'asc' })
    } else {
      setSort({ key, dir: 'asc' })
    }
  }

  const fmtDate = (v: string | null | undefined): string => {
    if (!v) return '—'
    try {
      return new Date(v).toLocaleDateString(undefined, {
        month: 'short',
        day: 'numeric',
        year: 'numeric',
      })
    } catch {
      return v
    }
  }

  return (
    <div className="space-y-6">
      <PageHeader
        title="Strategy Explorer"
        subtitle="Interactive table of every discovered trading strategy — search, filter, and compare."
      />

      <div className="flex flex-col lg:flex-row gap-4 items-end">
        <div className="relative flex-1 lg:w-72">
          <Search className="absolute left-3 top-3.5 h-4 w-4 text-slate-500" />
          <input
            className="w-full pl-9 pr-3 py-2.5 rounded-lg border border-slate-700 bg-slate-900 text-slate-100 focus:ring-2 focus:ring-blue-500 focus:border-transparent outline-none"
            placeholder="Search name or ID…"
            value={filters.search}
            onChange={(e) => setFilters({ ...filters, search: e.target.value })}
          />
        </div>
        <select
          className="w-full lg:w-48 px-3 py-2.5 rounded-lg border border-slate-700 bg-slate-900 text-slate-100 focus:ring-2 focus:ring-blue-500 outline-none"
          value={filters.family}
          onChange={(e) => setFilters({ ...filters, family: e.target.value })}
        >
          <option value="">All families</option>
          {families.map((f) => (
            <option key={f} value={f}>
              {f}
            </option>
          ))}
        </select>
        <select
          className="w-full lg:w-48 px-3 py-2.5 rounded-lg border border-slate-700 bg-slate-900 text-slate-100 focus:ring-2 focus:ring-blue-500 outline-none"
          value={filters.instrument}
          onChange={(e) => setFilters({ ...filters, instrument: e.target.value })}
        >
          <option value="">All instruments</option>
          {instruments.map((i) => (
            <option key={i} value={i}>
              {i}
            </option>
          ))}
        </select>
        <select
          className="w-full lg:w-48 px-3 py-2.5 rounded-lg border border-slate-700 bg-slate-900 text-slate-100 focus:ring-2 focus:ring-blue-500 outline-none"
          value={filters.stage}
          onChange={(e) => setFilters({ ...filters, stage: e.target.value })}
        >
          <option value="">All stages</option>
          {stages.map((s) => (
            <option key={s} value={s}>
              {s}
            </option>
          ))}
        </select>
        <button
          onClick={() => {
            fetchStrategies({ page_size: 100 })
              .then(setStrategies)
              .finally(() => setLoading(false))
          }}
          className="flex items-center gap-2 px-3 py-2.5 rounded-lg border border-slate-700 bg-slate-900 text-slate-100 hover:bg-slate-800 transition"
        >
          <RefreshCw className="w-4 h-4" /> Refresh
        </button>
      </div>

      {loading ? (
        <div className="flex items-center justify-center py-20">
          <div className="flex flex-col items-center gap-3">
            <div className="w-8 h-8 border-2 border-blue-500 border-t-transparent rounded-full animate-spin"></div>
            <span className="text-sm text-slate-400">Loading strategies…</span>
          </div>
        </div>
      ) : data.length === 0 ? (
        <EmptyState
          title="No strategies found"
          description="Try adjusting your filters, or run a campaign to discover strategies."
          action={
            <button className="flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-800 px-4 py-2 text-sm text-slate-300 hover:bg-slate-700">
              <span>Run campaign</span>
            </button>
          }
        />
      ) : (
        <div className="rounded-xl border border-slate-800 bg-slate-900/50 overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="bg-slate-900/30">
                <tr>
                  {COLUMNS.map((col) => (
                    <th
                      key={col.key}
                      className={`px-4 py-3 text-xs font-medium text-slate-400 uppercase tracking-wider ${
                        col.sortable ? 'cursor-pointer select-none' : ''
                      }`}
                      onClick={() => col.sortable && handleSort(col.key)}
                    >
                      {col.label}
                      {col.sortable && sort?.key === col.key && (
                        <span className="ml-1 text-slate-500">
                          {sort.dir === 'asc' ? (
                            <span className="w-3 h-3 border-l-2 border-b-2 border-slate-500" />
                          ) : (
                            <span className="w-3 h-3 border-r-2 border-t-2 border-slate-500" />
                          )}
                        </span>
                      )}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/50">
                {data.map((s) => (
                  <tr key={s.strategy_id} className="hover:bg-slate-800/30">
                    <td className="px-4 py-3">
                      <div className="font-medium text-slate-100 truncate max-w-[160px]">{truncate(s.strategy_name, 28)}</div>
                      <div className="text-xs text-slate-500 truncate">{s.strategy_id.slice(0, 8)}…</div>
                    </td>
                    <td className="px-4 py-3 text-slate-300">{s.strategy_family}</td>
                    <td className="px-4 py-3 text-slate-300 truncate max-w-[120px]">{s.instruments.join(', ')}</td>
                    <td className="px-4 py-3"><span className={statusBadge(s.validation_stage)}>{s.validation_stage}</span></td>
                    <td className="px-4 py-3 text-slate-300">{fmtIC(s.oos_ic)}</td>
                    <td className="px-4 py-3 text-slate-300">{fmtNum(s.sharpe_ratio, 2)}</td>
                    <td className="px-4 py-3 text-slate-300">{fmtPct(s.max_drawdown)}</td>
                    <td className="px-4 py-3 text-slate-300">{fmtPct(s.win_rate)}</td>
                    <td className="px-4 py-3 text-slate-300">{fmtPct(s.turnover)}</td>
                    <td className="px-4 py-3 text-slate-300">{s.capacity != null ? `$${s.capacity.toLocaleString()}` : '—'}</td>
                    <td className="px-4 py-3 text-xs text-slate-500 truncate max-w-[120px]">{fmtDate(s.last_evaluated)}</td>
                    <td className="px-4 py-3">
                      <a
                        href={`/strategies/${s.strategy_id}`}
                        className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded border border-slate-700 bg-slate-800 text-xs text-slate-300 hover:bg-slate-700 hover:text-white transition"
                      >
                        View <span className="w-3 h-3 border-l-2 border-b-2 border-current rotate-45" />
                      </a>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="border-t border-slate-800 bg-slate-900/50 px-4 py-3 flex items-center justify-between text-xs text-slate-500">
            <span>{data.length} strategies</span>
            <span>Sorted by {sort?.key || '—'} ({sort?.dir || '—'})</span>
          </div>
        </div>
      )}

      <div className="mt-4 rounded-xl border border-slate-800 bg-slate-900/30 p-4">
        <div className="flex items-center gap-2">
          <span className="w-3 h-3 rounded-full bg-slate-500" />
          <span className="text-sm text-slate-400">
            Strategies are ranked by statistical support — never by return alone. Synthetic results are clearly marked.
          </span>
        </div>
      </div>
    </div>
  )

  function fmtPct(v: number | null | undefined, decimals = 1): string {
    if (v == null || Number.isNaN(v)) return '—'
    return (v * 100).toFixed(decimals) + '%'
  }
}
