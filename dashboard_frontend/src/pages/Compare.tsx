import { useEffect, useState } from 'react'
import { Search, BarChart2, AlertTriangle } from 'lucide-react'
import { PageHeader, EmptyState } from '@/components/layout'
import { fmtNum, truncate } from '@/lib/utils'
import { fetchStrategies, fetchCompare, StrategySummary, Comparison } from '@/lib/api'

export default function ComparePage() {
  const [all, setAll] = useState<StrategySummary[]>([])
  const [selected, setSelected] = useState<string[]>([])
  const [comparison, setComparison] = useState<Comparison | null>(null)
  const [loading, setLoading] = useState(true)
  const [search, setSearch] = useState('')

  useEffect(() => {
    fetchStrategies({ page_size: 200 })
      .then(setAll)
      .catch(() => setAll([]))
      .finally(() => setLoading(false))
  }, [])

  const filtered = all.filter(
    (s) => !search || s.strategy_name.toLowerCase().includes(search.toLowerCase()) || s.strategy_id.toLowerCase().includes(search.toLowerCase()),
  )

  const toggle = (id: string) =>
    setSelected((prev) => (prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]))

  useEffect(() => {
    if (selected.length < 2) { setComparison(null); return }
    fetchCompare(selected.join(','))
      .then(setComparison)
      .catch(() => setComparison(null))
  }, [selected])

  if (loading) {
    return (
      <div className="flex items-center justify-center py-20">
        <div className="flex flex-col items-center gap-3">
          <div className="w-8 h-8 border-2 border-blue-500 border-t-transparent rounded-full animate-spin"></div>
          <span className="text-sm text-slate-400">Loading strategies…</span>
        </div>
      </div>
    )
  }

  return (
    <div className="space-y-6">
      <PageHeader
        title="Strategy Comparison"
        subtitle="Select multiple strategies to compare performance, risk, and diversification."
      />

      <div className="flex flex-col lg:flex-row gap-4 items-end">
        <div className="relative flex-1 lg:w-80">
          <Search className="absolute left-3 top-3.5 h-4 w-4 text-slate-500" />
          <input
            className="w-full pl-9 pr-3 py-2.5 rounded-lg border border-slate-700 bg-slate-900 text-slate-100 focus:ring-2 focus:ring-blue-500 outline-none"
            placeholder="Search strategies…"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
          />
        </div>
        <div className="text-xs text-slate-500">{selected.length} selected (select 2+ to compare)</div>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-2 lg:grid-cols-3 gap-3">
        {filtered.map((s) => {
          const isSel = selected.includes(s.strategy_id)
          return (
            <div
              key={s.strategy_id}
              onClick={() => toggle(s.strategy_id)}
              className={`cursor-pointer rounded-lg border p-3 transition ${
                isSel
                  ? 'border-blue-500 bg-blue-500/10'
                  : 'border-slate-800 bg-slate-900/50 hover:border-slate-600'
              }`}
            >
              <div className="flex items-center justify-between mb-1">
                <span className="font-medium text-slate-100 truncate">{truncate(s.strategy_name, 22)}</span>
                {isSel && <span className="text-xs bg-blue-500/20 text-blue-400 px-1.5 py-0.5 rounded">✓</span>}
              </div>
              <div className="text-xs text-slate-500 mb-1">{s.instruments.join(', ')}</div>
              <div className="flex gap-1">
                <span className="text-[10px] px-1.5 py-0.5 rounded border border-slate-700 text-slate-400">{fmtIC(s.oos_ic)}</span>
                <span className="text-[10px] px-1.5 py-0.5 rounded border border-slate-700 text-slate-400">{fmtNum(s.sharpe_ratio, 2)}</span>
              </div>
            </div>
          )
        })}
        {filtered.length === 0 && (
          <div className="col-span-3 py-8 text-center text-slate-500 text-sm">No matching strategies.</div>
        )}
      </div>

      {selected.length >= 2 && comparison && (
        <div className="rounded-xl border border-slate-800 bg-slate-900/50 overflow-hidden">
          <div className="bg-slate-900/30 px-4 py-3 border-b border-slate-800">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">Side-by-Side Comparison</h3>
          </div>
          <table className="w-full text-left text-sm">
            <thead>
              <tr className="text-xs text-slate-500">
                <th className="px-4 py-3">Metric</th>
                {comparison.strategies.map((s) => (
                  <th key={s.strategy_id} className="px-4 py-3 font-medium text-slate-300 truncate max-w-[140px]">
                    {truncate(s.title, 18)}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/50">
              {[
                { label: 'Status', fn: (s: any) => s.status || '—' },
                { label: 'Instruments', fn: (s: any) => s.instruments.join(', ') || '—' },
              ].map((m) => (
                <tr key={m.label} className="text-xs">
                  <td className="px-4 py-3 text-slate-400 font-medium">{m.label}</td>
                  {comparison.strategies.map((s) => (
                    <td key={s.strategy_id} className="px-4 py-3 text-slate-300">{m.fn(s)}</td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      {selected.length > 0 && selected.length < 2 && (
        <EmptyState
          title="Select 2+ strategies"
          description="Click strategy cards above to select them for comparison."
          icon={BarChart2}
        />
      )}

      <div className="rounded-xl border border-amber/30 bg-amber/5 p-4">
        <div className="flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 text-amber-500" />
          <span className="text-sm text-slate-400">
            Comparison uses real persisted results only. Strategies with insufficient data are excluded.
          </span>
        </div>
      </div>
    </div>
  )

  function fmtIC(v: number | null | undefined): string {
    if (v == null || Number.isNaN(v)) return '—'
    return v.toFixed(3)
  }
}
