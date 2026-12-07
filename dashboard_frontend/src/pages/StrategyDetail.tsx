import { useEffect, useState } from 'react'
import { useNavigate, useParams } from 'react-router-dom'
import {
  ChevronLeft,
  RefreshCw,
  AlertTriangle,
} from 'lucide-react'
import {
  PageHeader,
  SectionTitle,
  EmptyState,
} from '@/components/layout'
import { statusBadge, fmtNum, fmtPct, fmtDate } from '@/lib/utils'
import {
  Line,
  Bar,
} from 'react-chartjs-2'
import {
  fetchStrategy,
  fetchStrategyPerformance,
  fetchStrategyValidation,
  fetchStrategyTrades,
  StrategyDetail,
} from '@/lib/api'

function EquityCurve({ data }: { data: Array<{ date: string; equity: number }> }) {
  if (!data.length) return null
  return (
    <Line
      data={{
        labels: data.map((d) => d.date),
        datasets: [{ label: 'Equity', data: data.map((d) => d.equity), borderColor: '#3b82f6', tension: 0.3, pointRadius: 0, fill: false }],
      }}
      options={{ responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } }}
    />
  )
}

function DrawdownChart({ data }: { data: Array<{ date: string; equity: number }> }) {
  if (!data.length) return null
  const dd = data.map((d, i) => {
    const p = Math.max(...data.slice(0, i + 1).map((x) => x.equity))
    return { x: d.date, y: ((d.equity - p) / p) * 100 }
  })
  return (
    <Bar
      data={{
        labels: dd.map((d) => d.x),
        datasets: [{ label: 'Drawdown %', data: dd.map((d) => d.y), backgroundColor: '#ef4444' }],
      }}
      options={{ responsive: true, maintainAspectRatio: false, plugins: { legend: { display: false } } }}
    />
  )
}

export default function StrategyDetailPage() {
  const { id } = useParams()
  const navigate = useNavigate()
  const [strategy, setStrategy] = useState<StrategyDetail | null>(null)
  const [performance, setPerformance] = useState<any>(null)
  const [validation, setValidation] = useState<any>(null)
  const [trades, setTrades] = useState<any[]>([])
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    if (!id) return
    setLoading(true)
    Promise.all([
      fetchStrategy(id),
      fetchStrategyPerformance(id),
      fetchStrategyValidation(id),
      fetchStrategyTrades(id),
    ])
      .then(([s, p, v, t]) => {
        setStrategy(s)
        setPerformance(p)
        setValidation(v)
        setTrades(t)
      })
      .catch(() => {})
      .finally(() => setLoading(false))
  }, [id])

  if (loading) {
    return (
      <div className="flex items-center justify-center py-20">
        <div className="flex flex-col items-center gap-3">
          <div className="w-8 h-8 border-2 border-blue-500 border-t-transparent rounded-full animate-spin"></div>
          <span className="text-sm text-slate-400">Loading strategy…</span>
        </div>
      </div>
    )
  }

  if (!strategy) {
    return (
      <EmptyState title="Strategy not found" description={`No strategy with ID ${id}`} icon={AlertTriangle} />
    )
  }

  const equity = performance?.equity_curve || []
  const metrics = performance?.metrics || {}

  return (
    <div className="space-y-6">
      <div className="flex items-center gap-2 mb-2">
        <button
          onClick={() => navigate(-1)}
          className="inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs text-slate-300 hover:bg-slate-700"
        >
          <ChevronLeft className="w-3 h-3" /> Back
        </button>
        <button className="ml-2 inline-flex items-center gap-1 rounded-lg border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs text-slate-300 hover:bg-slate-700">
          <RefreshCw className="w-3 h-3" /> Refresh
        </button>
      </div>

      <PageHeader
        title={strategy.title || 'Untitled Strategy'}
        subtitle={strategy.description ? strategy.description.slice(0, 160) + (strategy.description.length > 160 ? '…' : '') : ''}
      />

      <div className="grid grid-cols-1 md:grid-cols-4 gap-3 text-xs mb-6">
        <div className="rounded-lg border border-slate-800 bg-slate-800 p-3">
          <div className="text-slate-500 text-[10px] uppercase mb-1">ID</div>
          <div className="font-mono text-slate-300 truncate">{strategy.strategy_id.slice(0, 12)}…</div>
        </div>
        <div className="rounded-lg border border-slate-800 bg-slate-800 p-3">
          <div className="text-slate-500 text-[10px] uppercase mb-1">Stage</div>
          <span className={statusBadge(strategy.status)}>{strategy.status}</span>
        </div>
        <div className="rounded-lg border border-slate-800 bg-slate-800 p-3">
          <div className="text-slate-500 text-[10px] uppercase mb-1">Horizon</div>
          <div className="font-mono text-slate-300">{strategy.prediction_horizon}</div>
        </div>
        <div className="rounded-lg border border-slate-800 bg-slate-800 p-3">
          <div className="text-slate-500 text-[10px] uppercase mb-1">Created</div>
          <div className="text-slate-300">{fmtDate(strategy.created_timestamp)}</div>
        </div>
      </div>

      <SectionTitle>Strategy Specification</SectionTitle>
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-5">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-3">Economic Rationale</h3>
          <p className="text-sm text-slate-300 leading-relaxed">{strategy.economic_rationale || '—'}</p>
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mt-4 mb-3">Mechanism</h3>
          <p className="text-sm text-slate-300 leading-relaxed">{strategy.mechanism || '—'}</p>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-5">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-3">Entry / Exit</h3>
          <p className="text-sm text-slate-300 mb-2"><span className="text-slate-500">Entry:</span> {strategy.entry_conditions || '—'}</p>
          <p className="text-sm text-slate-300 mb-2"><span className="text-slate-500">Exit:</span> {strategy.exit_conditions || '—'}</p>
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mt-4 mb-3">Position Sizing</h3>
          <p className="text-sm text-slate-300">{strategy.position_sizing || '—'}</p>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-5">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-3">Risk Limits</h3>
          <p className="text-sm text-slate-300 mb-1"><span className="text-slate-500">Stop loss:</span> {strategy.stop_loss != null ? strategy.stop_loss : '—'}</p>
          <p className="text-sm text-slate-300 mb-1"><span className="text-slate-500">Take profit:</span> {strategy.take_profit != null ? strategy.take_profit : '—'}</p>
          <p className="text-sm text-slate-300 mb-1"><span className="text-slate-500">Direction:</span> {strategy.direction || '—'}</p>
          <p className="text-sm text-slate-300 mb-1"><span className="text-slate-500">Rebalance:</span> {strategy.rebalance_frequency || '—'}</p>
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mt-4 mb-3">Data Dependencies</h3>
          <p className="text-sm text-slate-300">{strategy.data_sources?.join(', ') || '—'}</p>
        </div>
      </div>

      <SectionTitle>Performance Analytics</SectionTitle>
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 rounded-xl border border-slate-800 bg-slate-900/50 p-5">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-3">Cumulative Equity Curve</h3>
          <div className="h-64">{equity.length ? <EquityCurve data={equity} /> : <div className="h-full flex items-center justify-center text-slate-500 text-sm">No equity data</div>}</div>
          <div className="mt-3 text-xs text-slate-500">Uses persisted backtest observations.</div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-5">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-3">Drawdown</h3>
          <div className="h-64">{equity.length ? <DrawdownChart data={equity} /> : <div className="h-full flex items-center justify-center text-slate-500 text-sm">No data</div>}</div>
        </div>
      </div>
      <div className="grid grid-cols-1 md:grid-cols-3 gap-6 mt-4">
        {[['exposure', 'Exposure'], ['positions', 'Position Size'], ['turnover', 'Turnover']].map(([key, label]) => (
          <div key={key} className="rounded-xl border border-slate-800 bg-slate-900/50 p-5">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-3">{label}</h3>
            <div className="h-48 flex items-center justify-center text-slate-500 text-sm">Over time</div>
          </div>
        ))}
      </div>

      <SectionTitle>Performance Metrics</SectionTitle>
      <div className="rounded-xl border border-slate-800 bg-slate-900/50 overflow-hidden">
        <table className="w-full text-left text-sm">
          <thead className="bg-slate-900/30">
            <tr>
              <th className="px-4 py-3 text-xs font-medium text-slate-400">Metric</th>
              <th className="px-4 py-3 text-xs font-medium text-slate-400">Gross</th>
              <th className="px-4 py-3 text-xs font-medium text-slate-400">Net (after costs)</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/50">
            <tr className="group hover:bg-slate-800/30">
              <td className="px-4 py-3 text-slate-300">Annualised Return</td>
              <td className="px-4 py-3 font-mono text-slate-300">{fmtNum(metrics.annualised_return)}%</td>
              <td className="px-4 py-3 font-mono text-slate-300">{fmtNum(metrics.net_return_pct)}%</td>
            </tr>
            <tr className="group hover:bg-slate-800/30">
              <td className="px-4 py-3 text-slate-300">Sharpe Ratio</td>
              <td className="px-4 py-3 font-mono text-slate-300">{fmtNum(metrics.sharpe_ratio)}</td>
              <td className="px-4 py-3 font-mono text-slate-300">{fmtNum(metrics.net_sharpe_ratio)}</td>
            </tr>
            <tr className="group hover:bg-slate-800/30">
              <td className="px-4 py-3 text-slate-300">Sortino Ratio</td>
              <td className="px-4 py-3 font-mono text-slate-300">{fmtNum(metrics.sortino_ratio)}</td>
              <td className="px-4 py-3 font-mono text-slate-300">—</td>
            </tr>
            <tr className="group hover:bg-slate-800/30">
              <td className="px-4 py-3 text-slate-300">Max Drawdown</td>
              <td className="px-4 py-3 font-mono text-slate-300">{fmtPct(metrics.max_drawdown)}</td>
              <td className="px-4 py-3 font-mono text-slate-300">{fmtPct(metrics.max_drawdown)}</td>
            </tr>
            <tr className="group hover:bg-slate-800/30">
              <td className="px-4 py-3 text-slate-300">Win Rate</td>
              <td className="px-4 py-3 font-mono text-slate-300">{fmtPct(metrics.win_rate)}</td>
              <td className="px-4 py-3 font-mono text-slate-300">{fmtPct(metrics.win_rate)}</td>
            </tr>
            <tr className="group hover:bg-slate-800/30">
              <td className="px-4 py-3 text-slate-300">Profit Factor</td>
              <td className="px-4 py-3 font-mono text-slate-300">{fmtNum(metrics.profit_factor)}</td>
              <td className="px-4 py-3 font-mono text-slate-300">—</td>
            </tr>
            <tr className="group hover:bg-slate-800/30">
              <td className="px-4 py-3 text-slate-300">Turnover</td>
              <td className="px-4 py-3 font-mono text-slate-300">{fmtPct(metrics.turnover)}</td>
              <td className="px-4 py-3 font-mono text-slate-300">{fmtPct(metrics.turnover)}</td>
            </tr>
          </tbody>
        </table>
      </div>

      {trades.length > 0 && (
        <div className="rounded-xl border border-slate-800 bg-slate-900/50 overflow-hidden">
          <div className="bg-slate-900/30 px-4 py-3 border-b border-slate-800">
            <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400">Individual Trades ({trades.length})</h3>
          </div>
          <table className="w-full text-left text-sm">
            <thead>
              <tr className="text-xs text-slate-500">
                <th className="px-4 py-3">Entry Date</th>
                <th className="px-4 py-3">Exit Date</th>
                <th className="px-4 py-3">Direction</th>
                <th className="px-4 py-3">Size</th>
                <th className="px-4 py-3">P&L</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/50">
              {trades.map((t, i) => (
                <tr key={i} className="text-xs">
                  <td className="px-4 py-2 text-slate-300 font-mono">{t.entry_date}</td>
                  <td className="px-4 py-2 text-slate-300 font-mono">{t.exit_date || '—'}</td>
                  <td className="px-4 py-2">{t.direction > 0 ? <span className="text-green-400">Long</span> : <span className="text-red-400">Short</span>}</td>
                  <td className="px-4 py-2 text-slate-300 font-mono">{t.size}</td>
                  <td className="px-4 py-2 font-mono">{t.pnl != null ? (t.pnl >= 0 ? <span className="text-green-400">+{t.pnl}</span> : <span className="text-red-400">{t.pnl}</span>) : '—'}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}

      <SectionTitle>Validation History</SectionTitle>
      <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-5">
        <div className="flex items-center gap-3 mb-3">
          <span className={statusBadge(validation?.current_stage || strategy.status)}>
            {validation?.current_stage || strategy.status}
          </span>
          <span className="text-xs text-slate-500">Outstanding: {validation?.outstanding_requirements?.join(', ') || 'out-of-sample, replication, economic feasibility'}</span>
        </div>
        <div className="text-xs text-slate-400">
          {validation?.failed_gates?.length ? (
            <div className="text-red-400">Failed gates: {validation.failed_gates.join(', ')}</div>
          ) : (
            <div className="text-green-400">No failed validation gates.</div>
          )}
        </div>
      </div>

      <div className="rounded-xl border border-slate-800 bg-slate-900/30 p-4">
        <div className="flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 text-amber-500" />
          <span className="text-sm text-slate-400">
            This strategy is derived from{' '}
            <span className="text-amber-400 font-medium">synthetic demonstration data</span>. It is not validated
            real-world alpha and must not be traded.
          </span>
        </div>
      </div>
    </div>
  )
}
