import { useState } from 'react'
import { Link } from 'react-router-dom'
import { Plus, AlertTriangle, Calculator } from 'lucide-react'
import { PageHeader, SectionTitle } from '@/components/layout'
import { fmtPct, fmtNum } from '@/lib/utils'

const DEMO_STRATEGIES = [
  { id: 'strat-a', name: 'Sentiment Mean-Reversion', weight: 0.40, ret: 0.12, sharpe: 1.1, dd: -0.08 },
  { id: 'strat-b', name: 'News Diffusion Lag', weight: 0.35, ret: 0.09, sharpe: 0.9, dd: -0.06 },
  { id: 'strat-c', name: 'Volatility Targeting', weight: 0.25, ret: 0.07, sharpe: 0.8, dd: -0.04 },
]

export default function PortfolioPage() {
  const [method, setMethod] = useState<'equal' | 'vol' | 'riskparity'>('equal')

  return (
    <div className="space-y-6">
      <PageHeader
        title="Portfolio Analytics"
        subtitle="Compare allocation methods. Hypothetical simulations only — stored strategies are not modified."
      />

      <div className="flex items-center gap-3">
        {(['equal', 'vol', 'riskparity'] as const).map((m) => (
          <button
            key={m}
            onClick={() => setMethod(m)}
            className={`px-3 py-1.5 rounded-lg text-xs border transition ${
              method === m
                ? 'border-blue-500 bg-blue-500/10 text-blue-400'
                : 'border-slate-700 bg-slate-800 text-slate-400 hover:border-slate-600'
            }`}
          >
            {m === 'equal' ? 'Equal Weight' : m === 'vol' ? 'Volatility Targeting' : 'Risk Parity'}
          </button>
        ))}
        <span className="ml-auto text-xs text-slate-500">Simulation mode</span>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <div className="lg:col-span-2 rounded-xl border border-slate-800 bg-slate-900/50 p-5">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-3">Portfolio Equity Curve</h3>
          <div className="h-64 flex items-center justify-center text-slate-500 text-sm">Equity curve (simulated)</div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-5">
          <h3 className="text-xs font-semibold uppercase tracking-wider text-slate-400 mb-3">Portfolio Drawdown</h3>
          <div className="h-64 flex items-center justify-center text-slate-500 text-sm">Drawdown (simulated)</div>
        </div>
      </div>

      <SectionTitle>Strategy Allocation</SectionTitle>
      <div className="rounded-xl border border-slate-800 bg-slate-900/50 overflow-hidden">
        <table className="w-full text-left text-sm">
          <thead className="bg-slate-900/30">
            <tr>
              <th className="px-4 py-3 text-xs font-medium text-slate-400">Strategy</th>
              <th className="px-4 py-3 text-xs font-medium text-slate-400">Weight</th>
              <th className="px-4 py-3 text-xs font-medium text-slate-400">Exp. Return</th>
              <th className="px-4 py-3 text-xs font-medium text-slate-400">Sharpe</th>
              <th className="px-4 py-3 text-xs font-medium text-slate-400">Max DD</th>
              <th className="px-4 py-3 text-xs font-medium text-slate-400">Action</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/50">
            {DEMO_STRATEGIES.map((s) => (
              <tr key={s.id} className="hover:bg-slate-800/30">
                <td className="px-4 py-3">
                  <div className="text-slate-300 font-medium truncate">{s.name}</div>
                  <div className="text-xs text-slate-500 font-mono">{s.id.slice(0, 8)}…</div>
                </td>
                <td className="px-4 py-3">
                  <div className="font-mono text-slate-300">{fmtPct(s.weight)}</div>
                  <div className="w-full h-1.5 bg-slate-800 mt-1 overflow-hidden rounded">
                    <div className={`h-full bg-blue-500 ${s.weight > 0.3 ? 'bg-emerald-500' : ''}`} style={{ width: `${s.weight * 100}%` }}></div>
                  </div>
                </td>
                <td className="px-4 py-3 font-mono text-slate-300">{fmtPct(s.ret)}</td>
                <td className="px-4 py-3 font-mono text-slate-300">{fmtNum(s.sharpe, 2)}</td>
                <td className="px-4 py-3 font-mono text-slate-300">{fmtPct(s.dd)}</td>
                <td className="px-4 py-3">
                  <Link to={`/strategies/${s.id}`} className="text-xs text-blue-400 hover:underline">View</Link>
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {[['Total Return', '11.4%', 'Sharpe Ratio', '1.05'], ['Max Drawdown', '-6.2%', 'Win Rate', '58%'], ['Turnover', '12%', 'Profit Factor', '1.3']].map(([a, b, c, d], i) => (
          <div key={i} className="rounded-xl border border-slate-800 bg-slate-900/50 p-4">
            <div className="text-xs text-slate-500 uppercase mb-1">{a}</div>
            <div className="text-lg font-mono text-slate-100">{b}</div>
            <div className="mt-2 text-xs text-slate-500 uppercase">{c}</div>
            <div className="text-lg font-mono text-slate-300">{d}</div>
          </div>
        ))}
      </div>

      <div className="rounded-xl border border-amber/30 bg-amber/5 p-4">
        <div className="flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 text-amber-500" />
          <span className="text-sm text-slate-400">
            Results are hypothetical simulations. Stored validated strategies are not modified by allocation experiments.
          </span>
        </div>
      </div>

      <div className="flex items-center gap-2">
        <button className="inline-flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-800 px-4 py-2 text-sm text-slate-300 hover:bg-slate-700">
          <Calculator className="w-4 h-4" /> Recompute
        </button>
        <button className="inline-flex items-center gap-2 rounded-lg border border-slate-700 bg-slate-900/50 px-4 py-2 text-sm text-slate-400 hover:bg-slate-800">
          <Plus className="w-4 h-4" /> Add Strategy
        </button>
      </div>
    </div>
  )
}
