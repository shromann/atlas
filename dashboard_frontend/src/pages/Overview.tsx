import { useEffect, useState } from 'react'
import { BarChart2, AlertCircle, Clock, Database } from 'lucide-react'
import { PageHeader, SectionTitle, KPICard, EmptyState } from '@/components/layout'
import { fmtPct } from '@/lib/utils'
import { fetchOverview, fetchDataHealth, Overview } from '@/lib/api'

export default function OverviewPage() {
  const [overview, setOverview] = useState<Overview | null>(null)
  const [health, setHealth] = useState<any>(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    Promise.all([fetchOverview(), fetchDataHealth()])
      .then(([o, h]) => { setOverview(o); setHealth(h) })
      .catch(() => { setOverview(null); setHealth(null) })
      .finally(() => setLoading(false))
  }, [])

  if (loading) {
    return (
      <div className="flex items-center justify-center py-20">
        <div className="flex flex-col items-center gap-3">
          <div className="w-8 h-8 border-2 border-blue-500 border-t-transparent rounded-full animate-spin"></div>
          <span className="text-sm text-slate-400">Loading research data…</span>
        </div>
      </div>
    )
  }

  if (!overview) {
    return (
      <EmptyState
        title="Unable to load overview"
        description="Check that the Atlas backend is running at http://127.0.0.1:8000"
        icon={AlertCircle}
      />
    )
  }

  const providers = health?.providers || {}
  const unhealthyCount = Object.values(providers).filter((p: any) => !p.healthy).length

  return (
    <div className="space-y-8">
      <PageHeader title="Atlas Overview" subtitle="Current state of Atlas strategy research" />

      {/* KPI cards */}
      <div className="grid grid-cols-1 md:grid-cols-3 lg:grid-cols-4 gap-4">
        <KPICard
          title="Strategies Discovered"
          value={overview.total_strategies_discovered}
          trend="+0" trendLabel="this period"
        />
        <KPICard
          title="Being Evaluated"
          value={overview.strategies_being_evaluated}
          trend="active" trendLabel="campaigns"
        />
        <KPICard
          title="Out-of-Sample Validated"
          value={overview.out_of_sample_validated}
          trend="+0" trendLabel="validated"
        />
        <KPICard
          title="Independently Replicated"
          value={overview.independently_replicated}
          trend="+0" trendLabel="replicated"
        />
        <KPICard
          title="Economically Viable"
          value={overview.economically_viable}
          trend="+0" trendLabel="after costs"
        />
        <KPICard
          title="Paper-Trading Candidates"
          value={overview.paper_trading_candidates}
          trend="+0" trendLabel="candidates"
        />
        <KPICard
          title="Total Experiments"
          value={overview.total_experiments}
          trend="+0" trendLabel="run"
        />
        <KPICard
          title="Budget Utilisation"
          value={`${fmtPct(overview.campaigns / 10, 0)}`}
          trend={`${overview.campaigns} campaigns`} trendLabel="active"
        />
      </div>

      {/* Lifecycle breakdown */}
      <section className="rounded-xl border border-slate-800 bg-slate-900/50 p-6">
        <SectionTitle>Strategy Lifecycle Breakdown</SectionTitle>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
          {Object.entries(overview.lifecycle).map(([stage, count]) => (
            <div key={stage} className="rounded-lg border border-slate-800 bg-slate-800/30 p-4">
              <div className="text-xs text-slate-400 uppercase tracking-wider mb-2">{stage.replace(/_/g, ' ')}</div>
              <div className="text-2xl font-bold text-slate-100">{count}</div>
            </div>
          ))}
        </div>
      </section>

      {/* Warnings */}
      <SectionTitle>System Warnings</SectionTitle>
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-4">
        {unhealthyCount > 0 ? (
          <div className="rounded-xl border border-red/30 bg-red/5 p-4">
            <div className="flex items-center gap-3 mb-3">
              <AlertCircle className="w-5 h-5 text-red-400" />
              <span className="font-semibold text-red-300">Missing Data Providers</span>
            </div>
            <p className="text-sm text-slate-400">
              {unhealthyCount} provider(s) reporting unhealthy. Real-world data unavailable.
            </p>
          </div>
        ) : (
          <div className="rounded-xl border border-green/30 bg-green/5 p-4">
            <div className="flex items-center gap-3 mb-3">
              <Database className="w-5 h-5 text-green-400" />
              <span className="font-semibold text-green-300">Providers Healthy</span>
            </div>
            <p className="text-sm text-slate-400">All configured providers reporting healthy.</p>
          </div>
        )}
        <div className="rounded-xl border border-amber/30 bg-amber/5 p-4">
          <div className="flex items-center gap-3 mb-3">
            <Clock className="w-5 h-5 text-amber-400" />
            <span className="font-semibold text-amber-300">Synthetic Data in Use</span>
          </div>
          <p className="text-sm text-slate-400">
            Results derived from offline synthetic demonstration data — not real-world alpha evidence.
          </p>
        </div>
        <div className="rounded-xl border border-blue/30 bg-blue/5 p-4">
          <div className="flex items-center gap-3 mb-3">
            <BarChart2 className="w-5 h-5 text-blue-400" />
            <span className="font-semibold text-blue-300">No Live Trading</span>
          </div>
          <p className="text-sm text-slate-400">
            Dashboard is read-only. No orders are placed and no capital is at risk.
          </p>
        </div>
      </div>
    </div>
  )
}
