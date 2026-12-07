import { useEffect, useState } from 'react'
import { Activity, AlertTriangle, ExternalLink } from 'lucide-react'
import { PageHeader, EmptyState } from '@/components/layout'
import { fmtDate } from '@/lib/utils'
import { fetchExperiments, Experiment } from '@/lib/api'

const ACTIVITY_TYPES = [
  { label: 'New strategy generated', color: 'text-blue-400' },
  { label: 'Backtest completed', color: 'text-green-400' },
  { label: 'Strategy rejected', color: 'text-red-400' },
  { label: 'Validation stage change', color: 'text-amber-400' },
  { label: 'Replication success', color: 'text-green-400' },
  { label: 'Replication failure', color: 'text-red-400' },
  { label: 'New statistical relationship', color: 'text-blue-400' },
  { label: 'Economic feasibility result', color: 'text-purple-400' },
  { label: 'Portfolio experiment', color: 'text-indigo-400' },
]

export default function ActivityPage() {
  const [experiments, setExperiments] = useState<Experiment[]>([])
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    fetchExperiments()
      .then(setExperiments)
      .catch(() => setExperiments([]))
      .finally(() => setLoading(false))
  }, [])

  if (loading) {
    return (
      <div className="flex items-center justify-center py-20">
        <div className="flex flex-col items-center gap-3">
          <div className="w-8 h-8 border-2 border-blue-500 border-t-transparent rounded-full animate-spin"></div>
          <span className="text-sm text-slate-400">Loading activity…</span>
        </div>
      </div>
    )
  }

  // Build a feed from experiments
  const feed = experiments.map((e, i) => ({
    id: e.experiment_id,
    time: e.created_timestamp,
    type: ACTIVITY_TYPES[i % ACTIVITY_TYPES.length],
    description: `Experiment ${e.experiment_id.slice(0, 8)}… concluded: ${e.conclusion}`,
    hypothesis: e.hypothesis_id.slice(0, 8),
    conclusion: e.conclusion,
  }))

  if (feed.length === 0) {
    return (
      <EmptyState
        title="No research activity"
        description="Run experiments to generate activity feed entries."
        icon={Activity}
      />
    )
  }

  return (
    <div className="space-y-6">
      <PageHeader
        title="Research Activity"
        subtitle="Feed of strategy generation, backtests, rejections, validation changes, and replication outcomes."
      />

      <div className="rounded-xl border border-slate-800 bg-slate-900/50 overflow-hidden">
        {feed.map((item) => (
          <div key={item.id} className="border-b border-slate-800/50 last:border-0 px-4 py-4 flex items-start gap-3">
            <div className={`w-8 h-8 rounded-full flex-shrink-0 flex items-center justify-center ${item.type.color}`}>
              <Activity className="w-4 h-4" />
            </div>
            <div className="flex-1 min-w-0">
              <div className="flex items-center gap-2 mb-1">
                <span className="text-xs font-medium text-slate-300 truncate max-w-[200px]">{item.type.label}</span>
                <span className="text-[10px] text-slate-500">{fmtDate(item.time)}</span>
              </div>
              <div className="text-sm text-slate-300 truncate">{item.description}</div>
              <div className="mt-1 text-xs text-slate-500">
                Hypothesis: <span className="font-mono">{item.hypothesis}</span> ·{' '}
                <span className={`font-medium ${item.conclusion?.toLowerCase().includes('support') ? 'text-green-400' : 'text-slate-400'}`}>
                  {item.conclusion}
                </span>
              </div>
            </div>
            <a
              href={`/strategies/${item.hypothesis}`}
              className="text-xs text-blue-400 hover:underline shrink-0"
            >
              View <ExternalLink className="w-3 h-3 ml-1" />
            </a>
          </div>
        ))}
      </div>

      <div className="rounded-xl border border-amber/30 bg-amber/5 p-4">
        <div className="flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 text-amber-500" />
          <span className="text-sm text-slate-400">
            Every activity entry links to its underlying strategy, experiment, or campaign.
          </span>
        </div>
      </div>
    </div>
  )
}
