import { useEffect, useState } from 'react'
import { ShieldCheck, AlertTriangle, RefreshCw } from 'lucide-react'
import { PageHeader, SectionTitle, EmptyState } from '@/components/layout'
import { fmtDate } from '@/lib/utils'
import { fetchExperiments, Experiment } from '@/lib/api'

const STAGES = [
  'exploratory_observation',
  'candidate_hypothesis',
  'statistically_supported',
  'out_of_sample_predictive',
  'independently_replicated',
  'economically_viable',
  'paper_trading_candidate',
]

export default function ValidationPage() {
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
          <span className="text-sm text-slate-400">Loading validation data…</span>
        </div>
      </div>
    )
  }

  if (experiments.length === 0) {
    return (
      <EmptyState
        title="No experiments yet"
        description="Run a campaign to generate experiments that flow through the validation pipeline."
        icon={ShieldCheck}
        action={
          <button className="rounded-lg border border-slate-700 bg-slate-800 px-4 py-2 text-sm text-slate-300 hover:bg-slate-700">
            <RefreshCw className="w-4 h-4 mr-2" /> Run campaign
          </button>
        }
      />
    )
  }

  return (
    <div className="space-y-6">
      <PageHeader
        title="Validation Pipeline"
        subtitle="Track each discovery through: Generated → Backtested → Training Validated → Out-of-Sample → Replicated → Cost-Adjusted → Risk Validated → Paper-Trading Candidate."
      />

      <div className="flex items-center justify-between mb-4">
        <div className="flex items-center gap-1 text-xs text-slate-400 uppercase tracking-wider font-semibold">
          {STAGES.map((s, i) => (
            <span key={s} className={`flex items-center gap-1 ${i < STAGES.length - 1 ? '' : 'hidden'}`}>
              {s.replace(/_/g, ' ')} <span className="text-slate-600">→</span>
            </span>
          ))}
          {STAGES[STAGES.length - 1].replace(/_/g, ' ')}
        </div>
        <span className="text-xs text-slate-500">{experiments.length} experiments tracked</span>
      </div>

      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        {STAGES.map((stage) => (
          <div key={stage} className="rounded-xl border border-slate-800 bg-slate-900/50 p-4">
            <div className="flex items-center justify-between mb-2">
              <span className="text-xs font-medium text-slate-300 truncate max-w-[120px]">{stage.replace(/_/g, ' ')}</span>
              <span className="text-[10px] px-1.5 py-0.5 rounded border border-slate-700 text-slate-500">0</span>
            </div>
            <div className="w-full bg-slate-800 h-2 rounded-full overflow-hidden">
              <div className="h-full bg-blue-500/20" style={{ width: '0%' }}></div>
            </div>
            <div className="mt-2 text-[10px] text-slate-500">Date entered: —</div>
          </div>
        ))}
      </div>

      <SectionTitle>Experiment Results</SectionTitle>
      <div className="rounded-xl border border-slate-800 bg-slate-900/50 overflow-hidden">
        <table className="w-full text-left text-sm">
          <thead className="bg-slate-900/30">
            <tr>
              <th className="px-4 py-3 text-xs font-medium text-slate-400">Experiment ID</th>
              <th className="px-4 py-3 text-xs font-medium text-slate-400">Hypothesis</th>
              <th className="px-4 py-3 text-xs font-medium text-slate-400">Conclusion</th>
              <th className="px-4 py-3 text-xs font-medium text-slate-400">P-Value</th>
              <th className="px-4 py-3 text-xs font-medium text-slate-400">Adj. Sig.</th>
              <th className="px-4 py-3 text-xs font-medium text-slate-400">Date</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/50">
            {experiments.map((e) => (
              <tr key={e.experiment_id} className="hover:bg-slate-800/30">
                <td className="px-4 py-3 font-mono text-xs text-slate-300 truncate">{e.experiment_id.slice(0, 8)}…</td>
                <td className="px-4 py-3 font-mono text-xs text-slate-300 truncate">{e.hypothesis_id.slice(0, 8)}…</td>
                <td className="px-4 py-3">
                  <span className={`text-xs px-2 py-0.5 rounded ${
                    e.conclusion?.toLowerCase().includes('support') ? 'bg-green/10 text-green-400 border border-green/20' :
                    e.conclusion?.toLowerCase().includes('reject') ? 'bg-red/10 text-red-400 border border-red/20' :
                    'bg-slate-800 text-slate-500 border border-slate-700'
                  }`}>
                    {e.conclusion}
                  </span>
                </td>
                <td className="px-4 py-3 font-mono text-xs text-slate-300">{e.p_value != null ? e.p_value.toFixed(4) : '—'}</td>
                <td className="px-4 py-3 font-mono text-xs text-slate-300">{e.adjusted_significance != null ? e.adjusted_significance.toFixed(4) : '—'}</td>
                <td className="px-4 py-3 font-mono text-xs text-slate-500">{fmtDate(e.created_timestamp)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <div className="rounded-xl border border-amber/30 bg-amber/5 p-4">
        <div className="flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 text-amber-500" />
          <span className="text-sm text-slate-400">
            Advancement requires meeting explicit acceptance criteria — never automatic.
          </span>
        </div>
      </div>
    </div>
  )
}
