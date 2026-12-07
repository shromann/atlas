import { useEffect, useState } from 'react'
import { AlertCircle, AlertTriangle, RefreshCw } from 'lucide-react'
import { PageHeader, SectionTitle, EmptyState } from '@/components/layout'
import { fmtRel } from '@/lib/utils'
import { fetchDataHealth, DataHealth } from '@/lib/api'

export default function DataHealthPage() {
  const [health, setHealth] = useState<DataHealth | null>(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    fetchDataHealth()
      .then(setHealth)
      .catch(() => setHealth(null))
      .finally(() => setLoading(false))
  }, [])

  if (loading) {
    return (
      <div className="flex items-center justify-center py-20">
        <div className="flex flex-col items-center gap-3">
          <div className="w-8 h-8 border-2 border-blue-500 border-t-transparent rounded-full animate-spin"></div>
          <span className="text-sm text-slate-400">Loading provider health…</span>
        </div>
      </div>
    )
  }

  if (!health) {
    return (
      <EmptyState
        title="Unable to load data health"
        description="Ensure the Atlas backend is running."
        icon={AlertCircle}
        action={
          <button className="rounded-lg border border-slate-700 bg-slate-800 px-4 py-2 text-sm text-slate-300 hover:bg-slate-700">
            <RefreshCw className="w-4 h-4 mr-2" /> Retry
          </button>
        }
      />
    )
  }

  const providers = health.providers || {}
  const healthy = Object.values(providers).filter((p: any) => p.healthy).length
  const total = Object.keys(providers).length

  return (
    <div className="space-y-6">
      <PageHeader
        title="Data Health"
        subtitle="Provider health, data coverage, and look-ahead bias controls."
      />

      <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
        <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-4">
          <div className="text-xs text-slate-500 uppercase mb-1">Providers Healthy</div>
          <div className="text-2xl font-bold text-slate-100">{healthy} / {total}</div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-4">
          <div className="text-xs text-slate-500 uppercase mb-1">Last Refreshed</div>
          <div className="text-slate-300">{fmtRel(health.generated_at)}</div>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-4">
          <div className="text-xs text-slate-500 uppercase mb-1">Synthetic Only</div>
          <div className="text-slate-300">No real credentials</div>
        </div>
      </div>

      <SectionTitle>Provider Status</SectionTitle>
      <div className="rounded-xl border border-slate-800 bg-slate-900/50 overflow-hidden">
        <table className="w-full text-left text-sm">
          <thead className="bg-slate-900/30">
            <tr>
              <th className="px-4 py-3 text-xs font-medium text-slate-400">Provider</th>
              <th className="px-4 py-3 text-xs font-medium text-slate-400">Status</th>
              <th className="px-4 py-3 text-xs font-medium text-slate-400">Message</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-800/50">
            {Object.entries(providers).map(([name, info]: [string, any]) => (
              <tr key={name} className="hover:bg-slate-800/30">
                <td className="px-4 py-3 font-mono text-xs text-slate-300">{name}</td>
                <td className="px-4 py-3">
                  <span className={`text-xs px-2 py-0.5 rounded ${
                    info.healthy ? 'bg-green/10 text-green-400 border border-green/20' : 'bg-red/10 text-red-400 border border-red/20'
                  }`}>
                    {info.healthy ? 'Healthy' : 'Unhealthy'}
                  </span>
                </td>
                <td className="px-4 py-3 text-xs text-slate-400 truncate max-w-[200px]">{info.message || '—'}</td>
              </tr>
            ))}
            {Object.keys(providers).length === 0 && (
              <tr>
                <td colSpan={3} className="px-4 py-8 text-center text-slate-500 text-sm">No providers reporting.</td>
              </tr>
            )}
          </tbody>
        </table>
      </div>

      <div className="rounded-xl border border-amber/30 bg-amber/5 p-4">
        <div className="flex items-center gap-2">
          <AlertTriangle className="w-4 h-4 text-amber-500" />
          <span className="text-sm text-slate-400">
            Only the synthetic provider is available. LSE, NewsData.io, and twscrape require credentials
            that are not configured in this environment. Synthetic results are for offline demonstration only.
          </span>
        </div>
      </div>
    </div>
  )
}
