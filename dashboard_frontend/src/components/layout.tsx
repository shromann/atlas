import { useLocation, useNavigate } from 'react-router-dom'
import {
  LayoutDashboard,
  BarChart3,
  PieChart,
  Activity,
  ShieldCheck,
  Database,
  Info,
  GitCompare,
} from 'lucide-react'
import { useState } from 'react'

const NAV = [
  { key: '/', label: 'Overview', icon: LayoutDashboard },
  { key: '/strategies', label: 'Strategy Explorer', icon: BarChart3 },
  { key: '/compare', label: 'Strategy Comparison', icon: GitCompare },
  { key: '/portfolio', label: 'Portfolio Analytics', icon: PieChart },
  { key: '/validation', label: 'Validation Pipeline', icon: ShieldCheck },
  { key: '/activity', label: 'Research Activity', icon: Activity },
  { key: '/data-health', label: 'Data Health', icon: Database },
]

export function Layout({ children }: { children: React.ReactNode }) {
  const [open, setOpen] = useState(true)
  const location = useLocation()
  const navigate = useNavigate()

  return (
    <div className="flex h-screen overflow-hidden">
      {/* Sidebar */}
      <aside
        className={`fixed inset-y-0 left-0 z-20 w-64 border-r border-slate-800 bg-slate-900/80 backdrop-blur transition-all duration-300 ${
          open ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        <div className="flex h-full flex-col">
          <div className="flex items-center gap-3 h-14 px-5">
            <div className="w-8 h-8 rounded bg-gradient-to-br from-blue-500 to-emerald-500 flex items-center justify-center">
              <span className="text-white text-xs font-bold">A</span>
            </div>
            <span className="font-bold text-xl tracking-tight">Atlas</span>
          </div>
          <nav className="flex-1 overflow-y-auto px-3 space-y-1">
            {NAV.map((item) => {
              const Icon = item.icon
              const active = location.pathname === item.key || (item.key !== '/' && location.pathname.startsWith(item.key))
              return (
                <button
                  key={item.key}
                  onClick={() => { navigate(item.key); setOpen(false) }}
                  className={`w-full flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm transition ${
                    active
                      ? 'bg-blue-500/10 text-blue-400 border border-blue-500/20'
                      : 'text-slate-400 hover:bg-slate-800 hover:text-slate-100'
                  }`}
                >
                  <Icon className="w-5 h-5" />
                  <span>{item.label}</span>
                </button>
              )
            })}
          </nav>
          <div className="p-4 border-t border-slate-800">
            <div className="text-xs text-slate-500 mb-2">Research mode</div>
            <div className="flex items-center gap-2">
              <span className="w-2 h-2 rounded-full bg-green-500 animate-pulse"></span>
              <span className="text-sm text-slate-300">Offline synthetic data</span>
            </div>
            <div className="mt-3 text-xs text-slate-500 border-t border-slate-800 pt-2">
              No live trading — simulation only
            </div>
          </div>
        </div>
      </aside>

      {/* Mobile overlay */}
      {open && (
        <div className="fixed inset-0 z-10 bg-black/40 md:hidden" onClick={() => setOpen(false)} />
      )}

      {/* Main content */}
      <div className="flex-1 flex flex-col overflow-hidden relative">
        {/* Mobile topbar */}
        <div className="md:hidden flex items-center justify-between h-14 px-4 border-b border-slate-800 bg-slate-900 z-20">
          <button onClick={() => setOpen(!open)} className="text-slate-400 hover:text-white">
            <span className="sr-only">Open menu</span>
            <div className="w-6 h-0.5 bg-current"></div>
            <div className="w-6 h-0.5 bg-current mt-1"></div>
            <div className="w-6 h-0.5 bg-current mt-1"></div>
          </button>
          <div className="flex items-center gap-2">
            <span className="w-2 h-2 rounded-full bg-green-500 animate-pulse"></span>
            <span className="text-xs text-slate-300">Synthetic</span>
          </div>
        </div>

        <main className="flex-1 overflow-y-auto p-6 md:p-8">
          {children}
        </main>
      </div>
    </div>
  )
}

export function PageHeader({ title, subtitle }: { title: string; subtitle?: string }) {
  return (
    <div className="mb-8">
      <h1 className="text-2xl font-bold text-slate-50 mb-1">{title}</h1>
      {subtitle && <p className="text-sm text-slate-400">{subtitle}</p>}
    </div>
  )
}

export function KPICard({
  title,
  value,
  trend,
  trendLabel,
}: {
  title: string
  value: React.ReactNode
  trend?: string
  trendLabel?: string
}) {
  return (
    <div className="kpi-card">
      <div className="kpi-title">{title}</div>
      <div className="kpi-value">{value}</div>
      {trend !== undefined && (
        <div className="kpi-trend">
          <span className={trend.startsWith('-') || trend.startsWith('▼') ? 'text-red-400' : 'text-green-400'}>
            {trend}
          </span>{' '}
          <span className="text-slate-500">{trendLabel}</span>
        </div>
      )}
    </div>
  )
}

export function EmptyState({
  title,
  description,
  icon: Icon = Info,
  action,
}: {
  title: string
  description: string
  icon?: React.ComponentType<{ className?: string }>
  action?: React.ReactNode
}) {
  return (
    <div className="flex flex-col items-center justify-center py-20 text-center rounded-2xl border border-dashed border-slate-800 bg-slate-900/30">
      <Icon className="w-16 h-16 text-slate-600 mb-4" />
      <h2 className="text-lg font-semibold text-slate-100 mb-2">{title}</h2>
      <p className="text-slate-400 max-w-sm mb-6">{description}</p>
      {action}
    </div>
  )
}

export function SectionTitle({ children }: { children: React.ReactNode }) {
  return (
    <div className="flex items-center gap-2 mb-6">
      <div className="h-px flex-1 bg-slate-800" />
      <span className="text-xs font-semibold uppercase tracking-wider text-slate-400 whitespace-nowrap">
        {children}
      </span>
      <div className="h-px flex-1 bg-slate-800" />
    </div>
  )
}
