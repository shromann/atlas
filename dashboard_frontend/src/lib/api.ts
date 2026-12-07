const API_BASE = import.meta.env.VITE_API_BASE || '/api'

export async function apiRequest<T>(
  path: string,
  init?: RequestInit,
): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { 'Content-Type': 'application/json', ...(init?.headers || {}) },
    ...init,
  })
  if (!res.ok) {
    throw new Error(`API ${res.status} ${await res.text().catch(() => '')}`)
  }
  return res.json()
}

export function get<T>(path: string): Promise<T> {
  return apiRequest<T>(path)
}

export interface Overview {
  total_strategies_discovered: number
  strategies_being_evaluated: number
  out_of_sample_validated: number
  independently_replicated: number
  economically_viable: number
  paper_trading_candidates: number
  total_experiments: number
  campaigns: number
  campaigns_by_status: Record<string, number>
  lifecycle: Record<string, number>
}

export interface StrategySummary {
  strategy_id: string
  strategy_name: string
  strategy_family: string
  instruments: string[]
  validation_stage: string
  oos_ic: number | null
  adj_p: number | null
  annualised_return: number | null
  sharpe_ratio: number | null
  sortino_ratio: number | null
  max_drawdown: number | null
  win_rate: number | null
  turnover: number | null
  capacity: number | null
  last_evaluated: string | null
  data_source: string | null
}

export interface StrategyDetail {
  strategy_id: string
  title: string
  description: string | null
  economic_rationale: string | null
  mechanism: string | null
  instruments: string[]
  data_sources: string[]
  independent_variables: string[]
  dependent_variables: string[]
  expected_relationship: string | null
  prediction_horizon: string | null
  required_data: string | null
  proposed_statistical_test: string | null
  null_hypothesis: string | null
  alternative_hypothesis: string | null
  confounding_variables: string[]
  known_limitations: string | null
  success_criteria: string | null
  entry_conditions: string | null
  exit_conditions: string | null
  position_sizing: string | null
  stop_loss: number | null
  take_profit: number | null
  direction: string | null
  rebalance_frequency: string | null
  status: string
  created_timestamp: string
  validation_history: any[]
}

export interface StrategyPerformance {
  strategy_id: string
  metrics: Record<string, any>
  equity_curve: Array<{ date: string; equity: number }>
}

export interface ValidationDetail {
  strategy_id: string
  current_stage: string
  stages: string[]
  failed_gates: string[]
  outstanding_requirements: string[]
}

export interface Comparison {
  strategies: Array<{ strategy_id: string; title: string | null; status: string | null; instruments: string[] }>
  correlation_matrix: Record<string, any>
}

export interface Campaign {
  campaign_id: string
  name: string
  objective: string
  instruments: string[]
  status: string
  created_timestamp: string | null
}

export interface Experiment {
  experiment_id: string
  hypothesis_id: string
  conclusion: string
  created_timestamp: string | null
  sample_size: number | null
  p_value: number | null
  adjusted_significance: number | null
}

export interface ProviderHealth {
  [provider: string]: { healthy: boolean; message: string }
}

export interface DataHealth {
  generated_at: string
  providers: ProviderHealth
}

export async function fetchOverview(): Promise<Overview> {
  return get<Overview>('/dashboard/overview')
}

export async function fetchStrategies(params?: {
  family?: string
  instrument?: string
  stage?: string
  search?: string
  page?: number
  page_size?: number
}): Promise<StrategySummary[]> {
  const qs = new URLSearchParams()
  if (params?.family) qs.set('family', params.family)
  if (params?.instrument) qs.set('instrument', params.instrument)
  if (params?.stage) qs.set('stage', params.stage)
  if (params?.search) qs.set('search', params.search)
  if (params?.page) qs.set('page', String(params.page))
  if (params?.page_size) qs.set('page_size', String(params.page_size))
  return get<StrategySummary[]>(`/strategies?${qs.toString()}`)
}

export async function fetchStrategy(id: string): Promise<StrategyDetail> {
  return get<StrategyDetail>(`/strategies/${encodeURIComponent(id)}`)
}

export async function fetchStrategyPerformance(id: string): Promise<StrategyPerformance> {
  return get<StrategyPerformance>(`/strategies/${encodeURIComponent(id)}/performance`)
}

export async function fetchStrategyTrades(id: string): Promise<any[]> {
  return get<any[]>(`/strategies/${encodeURIComponent(id)}/trades`)
}

export async function fetchStrategyValidation(id: string): Promise<ValidationDetail> {
  return get<ValidationDetail>(`/strategies/${encodeURIComponent(id)}/validation`)
}

export async function fetchCompare(ids: string): Promise<Comparison> {
  return get<Comparison>(`/strategies/compare?strategy_ids=${encodeURIComponent(ids)}`)
}

export async function fetchCampaigns(): Promise<Campaign[]> {
  return get<Campaign[]>('/research/campaigns')
}

export async function fetchExperiments(): Promise<Experiment[]> {
  return get<Experiment[]>('/research/experiments')
}

export async function fetchDataHealth(): Promise<DataHealth> {
  return get<DataHealth>('/data/health')
}
