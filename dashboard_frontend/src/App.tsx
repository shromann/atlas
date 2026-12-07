import { BrowserRouter, Routes, Route } from 'react-router-dom'
import { Layout } from './components/layout'
import OverviewPage from './pages/Overview'
import StrategiesPage from './pages/Strategies'
import StrategyDetailPage from './pages/StrategyDetail'
import ComparePage from './pages/Compare'
import PortfolioPage from './pages/Portfolio'
import ValidationPage from './pages/Validation'
import ActivityPage from './pages/Activity'
import DataHealthPage from './pages/DataHealth'

export default function App() {
  return (
    <BrowserRouter>
      <Layout>
        <Routes>
          <Route path="/" element={<OverviewPage />} />
          <Route path="/strategies" element={<StrategiesPage />} />
          <Route path="/strategies/:id" element={<StrategyDetailPage />} />
          <Route path="/compare" element={<ComparePage />} />
          <Route path="/portfolio" element={<PortfolioPage />} />
          <Route path="/validation" element={<ValidationPage />} />
          <Route path="/activity" element={<ActivityPage />} />
          <Route path="/data-health" element={<DataHealthPage />} />
        </Routes>
      </Layout>
    </BrowserRouter>
  )
}
