import { ArrowUpRight } from 'lucide-react'
import { Route } from './SiteShell'

export default function HeroCtaGroup({ onNavigate }: { onNavigate: (route: Route) => void }) {
  return <div className="tathya-hero-actions"><button type="button" className="tathya-button tathya-button-primary" onClick={() => onNavigate('analyze')}>Analyze a claim <ArrowUpRight size={17} /></button><button type="button" className="tathya-button tathya-button-secondary" onClick={() => onNavigate('methodology')}>Explore methodology</button><button type="button" className="tathya-button tathya-button-quiet" onClick={() => onNavigate('results')}>View research results <ArrowUpRight size={15} /></button></div>
}
