import { ArrowUpRight, BarChart3, Database, ShieldAlert } from 'lucide-react'
import EvidenceConstellationHero from '../components/EvidenceConstellationHero'
import { Route } from '../components/SiteShell'

const researchNotes = [
  ['01', 'A real baseline', 'Frozen PHEME text research with event-level splits and reproducible reports.', Database],
  ['02', 'A wider question', 'Evidence, context, and multimodality are planned as separate measurable stages.', BarChart3],
  ['03', 'An honest interface', 'Uncertainty and unsupported modes stay visible instead of becoming product theatre.', ShieldAlert],
] as const

export default function LandingPage({ onNavigate }: { onNavigate: (route: Route) => void }) {
  return <main className="tathya-page"><EvidenceConstellationHero onNavigate={onNavigate} /><section className="tathya-research-strip" aria-labelledby="research-strip-title"><div className="tathya-page-width"><div className="tathya-section-intro"><p className="tathya-eyebrow">The research record</p><h2 id="research-strip-title">Designed to make the unknown legible.</h2><p>Tathya does not collapse a complex claim into a confident-looking answer. It presents the architecture, the current baseline, and the work still to be done.</p></div><div className="tathya-note-grid">{researchNotes.map(([number, title, text, Icon]) => <article className="tathya-note-card" key={title}><span className="tathya-note-number">{number}</span><Icon size={19} aria-hidden="true" /><h3>{title}</h3><p>{text}</p></article>)}</div><div className="tathya-research-link"><span><strong>Current evidence base</strong> · PHEME rumor-veracity text research, with verified metrics kept in the Results view.</span><button type="button" onClick={() => onNavigate('results')}>View research results <ArrowUpRight size={15} /></button></div></div></section><section className="tathya-ethics-band"><div className="tathya-page-width"><ShieldAlert size={20} aria-hidden="true" /><div><p className="tathya-eyebrow">Read before you interpret</p><h2>A model signal is not a verdict.</h2><p>Probabilities describe learned language patterns. They do not establish factual truth, source credibility, or intent. Verify important claims with primary sources and human judgment.</p></div></div></section></main>
}
