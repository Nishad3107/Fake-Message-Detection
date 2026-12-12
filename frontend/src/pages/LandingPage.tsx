import { ArrowUpRight, BarChart3, Database, Image, Link2, Play, ShieldAlert, Type } from 'lucide-react'
import research from '../data/research-results.json'
import EvidenceConstellationHero from '../components/EvidenceConstellationHero'
import { Route } from '../components/SiteShell'

const researchNotes = [
  ['01', 'A real baseline', 'Frozen PHEME text research with event-level splits and reproducible reports.', Database],
  ['02', 'A wider question', 'Evidence, context, and multimodality are planned as separate measurable stages.', BarChart3],
  ['03', 'An honest interface', 'Uncertainty and unsupported modes stay visible instead of becoming product theatre.', ShieldAlert],
] as const

const modalities = [
  { name: 'Text', label: 'Available now', description: 'A real PHEME language-pattern analysis route.', icon: Type, image: '/images/tathya/text-analysis.svg', className: 'is-available' },
  { name: 'Image + OCR', label: 'Next research phase', description: 'Image understanding and script-aware OCR baselines.', icon: Image, image: '/images/tathya/image-ocr.svg', className: '' },
  { name: 'Video', label: 'Next research phase', description: 'Keyframes and audio transcription evaluated separately.', icon: Play, image: '/images/tathya/video-analysis.svg', className: '' },
  { name: 'URL', label: 'Retrieval disabled', description: 'Source policy and temporal retrieval remain gated.', icon: Link2, image: '/images/tathya/url-analysis.svg', className: '' },
]

export default function LandingPage({ onNavigate }: { onNavigate: (route: Route) => void }) {
  return <main className="tathya-page">
    <EvidenceConstellationHero onNavigate={onNavigate} />
    <section className="tathya-research-strip" aria-labelledby="research-strip-title"><div className="tathya-page-width"><div className="tathya-section-intro"><p className="tathya-eyebrow">The research record</p><h2 id="research-strip-title">Designed to make the unknown legible.</h2><p>Tathya does not collapse a complex claim into a confident-looking answer. It presents the architecture, the current baseline, and the work still to be done.</p></div><div className="tathya-note-grid">{researchNotes.map(([number, title, text, Icon]) => <article className="tathya-note-card" key={title}><span className="tathya-note-number">{number}</span><Icon size={19} aria-hidden="true" /><h3>{title}</h3><p>{text}</p></article>)}</div><div className="tathya-metric-ribbon" aria-label="Verified project metrics"><div><strong>{research.records.toLocaleString()}</strong><span>PHEME records</span></div><div><strong>{research.split.test}</strong><span>held-out test posts</span></div><div><strong>{research.final_test.macro_f1.toFixed(3)}</strong><span>final macro F1</span></div><div><strong>{research.final_test.ece.toFixed(3)}</strong><span>calibration error</span></div></div></div></section>
    <section className="tathya-modality-section" aria-labelledby="modalities-title"><div className="tathya-page-width"><div className="tathya-section-intro"><p className="tathya-eyebrow">One architecture, separate baselines</p><h2 id="modalities-title">Every input carries a different kind of uncertainty.</h2><p>Modality expansion is staged. The interface makes that boundary visible instead of implying that one model already understands everything.</p></div><div className="tathya-modality-grid">{modalities.map(({ name, label, description, icon: Icon, image, className }) => <article className={`tathya-modality-card ${className}`} key={name}><img src={image} alt="" loading="lazy" /><div className="tathya-modality-card-copy"><Icon size={18} aria-hidden="true" /><span>{label}</span><h3>{name}</h3><p>{description}</p>{name === 'Text' ? <button type="button" onClick={() => onNavigate('analyze')}>Open analyzer <ArrowUpRight size={14} /></button> : <small>Research workflow only</small>}</div></article>)}</div></div></section>
    <section className="tathya-method-band"><div className="tathya-page-width tathya-method-grid"><div><p className="tathya-eyebrow">How the pipeline is reasoned about</p><h2>Claim → Extraction → Evidence → Context → Verification status.</h2><p>Each arrow is an evaluation boundary. The current text classifier covers language patterns; the evidence and multimodal branches remain explicit future work.</p><button type="button" className="tathya-button tathya-button-primary" onClick={() => onNavigate('methodology')}>Read the methodology <ArrowUpRight size={16} /></button></div><img src="/images/tathya/methodology-architecture.svg" alt="Illustrated research workflow from claim to human review" loading="lazy" /></div></section>
    <section className="tathya-ethics-band"><div className="tathya-page-width"><ShieldAlert size={20} aria-hidden="true" /><div><p className="tathya-eyebrow">Read before you interpret</p><h2>A model signal is not a verdict.</h2><p>Probabilities describe learned language patterns. They do not establish factual truth, source credibility, or intent. Verify important claims with primary sources and human judgment.</p></div></div></section>
  </main>
}
