import { useRef, useState } from 'react'
import { motion, useMotionValueEvent, useReducedMotion, useScroll, useSpring } from 'framer-motion'
import { ArrowUpRight, Check, ChevronDown, CircleAlert, FileText, Image, Link2, Play, Sparkles } from 'lucide-react'
import { Route } from './SiteShell'

type Modality = 'text' | 'image' | 'video' | 'url'
type Stage = { kicker: string; title: string; detail: string }

const stages: Stage[] = [
  { kicker: '01 / received', title: 'A claim enters the room.', detail: 'Tathya keeps the input visible before it begins to interpret.' },
  { kicker: '02 / decomposed', title: 'The claim is extracted and separated.', detail: 'Claims, entities, dates, and signals become inspectable parts—not a black box.' },
  { kicker: '03 / multimodal', title: 'Each modality gets its own path.', detail: 'Text is implemented today. Image, video, and URL paths are shown as research phases.' },
  { kicker: '04 / grounded', title: 'Evidence can connect back to the claim.', detail: 'Source relationships are represented here as a workflow illustration, not live citations.' },
  { kicker: '05 / contextual', title: 'Time and context change the reading.', detail: 'A source is not just a link; it carries language, date, provenance, and uncertainty.' },
  { kicker: '06 / reviewed', title: 'The result stays human-readable.', detail: 'Support, contradiction, and abstention remain visible before a person decides what to do next.' },
]

const modalityCopy: Record<Modality, { label: string; description: string; status: string }> = {
  text: { label: 'Text', description: 'Implemented PHEME text classifier with a real analyzer route.', status: 'Available now' },
  image: { label: 'Image', description: 'Image understanding and OCR are planned as separate research baselines.', status: 'Next research phase' },
  video: { label: 'Video', description: 'Keyframes and audio transcription are planned as separate research baselines.', status: 'Next research phase' },
  url: { label: 'URL', description: 'Live retrieval is disabled. Source-policy and URL analysis remain planned.', status: 'Next research phase' },
}

const nodePositions = [
  { x: '8%', y: '14%', type: 'source' }, { x: '76%', y: '12%', type: 'source' },
  { x: '82%', y: '47%', type: 'context' }, { x: '10%', y: '62%', type: 'warning' },
]

function ModalityIcon({ modality }: { modality: Modality }) {
  if (modality === 'image') return <Image size={18} aria-hidden="true" />
  if (modality === 'video') return <Play size={18} aria-hidden="true" />
  if (modality === 'url') return <Link2 size={18} aria-hidden="true" />
  return <FileText size={18} aria-hidden="true" />
}

function ModalitySelector({ active, onSelect }: { active: Modality; onSelect: (modality: Modality) => void }) {
  return <div className="tathya-modalities" aria-label="Research modality status">{(Object.keys(modalityCopy) as Modality[]).map(modality => {
    const item = modalityCopy[modality]
    return <button key={modality} type="button" className={`tathya-modality ${active === modality ? 'is-active' : ''}`} onClick={() => onSelect(modality)} aria-pressed={active === modality}>
      <span className="tathya-modality-icon"><ModalityIcon modality={modality} /></span><span><strong>{item.label}</strong><small>{modality === 'text' ? 'Implemented' : 'Research phase'}</small></span>
    </button>
  })}</div>
}

function EvidenceCard({ index, compact = false }: { index: number; compact?: boolean }) {
  const cards = [
    { source: 'Research corpus', category: 'Offline evidence', time: 'Timestamped', relation: 'supports', confidence: 'review required' },
    { source: 'Context record', category: 'Event signal', time: 'Temporal layer', relation: 'context', confidence: 'not a citation' },
    { source: 'Human review', category: 'Decision gate', time: 'After model', relation: 'abstain', confidence: 'uncertainty visible' },
    { source: 'Contradiction signal', category: 'Entailment check', time: 'Compare claims', relation: 'contradicts', confidence: 'review required' },
  ]
  const card = cards[index % cards.length]
  return <div className={`tathya-evidence-card ${compact ? 'is-compact' : ''} ${card.relation === 'contradicts' ? 'is-contradiction' : ''}`}><div className="tathya-evidence-card-top"><span>{card.category}</span><span className="tathya-evidence-dot" /></div><strong>{card.source}</strong><div className="tathya-evidence-meta"><span>{card.time}</span><span>{card.relation}</span></div><small>{card.confidence}</small></div>
}

export default function EvidenceConstellationHero({ onNavigate }: { onNavigate: (route: Route) => void }) {
  const sectionRef = useRef<HTMLElement>(null)
  const shouldReduceMotion = useReducedMotion()
  const { scrollYProgress } = useScroll({ target: sectionRef, offset: ['start start', 'end end'] })
  const smoothProgress = useSpring(scrollYProgress, { stiffness: 90, damping: 24, restDelta: 0.001 })
  const [stageIndex, setStageIndex] = useState(0)
  const [activeModality, setActiveModality] = useState<Modality>('text')
  useMotionValueEvent(smoothProgress, 'change', value => { if (!shouldReduceMotion) setStageIndex(Math.min(stages.length - 1, Math.floor(value * stages.length))) })
  const stage = stages[stageIndex]
  const activeStatus = modalityCopy[activeModality]

  return <section ref={sectionRef} className="tathya-hero" aria-labelledby="tathya-hero-title">
    <div className="tathya-hero-sticky"><div className="tathya-hero-shell">
      <div className="tathya-hero-copy">
        <div className="tathya-brand-lockup"><img src="/brand/tathya-mark-transparent.png" alt="" /><span>Tathya</span><span className="tathya-lockup-rule" /><span>Evidence. Context. Clarity.</span></div>
        <p className="tathya-eyebrow"><Sparkles size={14} aria-hidden="true" /> Research workflow illustration</p>
        <h1 id="tathya-hero-title">See the claim.<br /><em>Follow the context.</em></h1>
        <p className="tathya-hero-intro">An India-first research prototype for tracing how text, images, video, URLs, evidence, and uncertainty can meet in one accountable workflow.</p>
        <div className="tathya-hero-actions"><button type="button" className="tathya-button tathya-button-primary" onClick={() => onNavigate('analyze')}>Analyze a claim <ArrowUpRight size={17} /></button><button type="button" className="tathya-button tathya-button-secondary" onClick={() => onNavigate('methodology')}>Explore methodology</button></div>
        <button type="button" className="tathya-scroll-cue" onClick={() => sectionRef.current?.scrollIntoView({ behavior: shouldReduceMotion ? 'auto' : 'smooth' })}><ChevronDown size={16} /> Scroll to explore</button>
        <p className="tathya-hero-disclaimer">Model probabilities are not factual truth probabilities. The constellation is a research workflow illustration, not live verification.</p>
      </div>
      <div className="tathya-constellation-wrap" aria-label="Interactive evidence constellation">
        <div className="tathya-constellation-meta"><span>{stage.kicker}</span><span>Illustrative workflow</span></div>
        <div className="tathya-constellation" role="img" aria-label={`Stage ${stageIndex + 1}: ${stage.title} ${stage.detail}`}>
          <svg className="tathya-connectors" viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true"><motion.path d="M14 20 C31 26, 35 40, 50 50 S70 29, 84 18" pathLength="1" style={{ pathLength: shouldReduceMotion ? 1 : smoothProgress }} /><motion.path d="M16 68 C29 63, 37 56, 50 50 S67 55, 84 50" pathLength="1" style={{ pathLength: shouldReduceMotion ? 1 : smoothProgress }} /><motion.path d="M50 50 C50 64, 55 70, 67 82" pathLength="1" style={{ pathLength: shouldReduceMotion ? 1 : smoothProgress }} /></svg>
          {nodePositions.map((node, index) => <motion.div key={node.x + node.y} className={`tathya-orbit-node ${node.type}`} style={{ left: node.x, top: node.y }} animate={shouldReduceMotion ? undefined : { y: [0, index % 2 ? -5 : 5, 0] }} transition={{ duration: 5 + index, repeat: Infinity, ease: 'easeInOut' }}><span className="tathya-node-kicker">{index === 3 ? 'review' : 'source'}</span><strong>{index === 3 ? 'Human review' : index === 2 ? 'Timeline' : 'Evidence'}</strong><small>{index === 3 ? 'abstention gate' : index === 2 ? 'context layer' : 'research corpus'}</small></motion.div>)}
          <motion.div className="tathya-claim-node" animate={shouldReduceMotion ? undefined : { scale: [1, 1.02, 1] }} transition={{ duration: 4, repeat: Infinity, ease: 'easeInOut' }}><div className="tathya-claim-mark"><img src="/brand/tathya-mark-transparent.png" alt="Tathya mark" /></div><span className="tathya-node-kicker">claim received</span><strong>“A claim deserves more than a label.”</strong><small>Decompose · compare · contextualize</small></motion.div>
          <div className="tathya-evidence-stack"><EvidenceCard index={stageIndex} /><EvidenceCard index={stageIndex + 1} compact /></div><div className="tathya-constellation-caption"><span className="tathya-caption-marker" /> Research workflow illustration · no live sources shown</div>
        </div>
        <div className="tathya-stage-copy"><span>{stage.kicker}</span><h2>{stage.title}</h2><p>{stage.detail}</p></div>
        <div className="tathya-mobile-timeline" aria-label="Research workflow stages">{stages.map((item, index) => <div key={item.kicker} className={index === stageIndex ? 'is-current' : ''}><span>{String(index + 1).padStart(2, '0')}</span><div><strong>{item.title}</strong><small>{item.detail}</small></div></div>)}</div>
        <ModalitySelector active={activeModality} onSelect={setActiveModality} />
        <div className={`tathya-modality-status ${activeModality === 'text' ? 'is-implemented' : 'is-next'}`} role="status"><span className="tathya-status-icon">{activeModality === 'text' ? <Check size={15} /> : <CircleAlert size={15} />}</span><span><strong>{activeStatus.status}</strong> · {activeStatus.description}</span>{activeModality === 'text' && <button type="button" onClick={() => onNavigate('analyze')}>Open analyzer <ArrowUpRight size={14} /></button>}</div>
      </div>
    </div><div className="tathya-screen-reader-summary">Tathya receives a claim, extracts its parts, keeps text, image, video, and URL modalities separate, connects approved evidence, adds context and timeline information, and ends with an uncertain result and a human-review gate. Text analysis is implemented. Image, video, and URL analysis are next research phases.</div></div>
    <div className="tathya-stage-rail" aria-hidden="true">{stages.map((item, index) => <span key={item.kicker} className={index === stageIndex ? 'is-current' : ''}>{String(index + 1).padStart(2, '0')}</span>)}</div>
  </section>
}

