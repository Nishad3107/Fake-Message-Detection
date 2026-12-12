import { Route } from './SiteShell'

export default function ReducedMotionHero({ onNavigate }: { onNavigate: (route: Route) => void }) {
  return <div className="tathya-reduced-motion-card"><span className="tathya-node-kicker">Accessible static view</span><h2>Claim → Extraction → Evidence → Context → Human review</h2><p>The animated constellation is paused. The research architecture remains available as a readable sequence, with text analysis implemented and image, video, and URL analysis marked as future work.</p><button type="button" className="tathya-button tathya-button-primary" onClick={() => onNavigate('methodology')}>Read the methodology</button></div>
}
