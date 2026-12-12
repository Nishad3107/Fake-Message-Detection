import { VerificationStageData } from './VerificationStage'

export default function ResearchWorkflowTimeline({ stages, currentIndex = 0 }: { stages: VerificationStageData[]; currentIndex?: number }) {
  return <div className="tathya-mobile-timeline" aria-label="Research workflow stages">{stages.map((item, index) => <div key={item.kicker} className={index === currentIndex ? 'is-current' : ''}><span>{String(index + 1).padStart(2, '0')}</span><div><strong>{item.title}</strong><small>{item.detail}</small></div></div>)}</div>
}
