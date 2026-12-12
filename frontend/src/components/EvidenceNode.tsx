type EvidenceNodeProps = { source: string; category: string; relation: string; timestamp: string; confidence: string; warning?: boolean }

export default function EvidenceNode({ source, category, relation, timestamp, confidence, warning = false }: EvidenceNodeProps) {
  return <div className={`tathya-evidence-card ${warning ? 'is-contradiction' : ''}`}><div className="tathya-evidence-card-top"><span>{category}</span><span className="tathya-evidence-dot" /></div><strong>{source}</strong><div className="tathya-evidence-meta"><span>{timestamp}</span><span>{relation}</span></div><small>{confidence}</small></div>
}
