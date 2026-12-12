type ClaimNodeProps = { claim?: string; compact?: boolean }

export default function ClaimNode({ claim = 'A claim deserves more than a label.', compact = false }: ClaimNodeProps) {
  return <div className={`tathya-claim-node ${compact ? 'is-compact' : ''}`}><div className="tathya-claim-mark"><img src="/brand/tathya-mark-transparent.png" alt="Tathya mark" /></div><span className="tathya-node-kicker">claim received</span><strong>“{claim}”</strong><small>Decompose · compare · contextualize</small></div>
}
