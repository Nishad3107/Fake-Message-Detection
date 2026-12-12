export type VerificationStageData = { kicker: string; title: string; detail: string }

export default function VerificationStage({ stage }: { stage: VerificationStageData }) {
  return <div className="tathya-stage-copy"><span>{stage.kicker}</span><h2>{stage.title}</h2><p>{stage.detail}</p></div>
}
