import { FileText, Image, Link2, Play } from 'lucide-react'

export type Modality = 'text' | 'image' | 'video' | 'url'
export const modalityCopy: Record<Modality, { label: string; description: string; status: string }> = {
  text: { label: 'Text', description: 'Implemented PHEME text classifier with a real analyzer route.', status: 'Available now' },
  image: { label: 'Image', description: 'Image understanding and OCR are planned as separate research baselines.', status: 'Next research phase' },
  video: { label: 'Video', description: 'Keyframes and audio transcription are planned as separate research baselines.', status: 'Next research phase' },
  url: { label: 'URL', description: 'Live retrieval is disabled. Source-policy and URL analysis remain planned.', status: 'Next research phase' },
}

function Icon({ modality }: { modality: Modality }) {
  if (modality === 'image') return <Image size={18} aria-hidden="true" />
  if (modality === 'video') return <Play size={18} aria-hidden="true" />
  if (modality === 'url') return <Link2 size={18} aria-hidden="true" />
  return <FileText size={18} aria-hidden="true" />
}

export default function ModalitySelector({ active, onSelect }: { active: Modality; onSelect: (modality: Modality) => void }) {
  return <div className="tathya-modalities" aria-label="Research modality status">{(Object.keys(modalityCopy) as Modality[]).map(modality => <button key={modality} type="button" className={`tathya-modality ${active === modality ? 'is-active' : ''}`} onClick={() => onSelect(modality)} aria-pressed={active === modality}><span className="tathya-modality-icon"><Icon modality={modality} /></span><span><strong>{modalityCopy[modality].label}</strong><small>{modality === 'text' ? 'Implemented' : 'Research phase'}</small></span></button>)}</div>
}
