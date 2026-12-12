# Tathya Frontend Implementation

## Delivered surface

The frontend now presents a coherent Tathya research product across the routes:
Overview, Analyze, History, Methodology, Results, and Research & Ethics. The shared shell
uses the Tathya mark and tagline, while page content distinguishes implemented
PHEME text classification from planned evidence, image, OCR, video, and URL
branches.

## Components

- `EvidenceConstellationHero`: scroll-driven desktop constellation and static
  accessible summary.
- `ClaimNode`, `EvidenceNode`, `VerificationStage`: reusable research-architecture primitives.
- `ModalitySelector`: keyboard-accessible modality status controls.
- `HeroCtaGroup`: analyzer, methodology, and results CTAs.
- `ResearchWorkflowTimeline`: mobile stage fallback.
- `ReducedMotionHero`: reduced-motion/static explanation.
- `EthicsPage`: dataset-license, privacy, abstention, provenance, and deployment guardrails.

## Data and safety

Research metric cards read only from `frontend/src/data/research-results.json`.
The frontend does not enable live retrieval, modify backend contracts, train
models, or claim autonomous fact-checking. User-provided analyzer text continues
to render as React text nodes and is not injected as HTML.

The hero includes a scroll progress indicator, a desktop constellation, a mobile
workflow timeline, and a reduced-motion static sequence. The ethics route is
linked from the footer so the privacy and deployment boundary remains reachable
without crowding the primary research navigation.

## Media fallback

Higgsfield generation was attempted through the connected tools but rejected by
the current free-plan workspace. Local authored SVGs under
`frontend/public/images/tathya/` provide deterministic
poster, texture, modality, methodology, empty-state, and social-preview artwork.
No runtime generation or API key is required. A future video can be added behind
the same poster/reduced-motion fallback without changing the page contract.

