# Tathya Frontend Implementation

## Delivered surface

The frontend now presents a coherent Tathya research product across the existing
routes: Overview, Analyze, History, Methodology, and Results. The shared shell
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

## Data and safety

Research metric cards read only from `frontend/src/data/research-results.json`.
The frontend does not enable live retrieval, modify backend contracts, train
models, or claim autonomous fact-checking. User-provided analyzer text continues
to render as React text nodes and is not injected as HTML.

## Media fallback

Higgsfield was not available through the connected tools during implementation.
Local authored SVGs under `frontend/public/images/tathya/` provide deterministic
poster, texture, modality, methodology, empty-state, and social-preview artwork.
No runtime generation or API key is required. A future video can be added behind
the same poster/reduced-motion fallback without changing the page contract.

