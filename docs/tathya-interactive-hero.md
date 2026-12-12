# Tathya Interactive Evidence Hero

## Purpose

The homepage hero presents Tathya as an India-first research workflow:

> Evidence. Context. Clarity.

It is intentionally an architectural illustration, not a live fact-checking
surface. The central claim card, source nodes, evidence cards, timeline, and
human-review gate explain how the planned system is organized without inventing
citations, source results, or model performance.

## Implementation

- `frontend/src/components/EvidenceConstellationHero.tsx` owns the reusable
  hero, stage copy, claim node, evidence cards, modality selector, status panel,
  accessible workflow summary, and mobile timeline.
- `frontend/src/pages/LandingPage.tsx` composes the hero with research notes and
  the ethical-use band.
- `frontend/src/components/SiteShell.tsx` applies the Tathya brand to the
  shared navigation and footer.
- `frontend/src/styles.css` contains the Java Brown editorial canvas, palette,
  typography, SVG constellation styling, responsive states, and reduced-motion
  behavior.
- Logo assets are loaded from `frontend/public/brand/`.

## Scroll stages

The hero uses Framer Motion `useScroll` and `useSpring` to map scroll progress to
six stages: received, decomposed, multimodal, grounded, contextual, and reviewed.
The connector paths reveal progressively while the stage rail and copy identify
the current part of the workflow. The evidence cards are explicitly labeled as
illustrative and do not contain live source claims.

## Modality behavior

Text is marked “Available now” and links to the existing `/` hash analyzer route.
Image, video, and URL selections remain visible and interactive, but show “Next
research phase” status. URL behavior does not fetch a page and live retrieval is
not enabled. This keeps the homepage aligned with the current backend contract.

## Responsive and accessible behavior

- Desktop shows the full 2.5D/SVG constellation.
- Tablet retains the constellation with a narrower layout.
- Mobile replaces the visual constellation with a vertical workflow timeline.
- `prefers-reduced-motion` disables scroll-driven and floating animations while
  preserving the static composition and text.
- Buttons and modality nodes are native keyboard controls with visible focus
  states inherited from the shared browser behavior.
- A screen-reader summary describes the complete workflow and identifies which
  modalities are implemented versus planned.
- Meaning is not communicated through color alone; labels such as “supports”,
  “context”, “abstain”, and “Next research phase” accompany visual styling.

## Research-paper poster state

The static state at the top of the hero is suitable for a screenshot: claim
card, thin connectors, source cards, workflow label, uncertainty disclaimer,
and brand mark are all present without requiring a backend request. Use the
`prefers-reduced-motion` browser setting for a stable capture. Captures should
retain the “Research workflow illustration” label and should not be presented as
live evidence.

