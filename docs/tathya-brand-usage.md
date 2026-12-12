# Tathya Brand Usage

## Core identity

- Product: **Tathya**
- Tagline: **Evidence. Context. Clarity.**
- Primary voice: calm, editorial, precise, research-literate, and transparent
  about uncertainty.
- Display type: editorial serif (`DM Serif Display` with Georgia fallback).
- Body/UI type: clean sans-serif (`DM Sans` with system fallback).

## Color system

| Name | Hex | Use |
|---|---|---|
| Java Brown | `#231815` | Primary editorial canvas, deep text, central claim surface |
| Potting Soil | `#4A2E27` | Secondary surfaces, source depth, body text on light sections |
| Sceptre Red | `#4D0E12` | Primary action, contradiction/warning state, ethical-use band |
| Cerulean Blue | `#A5BCD6` | Evidence/source nodes, connectors, secondary interactive accent |
| Transparent Yellow | `#F5EFC6` | Primary highlights, light-on-dark text, selected/attention states |

Use the palette as a system rather than a decoration. Sceptre Red does not mean
“fake” by itself; contradiction or warning labels must accompany it. Cerulean
Blue does not mean “verified”; evidence nodes require explicit relation and
provenance text.

## Logo assets

- Transparent mark: `frontend/public/brand/tathya-mark-transparent.png`
- Background mark: `frontend/public/brand/tathya-mark-background.png`

The transparent mark is used in the header and central claim card. Preserve its
proportions, keep clear space around it, and do not recolor, stretch, rotate, or
place it over a busy texture. The background asset is available for poster or
static-brand compositions where a contained mark surface is required.

## Editorial rules

- Prefer “model signal”, “research workflow”, “evidence relationship”,
  “uncertainty”, and “human review”.
- Avoid “truth engine”, “guaranteed”, “real-time fact check”, “AI knows”, or
  language that implies the PHEME model proves a claim.
- Any illustrative source or evidence must say **Research workflow
  illustration** and must not look like a real citation.
- Display the statement “Model probabilities are not factual truth
  probabilities” wherever probability or confidence is introduced.
- Keep current implementation status visible for image, video, and URL paths.

## Accessibility and contrast

Use text labels with every semantic state. Do not rely on red/blue/yellow alone.
Maintain strong contrast on Java Brown and Sceptre Red, visible keyboard focus,
reduced motion, readable type at mobile widths, and text/table alternatives for
future evidence visualizations.

