# Tathya Visual Assets

Audit/build date: 2026-12-13

Higgsfield was exposed in this session, but generation was rejected by the
workspace plan (`Requires basic plan or higher`). The frontend therefore uses
lightweight local SVG fallback assets. No stock images, external
news screenshots, real-person likenesses, copyrighted logos, fake citations, or
runtime API calls were added. The SVGs are authored project artwork and may be
replaced by manually generated Higgsfield assets later.

| Asset | Purpose | Source/tool | Dimensions | Format/optimization | Provenance/license |
|---|---|---|---|---|---|
| `frontend/public/images/tathya/hero-poster.svg` | Desktop hero poster/background fallback | Local SVG fallback | 1600×900 viewBox | SVG, no raster payload | Project-authored geometric artwork |
| `frontend/public/images/tathya/editorial-texture.svg` | Editorial brown texture fallback | Local SVG fallback | 1200×600 | SVG, no external dependency | Project-authored |
| `frontend/public/images/tathya/text-analysis.svg` | Text-analysis illustration | Local SVG fallback | 720×480 | SVG, lazy-loaded in modality card | Project-authored |
| `frontend/public/images/tathya/image-ocr.svg` | Image/OCR research-phase illustration | Local SVG fallback | 720×480 | SVG, lazy-loaded | Project-authored |
| `frontend/public/images/tathya/video-analysis.svg` | Video/keyframe research-phase illustration | Local SVG fallback | 720×480 | SVG, lazy-loaded | Project-authored |
| `frontend/public/images/tathya/url-analysis.svg` | URL/source-policy research-phase illustration | Local SVG fallback | 720×480 | SVG, lazy-loaded | Project-authored |
| `frontend/public/images/tathya/methodology-architecture.svg` | Methodology/paper architecture visual | Local SVG fallback | 1200×520 | SVG, lazy-loaded | Project-authored |
| `frontend/public/images/tathya/empty-state.svg` | Dashboard empty state | Local SVG fallback | 640×420 | SVG | Project-authored |
| `frontend/public/images/tathya/unsupported-modality.svg` | Future modality placeholder | Local SVG fallback | 640×420 | SVG | Project-authored |
| `frontend/public/images/tathya/social-preview.svg` | Presentation/social preview artwork | Local SVG fallback | 1200×630 | SVG; can be rasterized for publishing | Project-authored |
| `frontend/public/brand/tathya-mark-transparent.png` | Tathya mark in header/claim node | Supplied asset | Existing PNG | Used without modification | User-supplied project asset |
| `frontend/public/brand/tathya-mark-background.png` | Supplied contained mark alternative | Supplied asset | Existing PNG | Available for future poster work | User-supplied project asset |

## Future Higgsfield replacements

The fallback paths are stable and can be replaced one-for-one. A future
Higgsfield export should include a web poster, a short muted loop, a mobile-safe
crop, and a compressed delivery file. The visual must remain abstract/editorial
and must not add readable generated claims, source URLs, invented metrics, or
news-brand marks.

Manual step still required: enable a Higgsfield plan with image/video generation
access, generate the prompt-pack assets, review them for provenance and visual
accuracy, then copy approved exports into `frontend/public/media/tathya/` or
`frontend/public/images/tathya/` and update this manifest with hashes.

