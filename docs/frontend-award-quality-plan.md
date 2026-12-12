# Award-Quality Frontend Plan

## Visual direction

Create a calm, editorial India-first research instrument: deep ink, warm paper,
saffron/indigo signal accents, restrained green/red status colors, and generous
space for evidence and uncertainty. The interface should feel rigorous rather
than sensational. A clear “probabilistic model signal” label belongs beside all
classification outputs.

## Color and typography

- Ink: near-black navy for primary text and navigation.
- Paper: warm off-white background with white cards.
- Indigo: primary interactive and research-data accent.
- Saffron: India/context accent, never a truth-positive color.
- Amber: warnings, low confidence, calibration concerns.
- Green/red: reserved for validated evidence states, not raw classifier labels.
- Use a readable sans-serif for UI and a restrained display face for page titles;
  preserve high contrast and avoid text-as-decoration.

## Page hierarchy

1. Overview: purpose, current research status, limitations, sample workflow.
2. Analyze: multimodal input composer and transparent processing state.
3. Results: verdict/signal, confidence, abstention, evidence, citations.
4. Research dashboard: model comparisons, confusion matrix, calibration, event
   and domain generalization.
5. Dataset explorer: dataset cards, licenses, splits, label distributions,
   provenance, and missing-data states.
6. Methodology: architecture, preprocessing, leakage controls, metrics, limits.
7. Error analysis: representative failures, per-class recall, event shift,
   calibration failures, and human-review prompts.

## Motion system

Use short opacity/position transitions for navigation and progressive disclosure.
Animate evidence timelines and charts only when it improves comprehension. Honor
`prefers-reduced-motion`, avoid looping decorative motion, and never animate a
confidence score as though it is becoming more certain.

## Component system

Build typed components for `SourceCard`, `EvidenceTimeline`, `CitationPanel`,
`UncertaintyBadge`, `AbstentionState`, `MediaDropzone`, `OCRPreview`,
`KeyframeStrip`, `ModelMetricCard`, `ConfusionMatrix`, `CalibrationChart`,
`DatasetCard`, `StatusBanner`, and `ResearchDisclosure`. Every component needs
loading, empty, error, unsupported, and privacy states where applicable.

## Data visualization system

Use verified JSON only. Provide accessible table alternatives for every chart.
Support interactive confusion-matrix cells, event/domain filters, per-class
recall views, reliability diagrams, macro/weighted metric toggles, and explicit
“not available” labels when a class is absent. Never render a missing metric as
zero. Show dataset, split, model version, and artifact date beside research
metrics.

## Multimodal input flow

1. Select modality: text, image, image-with-text, video, or social URL.
2. Explain accepted formats, privacy/storage policy, and unsupported cases.
3. Show local preprocessing: OCR language, keyframes, transcript status, URL
   fetch policy, and confidence in extraction.
4. Show modality-specific output before any fusion.
5. Show evidence and citation state separately from model signal.
6. Show uncertainty, abstention, and human-review recommendation.
7. Preserve a reproducible analysis record without exposing raw sensitive media
   by default.

## Evidence display

Evidence cards must include source name/domain, publication/retrieval time,
language, excerpt, source approval status, evidence role, and citation ID. A
missing or unapproved source should produce a visible “not verified” state. The
frontend must not imply that a PHEME classifier result is evidence.

## Research metrics display

Lead with macro F1, per-class recall, calibration error, held-out event results,
and abstention coverage/risk. Include sample sizes and split boundaries. Keep the
low PHEME final score and calibration warning visible in the research view.

## Accessibility and responsive behavior

- Keyboard-complete navigation with visible focus rings.
- Semantic headings, landmarks, labels, live regions, and screen-reader chart
  summaries.
- WCAG AA contrast, no color-only encoding, and captions/transcript alternatives.
- Touch targets at least 44px; tables collapse to cards without losing labels.
- Mobile layout prioritizes analyzer, uncertainty, and evidence; secondary
  research details remain accessible below.
- Test at narrow mobile, tablet, desktop, zoom 200%, dark mode, and reduced motion.

## Screenshot requirements for the paper

Capture the overview, text analysis with uncertainty, evidence/citation view,
model comparison, interactive confusion matrix, error analysis, and methodology
pages. Screenshots must use verified data, include visible version/split context,
avoid personal user content, and be reproducible from a documented route/state.

## Manual visual review checklist

- [ ] No fake prediction, evidence, metric, citation, or source domain.
- [ ] Every confidence display says what it measures and what it does not mean.
- [ ] Unsupported modality states are polished and honest.
- [ ] Hindi, Hinglish, Romanized Hindi, and English labels fit at mobile widths.
- [ ] Loading and error states preserve context and provide recovery.
- [ ] Reduced-motion and keyboard behavior verified.
- [ ] Charts have text/table equivalents and correct empty/null handling.
- [ ] Research screenshots contain no secrets, raw private text, or unlicensed media.
- [ ] Backend/API version and model artifact are visible where claims are made.
- [ ] A human reviewer approves the final screenshots before paper submission.

