# Video demonstration plan (4–5 minutes)

**0:00–0:30 — Introduction.** Show title and repository. Explain FER2013 seven-class goal and Task 2/3 scope.

**0:30–1:05 — Dataset and safeguards.** Show folder layout and split artifact. Explain train/validation split, fixed class order, and test set reservation.

**1:05–1:50 — Experiments.** Show the shared config and four isolated ablations. Explain that each changes one strategy and results must come from saved run records.

**1:50–2:35 — Results.** Show generated comparison CSV/table and validation charts only after actual local runs. Explain macro-F1 selection and validation-loss tie-break; do not invent values.

**2:35–3:05 — Final evaluation boundary.** Show the explicit evaluation command and actual saved report if run. State that test results were generated only after selection freeze.

**3:05–4:25 — Live webcam demonstration.** Start webcam, face camera, show at least two naturally changed expressions (for example smile, then neutral or surprised), point out face box, predicted label, confidence bars and FPS. Avoid claiming model correctness from a single person.

**4:25–4:45 — Close.** Summarize limitations: small/noisy FER images, class imbalance and webcam lighting/domain shift. Stop application with Q.

Record the actual screen and narration. Do not imply recording, webcam use or model results occurred before they do.
