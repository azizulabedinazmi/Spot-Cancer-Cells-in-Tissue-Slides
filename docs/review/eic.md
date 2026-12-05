## Journal-Fit Review Report

### Reviewer Identity
Senior computational-pathology researcher with associate-editor experience (patch- and slide-level metastasis detection, explainability evaluation). Target: arXiv preprint (cs.CV / q-bio.QM). No venue is confirmed, so criteria are field-general (criteria_binding_unavailable).

### Overall Recommendation
Major Revision

### Confidence Score
4 (within area; I did not re-run code, and I left the statistical machinery to the methodology seat)

Confidence is an uncertainty/scope disclosure only.

### Calibration Status
`NOT_CALIBRATED`

### Criterion-Bound Judgements
| Dimension / criterion | Criterion source | Judgement | Evidence anchors | Rationale | Uncertainty or scope limit | Decision bearing? |
|---|---|---|---|---|---|---|
| Originality vs saliency-check / occlusion literature | Field-general (card focus 1) | PARTLY_MEETS | text: Sec 2 "Explanations and their checks" paragraph, l.143-147; absence: Sec 2 — expected perturbation/occlusion and faithfulness-metric literature; checked main.tex Sec 1-2, references.bib | Using the PCam label rule as a known ground-truth region is a neat, cheap design. The broader message (saliency appearance does not equal decision dependence; check with interventions) is already established and is not positioned against that work | Prior PCam-specific context analyses may exist in Kaggle forums that I could not check | yes: framing of main contribution |
| Claim–evidence alignment (title, abstract) | Field-general (card focus 3) | DOES_NOT_MEET | text: title l.24 "Relies on Context Outside the Label Window"; text: abstract l.57 "predict the centre label mostly from surrounding tissue" | Occlusion shows that context is *sufficient*. It does not show that the model *relies* on it in preference to the centre, because centre and context are strongly correlated (contiguous tumour) | none identified | yes |
| Significance of Kaggle overlap finding | Field-general (card focus 2) | PARTLY_MEETS | text: Sec 5.4 l.363-378; table: Tab. kaggle | The hash-based provenance mapping is a useful, verifiable fact. The selection-rule comparison built on it is confounded and does not belong in the abstract as framed | Whether the public=val / private=test mapping is already known in the community is unverified | yes: abstract scope |
| Structural coherence | Field-general | PARTLY_MEETS | text: Sec 1 Contributions l.99-116 | Three loosely coupled papers in one (recipe, explanation probe, Kaggle forensics). The recipe is the least novel part but leads the abstract | none identified | no |
| Reproducibility / openness | Field-general | EXCEEDS | text: Appendix A l.445-453 "every number in this paper are rebuilt from those files" | Numbers are macro-generated from run artefacts. Configs, logs and predictions are released | Not re-executed by me | no |

### Summary Assessment
The manuscript fine-tunes ConvNeXt-T and EfficientNet-B2 on PCam (test AUC 0.9734 ± 0.0036 over 3 seeds; 4-model ensemble 0.9770). It then uses PCam's centre-window label rule to probe where the models look. Hiding the 32×32 window costs only 0.016 / 0.006 AUC, and showing the window alone drops AUC to 0.831 / 0.795. Grad-CAM centre mass is near-uniform for ConvNeXt (0.131) but centre-concentrated for EfficientNet (0.187). The paper also shows by byte hashes that the Kaggle competition test set is PCam validation + test, with public = validation and private = test.

The engineering and transparency are good, and the label-window idea is a neat, cheap probe. The originality is narrower than the framing suggests, though. That saliency maps can look plausible without reflecting what the decision depends on, and that perturbation tests should check them, is established in the general-vision and medical-imaging literature, and none of the perturbation/faithfulness strand is cited. More important, the headline wording ("relies on context") goes beyond what the occlusion design can show: sufficiency of context is not reliance on context when tumour is spatially contiguous. The Kaggle section is a substantive forensic note. Its causal claim about selection splits, however, is confounded by training data, schedule and ensemble size. With reframed claims, one disentangling experiment and repositioned related work, this would be a useful, well-documented arXiv note.

### Strengths
1. **Ground-truth region from the label definition**: the probe uses a region the dataset itself defines as label-bearing, so it does not depend on annotator-drawn masks. | Evidence Anchor: text: Sec 1 l.94-95 "PCam has a property that makes this question \emph{testable}"
2. **Honest scoping of statistics and confounds**: the paper states that patch bootstraps ignore slide correlation, that single-seed ablations sit within seed spread, and that Kaggle comparisons mix schedule and split. | Evidence Anchor: text: Sec 5.2 l.291 "we do not claim that either choice matters at this scale"
3. **Verifiable Kaggle provenance**: an exact-hash mapping is reproduced to within 0.0001 AUC against the leaderboard, which explains why the public leaderboard is uninformative. | Evidence Anchor: text: Sec 5.4 l.366-367 "reproduces the leaderboard"
4. **Full reproducibility chain**: all numbers are macros generated from run artefacts. | Evidence Anchor: text: Appendix A l.448-450

### Weaknesses
1. **W1 — "Relies on context" conflates sufficiency with reliance (title, abstract, Contributions bullet 2, Conclusion).** Window-hidden AUC 0.957 shows the context *alone suffices* to predict the label. Tumour is contiguous at 10×, so in almost every positive patch tumour also lies outside the window. The probe therefore cannot tell "uses context instead of centre" apart from "uses centre and context redundantly". The 0.016 drop for ConvNeXt shows the centre does contribute. The window-only result (0.831) is, by the authors' own argument (l.194-195), a lower bound under heavy distribution shift (8/9 of the patch replaced), so it cannot establish that the centre is a weak signal. *Fix:* (a) Retitle and reword to sufficiency language, e.g. "...Can Be Predicted Without the Label Window", and replace "mostly from surrounding tissue" (l.57) and "largely" (l.105). (b) Add one disentangling experiment. Options: a centre/context swap counterfactual, i.e. paste a tumour-positive window into a negative patch's context and vice versa, and report score shifts. Or stratify by tumour extent using the Camelyon16 masks, comparing patches with tumour confined to the window against patches whose context also contains tumour. Or train a model on the 32×32 centre alone, which measures what the centre carries without occlusion shift.
   - **Severity**: Major | **Evidence Anchor**: text: title l.24 "Relies on Context Outside the Label Window" | **Confidence**: 5 — central inferential logic, field-standard
2. **W2 — The "Grad-CAM can mislead" contrast compares two different quantities.** Grad-CAM on the intact patch attributes positive evidence. Window-hidden occlusion measures *necessity* of the window. A model that weights the centre most when it is visible can still fall back on redundant context when it is hidden. EfficientNet's pattern (centre-heavy maps, small occlusion drop) is therefore consistent with faithful maps plus redundancy, not only with misleading maps. The abstract (l.57-61) and Contributions bullet 3 (l.106-108) present the stronger reading. *Fix:* Compute Grad-CAM on the window-hidden inputs to see whether mass moves outward. Also report a perturbation-based faithfulness score (deletion/insertion curves over Grad-CAM-ranked regions) per architecture. Restate the claim as "centre-focused maps are not evidence that the decision *requires* the centre" (the abstract l.61 wording is close; make bullet 3, Discussion l.383-384 and the findings box l.75 match).
   - **Severity**: Major | **Evidence Anchor**: text: Contributions l.107-108 "the one with the more centre-focused maps depends on the window less" | **Confidence**: 4 — explainability-evaluation logic
3. **W3 — Novelty not positioned against the perturbation/faithfulness and shortcut literature.** Sec 2 cites only CAM, Grad-CAM and Adebayo et al. Occlusion sensitivity, deletion/insertion and remove-and-retrain evaluations, and the shortcut/confounder literature in medical imaging all make the paper's take-home recommendation ("pair saliency with an intervention check", l.385-386) already. Without them, a reader may take that recommendation as new. *Fix:* Add a paragraph and narrow the novelty claim to "a dataset-intrinsic ground-truth region on PCam that lets this be tested cheaply". References I am confident exist: Zeiler & Fergus, "Visualizing and Understanding Convolutional Networks", ECCV 2014 (occlusion); Samek et al., "Evaluating the Visualization of What a Deep Neural Network Has Learned", IEEE TNNLS 2017 (pixel flipping); Petsiuk, Das & Saenko, "RISE: Randomized Input Sampling for Explanation of Black-box Models", BMVC 2018 (deletion/insertion); Hooker et al., "A Benchmark for Interpretability Methods in Deep Neural Networks", NeurIPS 2019 (ROAR); Geirhos et al., "Shortcut Learning in Deep Neural Networks", Nature Machine Intelligence 2020; DeGrave, Janizek & Lee, "AI for radiographic COVID-19 detection selects shortcuts over signal", Nature Machine Intelligence 2021; Saporta et al., "Benchmarking saliency methods for chest X-ray interpretation", Nature Machine Intelligence 2022. Also search for prior PCam-specific context or centre-crop analyses, including Kaggle discussion threads; I could not verify whether any exist.
   - **Severity**: Major | **Evidence Anchor**: absence: Sec 2 Related Work — expected occlusion/perturbation-faithfulness and shortcut-learning literature; checked main.tex l.119-147 and references.bib (24 entries) | **Confidence**: 5 — literature I know directly
4. **W4 — The Kaggle selection comparison is not identified, yet it sits in the abstract.** The private-part gain (+0.0073) is attributed to "slide-disjoint validation" selection (abstract l.62-64; Contributions l.110-113). The two arms differ in at least four ways: training set (Kaggle de-duplicated 220,025 vs PCam train 262,144), schedule (6 vs 3 epochs), selection split, and ensemble size for the headline ensemble number (2 vs 4 models). The text admits two of these (l.374-375), but the abstract states the selection attribution without them. Random holdouts leaking slide identity is also well known (the paper's own source reports grouped-by-slide CV, l.133). *Fix:* Either (a) run the controlled version: same Kaggle training data and schedule, with per-epoch checkpoints scored on a slide-disjoint selector (e.g. PCam validation, which the Kaggle-trained runs never used for selection) versus the random holdout, then report the private-part AUC of the checkpoint each rule picks; or (b) remove the causal sentence from the abstract and keep Sec 5.4 as a data-provenance note. In either case, compare ensembles of equal size.
   - **Severity**: Major | **Evidence Anchor**: text: abstract l.63-64 "models selected on slide-disjoint validation beat models selected on a random holdout" | **Confidence**: 4 — design reading; per-epoch checkpoint availability unknown
5. **W5 — Architecture-level generalisation from n = 2 single-seed models.** The title says "Transfer-Learned Metastasis Detection", and Contributions bullet 3 reports a "factor of about 1.4" between architectures. Occlusion and Grad-CAM use seed 0 only, and no interval is given for the difference of window-hidden drops (0.016 vs 0.006). *Fix:* Run occlusion and the centre-mass ratio on all three ConvNeXt seeds (already trained), give a paired bootstrap CI on the drop difference, and scope the title to the two models studied.
   - **Severity**: Minor | **Evidence Anchor**: text: Contributions l.106-107 "differs by a factor of about 1.4 between two architectures" | **Confidence**: 4
6. **W6 — Discussion overreaches on the white-centre anecdote.** l.392-393 claims the occlusion probe "would have shown ... that the centre's appearance alone is a weak signal". The window-only condition is a distribution-shifted lower bound (l.194-195), so it cannot show the centre is weak. The white-centre rule is also a different intervention (relabelling, not masking). *Fix:* Soften to "would have flagged the rule as untested" or drop the counterfactual.
   - **Severity**: Minor | **Evidence Anchor**: text: Discussion l.392-393 "The occlusion probe would have shown on held-out data" | **Confidence**: 4
7. **W7 — Benchmark recipe leads the abstract and contributions despite low novelty.** Fine-tuned ImageNet ConvNeXt at about 0.97 AUC on PCam is incremental, and the only comparator is a 2018 P4M-DenseNet with foundation models excluded (l.125-127). Leading with it dilutes the paper's distinctive contribution. *Fix:* Put the occlusion/Grad-CAM finding first in the title, abstract and findings box, and move the recipe to a supporting role ("models used in this study"). Drop "checked with ... the Kaggle leaderboard" from the subtitle (l.34): the paper itself shows the leaderboard is not independent evidence (l.221-222).
   - **Severity**: Minor | **Evidence Anchor**: text: abstract l.52-54 "ConvNeXt-Tiny reaches an AUC of" | **Confidence**: 4

### Detailed Comments

#### Journal Fit
Fits arXiv cs.CV / q-bio.QM as a short empirical note. For a later journal (e.g. a computational-pathology or medical-image-analysis venue), W1–W4 would need to be addressed, plus at least one external test set or a slide-level analysis.

#### Originality
The label-window probe is the original element. The general lesson is not new (W3). The hash-based Kaggle provenance mapping is useful forensics. Its novelty is uncertain, because the paper itself notes the public leaderboard was already known to be contaminated (l.131-132).

#### Significance
The finding is relevant to anyone using PCam patch scores for boundary delineation or isolated-tumour-cell detection, and the Discussion (l.388-390) frames this correctly. The Kaggle overlap is substantive *as data provenance*: it shows the competition test labels are fully public and the public/private split equals val/test. As evidence about selection strategy it is a side note until W4 is fixed. I recommend keeping it, but as a provenance finding and not as a headline causal result.

#### Structural Coherence
Three threads with uneven weight. The occlusion → Grad-CAM → recommendation chain is coherent. The recipe and the Kaggle sections hang off it.

#### Title & Abstract
The title overclaims (W1, W5). The abstract is dense and numerically precise but carries the W1, W2 and W4 overstatements. The findings box (l.73-76) repeats them.

#### Conclusion
It matches the results apart from "hides it for another" (l.421), which assumes the W2 interpretation.

### Questions for Authors
1. Do the Kaggle-trained runs have per-epoch checkpoints? If so, which epoch would PCam-validation selection have picked, and what is its private-part AUC?
2. Is the Kaggle training set exactly the de-duplicated PCam training split? Please state it, since the overlap analysis reports test-side overlaps only.
3. What fraction of positive test patches have tumour confined to the label window, from the Camelyon16 masks? How does window-hidden AUC behave on that subset?
4. Under window-hidden inputs, where does EfficientNet's Grad-CAM mass go?

### Minor Issues
- l.123 and Tab. main caption: the P4M-DenseNet numbers are cited to the PCam repository. Cite the specific source (paper table or repo README) consistently.
- Grad-CAM maps are normalised to max 1 per patch (l.205). For near-zero true-negative maps this inflates noise (TN columns of Fig. cam). Report the TN ratio with that caveat, or use unnormalised mass.
- l.34 subtitle "327,680 histology patches": the models train on 262,144. Rephrase as dataset size.
