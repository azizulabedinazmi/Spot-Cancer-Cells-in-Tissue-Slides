# Editorial decision: Major Revision

Simulated review with the academic-paper-reviewer skill (v1.11.1), run on 2026-12-05 against `paper/main.tex` at commit b8460b9.
Five role-separated seats (Journal-Fit, Methodology, Domain, Cross-disciplinary XAI, Devil's Advocate). All seats ran on the same model family (Claude Opus 5.5) in separate contexts with no access to each other's reports; this is role separation, not independent review, and errors may be correlated. No journal target was confirmed, so no venue-fit claim is made. Status: NOT_CALIBRATED.

The five reports are in this folder. All five recommend Major Revision.

## Main reasons

1. **Sufficiency is reported as reliance** (all five seats; Devil's Advocate CRITICAL C1, validated). Window-hidden AUC shows the surround is *sufficient* to predict the label. It does not show what the model *uses* when the centre is visible, because in PCam tumour in the centre and tumour in the surround are strongly correlated. The title ("relies on context") and abstract ("predict the centre label mostly from surrounding tissue") go further than the evidence.
2. **The Grad-CAM versus occlusion contrast is under-supported** (all five seats; Devil's Advocate CRITICAL C2, validated). The two models' drops (0.016 vs 0.006) come from one seed each and have no interval on their difference, while ConvNeXt seeds alone span 0.0070. A per-map overlap mean on intact inputs is being compared with a whole-test-set intervention. The centre-mass ratio measures localisation, not faithfulness, and is compared to a uniform 1/9 rather than each architecture's random-weight value.
3. **The occlusion fill leaks the hidden region** (Methodology W3, Devil's Advocate M2; checked in code). The fill is the mean colour of the whole patch, centre included, so the "lower bound" statement is not supported as written.
4. **The Kaggle comparison is a comparison of pipelines, not of selection splits** (Journal-Fit W4, Methodology W5, Devil's Advocate M5). It mixes training data (about 198k vs 262k patches), schedule, ensemble size (4 vs 2) and single Kaggle seeds.
5. **Patch-level bootstrap intervals are too narrow** (Methodology W1, Domain minor). The intervals of seeds 1 and 2 do not overlap; about 3.4k duplicate test images are resampled as independent.

## Strengths the panel agreed on

- Using PCam's label rule as a built-in evidence region is a clean, testable idea that needs no hand-drawn masks.
- The hash-based finding that the Kaggle test set is PCam validation plus test, reproduced to 0.0001 AUC, is a useful data-provenance result.
- Every number is generated from released run files; the Methodology seat re-checked every number in text, tables and `numbers.tex` against the results JSON and found no discrepancy.
- Limitations are stated plainly (seed spread, distribution shift of masks, patch-level only).

## Other findings

- False-positive reading (Domain W2): Fig. 4 does not support "dense lymphocyte clusters"; the trained maps are hot on large nuclei outside the window, and one FP is fat/fibrous tissue. The claim has no citation.
- Threshold (Domain W4): at 0.5, sensitivity is about 80% against about 98% specificity; no validation-chosen threshold is reported.
- Literature (Journal-Fit W3, Perspective W6, Domain): occlusion and faithfulness evaluation (Zeiler and Fergus; Samek et al.; RISE; ROAR; ROAD), shortcut learning (Geirhos et al.), and the CAMELYON dataset paper are missing.
- Reporting (Perspective W7, Devil's Advocate M4, Methodology minor): Fig. 5 shows ConvNeXt only; about 19% of EfficientNet maps are all-zero and silently dropped; examples are the most confident cases; Grad-CAM has no TTA; the pilot was scored on test.
- Cited facts (Domain minor): Camelyon16 slide count and the "under time constraints" wording should be checked against the source; whether UNI reports PCam should be checked.
- Stakeholders (Perspective W5): the cost of context-reliant errors falls on patients with small or isolated metastases and on negative tissue next to tumour; this is named but not measured.

## Devil's Advocate CRITICAL adjudication

| Issue | Verdict | Reason |
|---|---|---|
| C1 sufficiency reported as reliance | Validated | Four other seats raise the same point independently of wording; the occlusion design cannot separate the two. |
| C2 Grad-CAM "misleads" does not follow | Validated in part | The Grad-CAM gap itself is solid (Methodology reanalysis: 0.135 vs 0.187 on 726 shared true positives, CI [0.047, 0.058]); the occlusion side and the general wording are not. |

Neither may be resolved by silence; each must be addressed in the revision.

## Revision roadmap

Grouped by what each fix needs. The checkpoints and the PCam arrays are not in this clone, only the saved predictions in `results/`.

### A. Text only (no compute)
- A1. Retitle and reword abstract, findings box, contributions, results and conclusion from "relies on / reads the label from context" to "the surround is sufficient to predict the label".
- A2. Narrow "Grad-CAM can mislead" to an existence result for two architectures and one method; state that the ratio measures localisation, not faithfulness.
- A3. Describe the fill correctly (whole-patch mean, centre included) and drop the "lower bound" claim.
- A4. Reword the Kaggle comparison as a comparison of whole pipelines and list every confound; remove the causal reading from the abstract.
- A5. Replace the lymphocyte sentence with what the figure shows.
- A6. Add the missing literature (verified entries only) and fix any wrong cited fact.
- A7. Disclose: dropped all-zero maps, most-confident example selection, Grad-CAM without TTA, pilot scored on test, duplicate test images in the bootstrap.
- A8. Strengthen the limitations on interval width and on who bears the cost of context-reliant errors.

### B. From saved predictions (CPU, minutes)
- B1. Paired bootstrap CI on the difference of window-hidden drops between the two models.
- B2. Per-patch flip rates under occlusion.
- B3. Centre-mass ratio against each architecture's random-weight baseline; count of all-zero maps; EfficientNet panel in Fig. 5.
- B4. Validation-chosen threshold and test sensitivity/specificity at it (needs the PCam label files, which are small).

### C. Needs the PCam data and checkpoints (GPU)
- C1. Visible-pixel fill, other fills, and an equal-area off-centre control.
- C2. Centre swap with a patch of the opposite label.
- C3. Occlusion and Grad-CAM for ConvNeXt seeds 1 and 2; per-patch link between centre mass and logit drop.
- C4. Slide-level bootstrap and stratification by centre/surround label agreement using the PCam metadata CSVs.
- C5. A controlled Kaggle selection comparison (about 3 to 4 GPU-hours).

## Author response (revision of 2026-12-05)

Done (A and B):
- A1 Title, abstract, findings box, contributions, results, discussion and conclusion now say the surround is *sufficient*, and that the probe does not measure use.
- A2 The Grad-CAM claim is an existence result for two architectures, one seed each, with the ratio described as localisation, not faithfulness.
- A3 The fill is described as the whole-patch mean; the "lower bound" sentence is gone.
- A4 The Kaggle result is a comparison of whole pipelines, with every confound listed.
- A5 The lymphocyte sentence is replaced by what the figure shows, without a tissue claim.
- A6 Eight references were added after checking against arXiv, Crossref and PubMed (`paper/references_check.md`). The Camelyon16 slide counts (270 + 129) and the time-constraint wording now follow the JAMA abstract. The foundation-model sentence no longer says they are evaluated on PCam.
- A7 and A8 Disclosed: all-zero maps (381 EfficientNet, 362 of them true negatives), most-confident example selection, Grad-CAM without TTA, pilot test score, duplicate test images, seed intervals that do not overlap, and who bears context-reliant errors.
- B1 Window-hidden drop: ConvNeXt-T 0.0161 [0.0149, 0.0173], EfficientNet-B2 0.0060 [0.0053, 0.0066], difference 0.0101 [0.0089, 0.0112] (patch bootstrap; of the same order as the 0.0070 seed spread).
- B2 Decision flips when the window is hidden: 5.79% and 3.46% of patches; 3.53% and 0.35% of negatives turn positive.
- B3 Ratio against each architecture's random-weight value, paired gap on 726 shared true positives (0.187 vs 0.135, difference 0.052 [0.046, 0.058]), EfficientNet panel added to the histogram.
- B4 Validation-chosen threshold (Youden, mean 0.20): test sensitivity 87.56%, specificity 96.14%.

The numbers come from `scripts/review_analysis.py` (saved predictions plus the PCam label files) and appear as macros in `paper/generated/numbers.tex`.

Not done (C, needs the PCam images and checkpoints): visible-pixel and other fills, an equal-area off-centre control, a centre swap, more seeds for the occlusion and Grad-CAM analyses, slide-level intervals, stratification by centre and surround labels, and a controlled Kaggle selection test. These remain listed as limitations in the paper.
