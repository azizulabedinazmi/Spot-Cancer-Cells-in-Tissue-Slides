# Peer Review Report

## Manuscript Information
- **Title**: Where Does the Model Look? Transfer-Learned Metastasis Detection on PatchCamelyon Relies on Context Outside the Label Window
- **Manuscript ID**: n/a (arXiv preprint draft, cs.CV / q-bio.QM)
- **Review Date**: 2026-12-05
- **Review Round**: Round 1

---

## Reviewer Information

### Reviewer Role
Peer Reviewer 1 (Methodology)

### Reviewer Identity
Statistician specialising in ML classifier evaluation, bootstrap inference and correlated (clustered) data.

### Review Focus
Whether the inferential machinery (patch-level bootstrap, single-seed probes, paired differences) supports the claims; whether the occlusion design isolates context reliance from distribution shift; whether model selection leaks into the reported comparisons; and number consistency between text, tables, figures, `numbers.tex` and the `results/` JSON.

---

## Overall Assessment

### Recommendation
- [x] **Major Revision**

### Confidence Score
4. Core expertise for the statistical points; the pathology-specific interpretation (tumour contiguity) is outside my seat.

### Summary Assessment
The paper fine-tunes ConvNeXt-T and EfficientNet-B2 on PCam (test AUC 0.9734 ± 0.0036 over three seeds), uses the PCam centre-window label rule to run an occlusion probe (hiding the window costs 0.016 / 0.006 AUC), contrasts this with a Grad-CAM centre-mass ratio (0.131 vs 0.187 on true positives), and shows the Kaggle test set is PCam validation plus test. The engineering and reporting discipline are unusually good: every number is generated from saved artefacts, I could reproduce the Kaggle-part numbers and table arithmetic, and the authors already concede that patch bootstrap intervals ignore slide correlation. The methodological weaknesses concern inference, not bookkeeping. (i) The repository's own seed results show that patch-level CIs badly understate uncertainty: the seed-1 and seed-2 test CIs do not overlap. (ii) The architecture contrast that carries the paper's central "Grad-CAM can mislead" claim rests on one model per architecture and an untested difference of drops. (iii) The mean-colour fill is computed over the whole patch, so it leaks information from the hidden region into the masked input. That invalidates the stated "lower bound" interpretation, and no equal-area off-centre control separates centre-specific reliance from generic masking shift. (iv) The Kaggle comparison attributes to the selection split a gain that is also confounded with schedule, training-set size and ensemble size. Most fixes need only the saved predictions or inference-only reruns, so I recommend major revision rather than rejection.

---

## Strengths

### S1: Fully generated, traceable numbers that check out
Every number in the text comes from `numbers.tex`, and I verified it against `results/*/metrics.json`, `results/occlusion/metrics.json`, `results/gradcam_*/metrics.json` and `results/kaggle/overlap.json`. Checks performed: the 3-seed mean/s.d. (0.9727, 0.9702, 0.9772 give mean 0.9734 and sample s.d. 0.0036); sens/spec average to the accuracy (80.06/98.49 give 89.28); occlusion drops (0.016, 0.006); TTA gain and ablation Δs; the "factor of about 1.4" (0.187/0.131); and the claim of leaderboard agreement "to within 0.0001 AUC" for all five submissions, public and private. I found no arithmetic inconsistency.
**Evidence Anchor**: `dataset: results/kaggle/overlap.json and paper/generated/numbers.tex`

### S2: Honest framing of single-seed ablations and patch-level intervals
The ablation discussion compares the paired-bootstrap effects against the seed range and explicitly declines to claim them, and Sec 4 states that the intervals capture patch sampling only. Few benchmark papers do this.
**Evidence Anchor**: `text: §5.2 "Both differences are smaller than the spread between seeds of the same configuration"`

### S3: Clean held-out comparison discovered via hashing
Identifying that the Kaggle private part is exactly PCam test, and therefore untouched by any selection step, is a real methodological contribution. It turns a contaminated leaderboard into a valid evaluation set.
**Evidence Anchor**: `text: §5.4 "the private part is untouched by every selection step we made"`

---

## Weaknesses

### W1: Patch-level bootstrap CIs are demonstrably anti-conservative, yet are used to declare differences
**Problem**: Sec 4 acknowledges correlation, but the paper still reports patch-bootstrap CIs as the uncertainty of headline AUCs, ensemble AUCs and the Kaggle differences (e.g. +0.0073 [+0.0064, +0.0082]). The repository itself shows how small these intervals are relative to real variability. Seed-1 test AUC (TTA) is 0.9702 [0.9685, 0.9717] and seed-2 is 0.9772 [0.9759, 0.9785]: two runs of the same recipe have *disjoint* 95% CIs. Two further sources of dependence are ignored. First, patches cluster within a modest number of test slides. Second, PCam test contains roughly 3.4k images that the competition removed as duplicates (32,768 to 29,350), and the bootstrap treats these as independent draws. Neither is accounted for.
**Evidence Anchor**: `text: §4 Metrics "Each test result has a 95% percentile bootstrap interval over test patches (1,000 resamples; 500 for occlusion)"`
**Why it matters**: When a CI half-width is about 0.0015 and a seed range is 0.0070, the "significant" paired differences (ablations, Kaggle comparison, occlusion contrasts) say little about the recipe. They describe only these particular trained weights on these particular patches.
**Suggestion**: (No retraining.) Use a slide-level cluster bootstrap: resample test slides with replacement and carry all their patches. The PCam release's per-patch `*_meta.csv` files should provide the source-slide identifier; please confirm. Report it for every CI and paired Δ. Deduplicate exact-hash duplicates before resampling, or resample duplicate groups as units. Report the seed s.d. next to every single-model CI, and state "these weights" vs "this recipe" explicitly in table captions. Note that with n = 3 seeds the s.d. 0.0036 is itself highly uncertain (a χ² 95% interval spans roughly 0.5× to 6× the point value).
**Severity**: Major
**Confidence**: 5 (core expertise: clustered-data inference)

### W2: The architecture contrast behind "Grad-CAM can mislead" rests on n = 1 model per architecture and an untested difference
**Problem**: The key finding contrasts EfficientNet (more centre-focused maps, drop 0.006) with ConvNeXt (less centre-focused maps, drop 0.016). Each side is a single seed-0 model, and no CI or test is given for the difference of drops (0.010). That difference is of the same order as the 0.0070 seed range of the full-patch AUC, and the seed variability of the *drop* is unknown. Grad-CAM uses one model per architecture and one 2,000-patch sample, with no intervals. On the positive side, my reanalysis of the saved arrays shows the Grad-CAM gap survives restriction to the 726 true positives *common* to both models (ConvNeXt 0.135 vs EfficientNet 0.187; patch-bootstrap 95% CI of the difference [0.047, 0.058]). The map difference is therefore not a TP-set artefact. The occlusion side of the contrast is the weak link.
**Evidence Anchor**: `text: §5.3 "yet occlusion shows that it depends on the window even less than ConvNeXt-T"`
**Why it matters**: The paper's headline conclusion is a statement about how two architectures order on two measures. With one model each and no test of the difference-in-drops, this ordering could flip under seed variation.
**Suggestion**: (No retraining) Compute a paired bootstrap, ideally slide-clustered, of (drop_CNX − drop_Eff) from the saved `results/occlusion/*.npy` by resampling patches jointly across all four vectors. Add bootstrap CIs for the mean centre-mass ratios and report the common-TP comparison. (Inference only, if checkpoints are retained) Run occlusion and Grad-CAM on ConvNeXt seeds 1 and 2 and report drop mean ± s.d. (New compute, about 0.5 h each) Train two more EfficientNet-B2 seeds so that both arms have three seeds. Until then, soften the abstract and contributions to "in the models we trained".
**Severity**: Major
**Confidence**: 5 (core expertise)

### W3: The mean-colour fill leaks the hidden region into the masked input, so the "lower bound" claim does not hold
**Problem**: In `occlude()`, the fill colour is the mean over the *whole* 96×96 patch, including the region being hidden: `x.reshape(len(x), -1, 3).mean(1)`. In "window hidden", the fill therefore carries 1/9 weight of the centre's colour, and dense, hyperchromatic tumour shifts it. In "window only", the fill carries 8/9 weight of the context's colour, which encodes context stain and cellularity. The masked input is then not a function of the visible region alone. The paper's argument that "each AUC is a lower bound on what the visible region carries" requires exactly that property. There is also a minor issue: `astype(np.uint8)` truncates rather than rounds.
**Evidence Anchor**: `text: §3.5 Occlusion "so each AUC is a lower bound on what the visible region carries"`
**Why it matters**: The leak biases "window hidden" AUC upward (towards the paper's conclusion) and "window only" AUC upward too. The interpretive bound in the Method section is formally unsupported as written. The bias is probably small, but it is in the direction of the headline claim, and it costs almost nothing to remove.
**Suggestion**: (Inference only) Compute the fill from the visible pixels only, or use a fixed dataset-mean colour, and rerun `occlusion_analysis.py`. Then the masked input is a deterministic function of the visible region and the lower-bound statement is valid. Report both versions.
**Severity**: Major
**Confidence**: 5 (verified in code)

### W4: Context reliance is confounded with masking-induced distribution shift: no equal-area control
**Problem**: The paper concedes that masks shift the input distribution, but the design has no control that separates *centre-specific* reliance from the generic cost of pasting a flat 32×32 square into a patch, or of flattening 8/9 of it. The "window hidden" vs "window only" asymmetry is also confounded with mask area (1/9 vs 8/9 occluded). The two architectures may differ in robustness to flat squares, which alone could produce the 0.016 vs 0.006 difference in drops.
**Evidence Anchor**: `text: §3.5 "Both masks shift the input distribution, the second more than the first"`
**Why it matters**: Without a control, "hiding the window costs 0.016" cannot be attributed to the window's *content*. It is an upper bound on centre-specific reliance mixed with an OOD penalty of unknown and architecture-dependent size. This is the paper's central quantitative evidence.
**Suggestion**: (Inference only) (a) Equal-area control: hide each of the 8 off-centre 32×32 cells in turn, with the same fill, and report the centre drop relative to the off-centre drops for each architecture. A centre drop larger than the off-centre drops is the actual evidence of centre-specific use. (b) Matched "show only one cell" controls for the window-only condition. (c) Alternative fills (Gaussian blur, a random patch from another *normal* test slide, noise) as a sensitivity analysis, as the Limitations already suggest. (d) Per-patch effects from the saved predictions. My computation shows decision flips at 0.5 of 5.8% (ConvNeXt) and 3.5% (EfficientNet) when the window is hidden, with Spearman ρ between full and hidden probabilities of 0.950 and 0.985. These are informative and cost nothing to report. (e) If the PCam metadata flags tumour anywhere in the patch (I believe `tumor_patch` vs `center_tumor_patch`; please verify), evaluate on the decisive stratum: negatives with tumour only outside the window. High scores there would be direct evidence of context reliance that does not depend on masking at all.
**Severity**: Major
**Confidence**: 4 (core expertise for design; metadata field names to be confirmed by the authors)

### W5: The Kaggle comparison attributes to the selection split a gain confounded with several other factors
**Problem**: The abstract and contributions state that models "selected on slide-disjoint validation beat models selected on a random holdout by 0.0073". The text concedes the schedule (6 vs 3 epochs) and duplicate removal, but other confounds remain. (a) Training-set size: Kaggle arms train on about 90% of 220,025 (≈198k) patches vs 262,144 for the PCam arms. (b) Ensemble size: the +0.0073 compares a *four*-model ensemble with a *two*-model one. (c) Every Kaggle arm is a single seed. Part (c) matters because the PCam ConvNeXt seeds on the private part range 0.9740 to 0.9782, so the PCam side is robust: all three exceed the Kaggle ConvNeXt's 0.9691. The Kaggle side has no seed variation at all. Because the Kaggle runs selected the *last* epoch (selected_epoch 5 in both logs), "selection" here is indistinguishable from "trained 6 epochs".
**Evidence Anchor**: `text: Abstract "models selected on slide-disjoint validation beat models selected on a random holdout by"`
**Why it matters**: The causal attribution in the abstract is not identified by this design. A reader would take away a claim about holdout design that the data cannot isolate from schedule length and data volume.
**Suggestion**: (No compute) Reword to compare *pipelines*. Use the size-matched single-model contrasts (ConvNeXt +0.0071, EfficientNet +0.0058) rather than the 4-vs-2 ensemble as the headline. Report all three PCam seeds on the private part, and list training-set size and ensemble size as confounds. (New compute) Retrain the Kaggle arm with the 3-epoch schedule, or with a slide-grouped holdout (map Kaggle train images to PCam train by hash, which gives slide IDs from the metadata). This isolates selection.
**Severity**: Major
**Confidence**: 5 (core expertise: study design)

### W6: Epoch selection on PCam validation (= Kaggle public part) and other residual test/validation touches
**Problem**: The paper correctly flags that PCam-trained public scores are "not clean". Three smaller issues remain. (a) The pilot's *test* AUC was computed (`pilotTestAuc` = 0.9722 is in `numbers.tex` and `results/pilot_*/metrics.json`), although the text says the schedule choice "used validation data only". (b) Epoch selection among adjacent epochs is close to noise: seed 0 validation AUC is 0.97095 vs 0.97143 across epochs 0 and 1, and the seeds selected epochs 1, 1, 0. Part of the seed spread is therefore selection noise, and the selected validation AUC is optimistically biased. (c) Both the no-HED and no-upscaling ablations are interpreted partly using validation results, which are the same data used for epoch selection.
**Evidence Anchor**: `text: §3.2 "This choice used validation data only."`
**Why it matters**: None of these invalidates the test results. Together, however, they weaken the claim that test was used "once", and they inflate apparent seed variance in a way that interacts with W1/W2.
**Suggestion**: (No compute) State that the pilot was scored on test but that the test score did not inform any decision, if that is true. Report the per-epoch validation AUC differences alongside the selected epoch. Avoid citing validation AUC as independent support in the ablation text. (Optional, compute) Fix the epoch (e.g. epoch 2) for all seeds to separate training noise from selection noise.
**Severity**: Minor
**Confidence**: 4

### W7: Grad-CAM summaries silently drop all-zero maps (19% of EfficientNet patches)
**Problem**: `centre_mass_ratio` returns NaN for maps with zero total mass, and `summarise()` drops NaNs. For EfficientNet, 381 of 2,000 maps are dropped (362 normal, 19 tumour; `centre_ratio_all` n = 1619). For ConvNeXt none are dropped. The randomisation Spearman for EfficientNet is likewise computed on 1,619 patches. `camEffAll` and the Spearman mean are therefore computed on a different and selected subset, and this is not reported.
**Evidence Anchor**: `dataset: results/gradcam_effnet_b2_192_seed0/metrics.json centre_ratio_all.n = 1619 of n = 2000`
**Why it matters**: The TP comparison is barely affected (as my common-TP check shows). However, the "all" and TN statistics and the sanity check are conditioned on the map being non-zero, which is architecture-dependent.
**Suggestion**: (No compute) Report the number of zero maps per class and model. Either define ρ_C = 0 for zero maps (no mass anywhere) or state the exclusion.
**Severity**: Minor
**Confidence**: 5 (verified in saved outputs)

### W8: Uniform 1/9 is not the right null for the centre-mass ratio, and Grad-CAM is computed without TTA while occlusion uses TTA
**Problem**: Random-weight maps put 0.109 (ConvNeXt) and 0.083 (EfficientNet) of their mass in the window, so EfficientNet has an architecture-specific spatial prior away from the centre. Comparing both models against 0.111 mixes learned focus with architectural bias; relative to its own null, EfficientNet's focus is about 2.3× vs about 1.2× for ConvNeXt, which strengthens the point. Separately, Grad-CAM uses a single view and defines TP/TN by single-view probabilities, while occlusion uses 8-view TTA. The abstract's "0.131 of their mass" does not say it refers to true positives only.
**Evidence Anchor**: `text: §3.5 "a spatially uniform map gives ρ_C=1/9≈0.111"`
**Why it matters**: These details affect how large the Grad-CAM gap looks. They do not reverse it.
**Suggestion**: (No compute) Report ρ_C relative to each architecture's random-weight baseline, state the single-view choice, and say "on true positives" in the abstract. (Inference only) Optionally average CAMs over the D4 views for consistency.
**Severity**: Minor
**Confidence**: 4

### W9: Qualitative Grad-CAM statements rest on the most-confident examples
**Problem**: Fig. cam shows the six most confident TPs/TNs and three FPs/FNs. The text generalises from these: the maps "spread over tumour nuclei across the whole patch" and the FPs are "dense lymphocyte clusters".
**Evidence Anchor**: `text: §5.3 "The maps spread over tumour nuclei across the whole patch"`
**Why it matters**: Extreme-confidence examples are not representative of the population.
**Suggestion**: (No compute) Add randomly sampled examples per stratum, or frame these as illustrations only.
**Severity**: Minor
**Confidence**: 4

---

## Number-consistency audit (summary)
Verified with no discrepancy: Table 1 (3-seed mean/s.d., EffNet row, ensembles), Table 2 Δs (0.9673 − 0.9727 = −0.0054; +0.0032 is from unrounded values), the TTA gain, occlusion values and drops vs `results/occlusion/metrics.json`, Grad-CAM values vs both `metrics.json` files, the "1.4×" factor, the Kaggle private/public values vs local rescoring (all within 0.0001), the overlap counts (28,108 + 29,350 = 57,458), and the pilot best/last validation AUC (0.9722 → 0.9598, best at 1-indexed epoch 2). The "holdout AUC above 0.997" claim holds for EfficientNet (0.9973) and for ConvNeXt only with TTA (0.9968 without, 0.9971 with). Minor wording point: the competition subsets are not balanced (41.7% and 44.2% positive), unlike PCam.

---

## Coverage Receipt
Read: main.tex (full); numbers.tex; table_main.tex; table_ablation.tex; figures occlusion.png and centre_ratio_hist.png; scripts/occlusion_analysis.py, gradcam_analysis.py, overlap_check.py (relevant parts); src/cancerspot/gradcam.py, metrics.py, augment.py (eval/TTA), engine.py (selection); results metrics/histories for all runs, the occlusion and Grad-CAM JSON, kaggle/overlap.json, and the Kaggle training logs. Reanalysis was performed on saved .npy arrays only; no project file was modified. Not checked: references (outside this seat), and figures training_curves, roc_test and gradcam_examples beyond their captions. Model checkpoints are not present in the repository, so the inference-only fixes assume the authors retained them.

---

## Recommendation signal
**Major Revision.** Most required fixes (W1, W2-partial, W3, W4a–d, W5 rewording, W6–W9) need only saved predictions or inference-only reruns. New training is needed only for additional EfficientNet seeds (W2) and a de-confounded Kaggle arm (W5); both are optional if the claims are softened accordingly.
