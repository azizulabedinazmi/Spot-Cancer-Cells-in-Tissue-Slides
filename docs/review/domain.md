# Peer Review Report

## Manuscript Information
- **Title**: Where Does the Model Look? Transfer-Learned Metastasis Detection on PatchCamelyon Relies on Context Outside the Label Window
- **Manuscript ID**: n/a (arXiv preprint draft, `paper/main.tex`)
- **Review Date**: 2026-12-05
- **Review Round**: Round 1

---

## Reviewer Information

### Reviewer Role
Peer Reviewer 2 (Domain)

### Reviewer Identity
Researcher in histopathology deep learning with hands-on Camelyon16/17 and PatchCamelyon (PCam) experience: patch classifiers, slide-level aggregation, Camelyon annotation conventions, stain augmentation, and saliency evaluation in pathology.

### Review Focus
Whether the domain claims hold up: how current the baselines are when pathology foundation models are excluded, whether "tumour is contiguous" explains the occlusion result, whether the lymphocyte reading of the false positives is supported by the Grad-CAM figure, what accuracy at threshold 0.5 means clinically, and whether every statement about cited work matches the source.

---

## Overall Assessment

### Recommendation
- [ ] Accept
- [ ] Minor Revision
- [x] **Major Revision**
- [ ] Reject

### Confidence Score
4. This is my core area. I could not check the PCam metadata files or the Kaggle write-up myself, so claims that depend on them are marked as such.

### Summary Assessment
The paper fine-tunes ConvNeXt-Tiny and EfficientNet-B2 on PCam (test AUC 0.9734 ± 0.0036 over three seeds; four-model ensemble 0.9770). It then uses PCam's centre-32×32 label rule as a ground-truth region for an occlusion probe: hiding the window costs only 0.016/0.006 AUC, while showing only the window costs 0.14/0.17. It also shows that Grad-CAM centre mass ranks the two architectures in the opposite order, and that the Kaggle test set is PCam validation plus test. The idea is good and the reporting is unusually honest: numbers are generated from files, limitations are stated, and references were checked against their sources. The domain reading of the results needs work, though. The contiguity explanation is one of at least three explanations the data allow. The others are redundant evidence (tumour in both the centre and the surround) and a tissue-composition shortcut arising from how PCam sampled its negatives. The paper does not separate them, even though PCam's own metadata probably allows it. The Grad-CAM figure contradicts the lymphocyte reading of the false positives: the trained maps point at large vesicular nuclei outside the window, which suggests tumour in the periphery rather than lymphocyte confusion. The baselines stop at 2018. Accuracy at 0.5 is discussed without a validation-chosen operating point. These are fixable with analyses on data the authors already have, so I recommend major revision.

---

## Strengths

### S1: Using the PCam label rule as a known evidence region
Saliency in pathology is usually judged by eye. Using the dataset's own label definition as a falsifiable target for an intervention is a neat idea, and other patch benchmarks with defined label regions could reuse it.
**Evidence Anchor**: `text: §1 Introduction "by construction the label depends only on the central 32$\times$32 pixels"`

### S2: Honest uncertainty reporting at the patch level
The paper says plainly that the bootstrap intervals ignore correlation within a slide, reports seed spread (0.0070), and declines to call single-seed ablation differences real when they are smaller than that spread.
**Evidence Anchor**: `text: §4 Metrics "these intervals capture patch sampling noise only and are narrower than slide-level intervals would be"`

### S3: Kaggle test set traced to PCam valid+test with exact hashes
Showing that public equals PCam-validation and private equals PCam-test, to within 0.0001 AUC, is useful to the community. So is using the untouched private part for a clean comparison of selection splits. It also documents a known but rarely quantified leakage risk.
**Evidence Anchor**: `section: §5.4 "Where the competition test set comes from"`

### S4: References carefully verified
Every bib entry has a source check in `references_check.md`, and the quoted P4M-DenseNet numbers (0.963 AUC, 89.8% accuracy) are correctly attributed to the PCam repository rather than the paper.
**Evidence Anchor**: `section: paper/references_check.md, row veeling2018rotation`

---

## Weaknesses

### W1: "Tumour is contiguous" is one of several explanations, and the data do not separate them
**Problem**: §5.3 explains the small AUC loss with the centre hidden as "tumour regions are contiguous, so tumour in the surrounding tissue strongly predicts tumour in the centre", and the abstract turns this into "predict the centre label mostly from surrounding tissue". At least three mechanisms fit the same numbers:
(a) **Redundancy, not reliance.** In most PCam positives, tumour fills both the centre and the surround. Hiding the centre tests whether the centre is *necessary*, not whether it is *used*. A model that relies heavily on centre tumour when it is present would still score well if the surround also holds tumour.
(b) **Contiguity**, as the authors propose.
(c) **A tissue-composition or sampling shortcut.** PCam negatives are sampled from both normal and tumour-bearing slides, and many are low-cellularity fat or stroma. All six true negatives in Fig. 4 are near-acellular adipose or loose connective tissue. Cellularity and tissue type then separate the classes without any tumour morphology, and they do so from the surround alone.
The "window only" condition (0.831) cannot settle the question either, because it masks 8/9 of the input and is the larger distribution shift, as §3.5 itself says.
**Evidence Anchor**: `text: §5.3 Occlusion "This is plausible: tumour regions are contiguous, so tumour in the surrounding tissue strongly predicts tumour in the centre"`
**Why it matters**: The paper's headline claim and title ("Relies on Context Outside the Label Window") and its clinical caveat about isolated tumour cells (§6) depend on which mechanism is at work. Under (a), the models may use the centre heavily and the clinical concern is overstated. Under (c), the finding concerns PCam's sampling, not tumour biology.
**Suggestion**: (1) If I recall correctly, the PCam repository distributes per-split metadata CSVs (`camelyonpatch_level_2_split_*_meta.csv`) with `wsi`, coordinates, `tumor_patch` and `center_tumor_patch` flags. Please verify this and use them. (2) Stratify the occlusion AUC: positives vs. the hard negatives with `tumor_patch=True, center_tumor_patch=False`. This subset is where contiguity predicts the model will fail. If AUC with the window hidden collapses on it, (b) holds; if the models already score these as positive, that is direct evidence of context reliance. (3) Restrict negatives to tumour-bearing slides to remove the normal-slide shortcut (c). (4) Replace "predicts … mostly from surrounding tissue" with "the surround alone suffices" unless (2)–(3) support the stronger wording. (5) Note in §6 that the PCam authors kept the outer region on purpose; the README says it is there to support fully-convolutional models without zero-padding. Using it is therefore not obviously "not answering the question the label asks".
**Severity**: Major
**Confidence**: 4 (core expertise: PCam construction, Camelyon sampling)

### W2: The Grad-CAM figure does not support the lymphocyte reading of the false positives
**Problem**: The text states "The most confident false positives in \cref{fig:cam} are dense lymphocyte clusters, a known source of confusion with tumour." Looking at Fig. 4 (gradcam_examples.png, FP columns):
- FP p=0.99: lymphocytes fill the upper half, but the lower-right corner holds a group of large cells with vesicular nuclei and prominent nucleoli. The trained Grad-CAM is hot on exactly those cells, outside the window, and cold on the lymphocytes.
- FP p=0.98 (second): this is mostly adipose and fibrous tissue, not a lymphocyte cluster. The map is hot on large nuclei at the lower-left edge.
- FP p=0.98 (third): dense small round cells; the map peaks at the left edge, not over the window.

In two of the three, the evidence the model attends to looks morphologically like tumour cells in the periphery. These are then likely "label-rule" false positives (tumour present, but not in the centre) or coarse-annotation misses. Camelyon16 polygons are known to be loose at boundaries. That reading is consistent with W1 and the paper's own thesis. It is not lymphocyte confusion. The claim that lymphocyte clusters are "a known source of confusion" also has no citation.
**Evidence Anchor**: `figure: Fig. 4 (gradcam_examples), FP columns p=0.99, 0.98, 0.98, middle row`
**Why it matters**: This is the only qualitative error analysis in the paper. Misreading it hides the most direct evidence for the paper's own claim and states a pathology fact without support.
**Suggestion**: Look up `tumor_patch` (or the Camelyon16 XML annotations) for the top-k FPs and report how many contain annotated tumour outside the centre. Show 10–20 FPs instead of 3. Ideally, have a pathologist label them (tumour cells / lymphocytes / histiocytes / germinal centre / other). Rewrite the sentence to match what is found, and cite a source if lymphocyte or germinal-centre confusion is kept.
**Severity**: Major
**Confidence**: 4 (core expertise: lymph-node histology; visual reading of 3 thumbnails, so a pathologist should confirm)

### W3: Baselines are not current, and the reason for excluding foundation models does not fit the paper's main claim
**Problem**: The only external PCam reference point in Table 1 is the 2018 P4M-DenseNet. Pathology foundation models are excluded because "their pretraining data and protocols differ from the ImageNet transfer setting we study." That is a fair reason for leaving them out of a leaderboard comparison. It is not a fair reason for leaving them out of the paper's *main* contribution, the occlusion/Grad-CAM test, which has nothing specific to ImageNet. Readers in 2026 will mostly run PCam through frozen pathology encoders, and whether those encoders also rely on context is the question they will care about.
**Evidence Anchor**: `text: §2 Related Work "we do not compare against them because their pretraining data and protocols differ from the ImageNet transfer setting we study"`
**Why it matters**: Without at least one modern pathology-pretrained encoder, the generality of the title claim, and the claim that the method is a routine check, rests on two ImageNet CNNs.
**Suggestion**: Add one openly available pathology encoder, for example a linear probe or light fine-tune on frozen features from a public model. Run the same three occlusion conditions on it. A linear probe needs one forward pass over 327k patches, which fits the paper's compute budget. If that is out of scope, narrow the title and abstract to "ImageNet-pretrained CNNs" and add a sentence on why the result may or may not carry over to pathology-pretrained encoders. Also report more than one PCam baseline from the literature, or state that P4M-DenseNet is the only one quoted.
**Severity**: Major
**Confidence**: 4 (core expertise)

### W4: Accuracy at 0.5 has no clinical meaning here, and the operating-point analysis is missing
**Problem**: §5.1 reports 89.28% accuracy at 0.5, with sensitivity 80.06% and specificity 98.49%, and correctly says a validation-chosen threshold would be needed. That threshold is never computed. Missing one positive patch in five at the default threshold is the clinically worst trade-off for sentinel-node screening, where sensitivity comes first. The asymmetry also points to a calibration or validation→test shift that is not examined: the ensembles gain AUC while their accuracy falls (88.75% for the 4-model ensemble). The window-only accuracy (64.79%) is generated but not discussed.
**Evidence Anchor**: `text: §5.1 Benchmark "a threshold chosen on validation would be needed for a fair accuracy comparison"`
**Why it matters**: The Introduction frames the work around clinical usability ("High AUC alone does not make a model usable in a clinic"), but the results section gives no operating point a clinician could interpret. Patch-level sensitivity also does not translate to slide- or patient-level metastasis detection, the clinical endpoint (Camelyon16 FROC/slide AUC, Camelyon17 pN-stage).
**Suggestion**: Report validation sensitivity and specificity at 0.5 to show whether the imbalance comes from a shift. Choose thresholds on validation (Youden, and fixed 95%/98% sensitivity) and report test specificity at those thresholds. Add a calibration measure (ECE or a reliability plot). State explicitly that patch-level operating points are not slide-level diagnostic performance.
**Severity**: Major
**Confidence**: 4 (core expertise; clinical-utility framing)

### W5: Grad-CAM "can mislead" is framed against a counterfactual standard Grad-CAM never claimed to meet
**Problem**: In EfficientNet true positives, tumour is present *in* the centre by definition, and usually around it too. A gradient map that concentrates on centre tumour (ρ=0.187) is therefore an accurate map of where tumour-like features are. Occlusion shows that the centre is not *necessary*, which is again the redundancy issue from W1. The two measure different things (attribution vs. necessity), so a disagreement between them is expected and does not show that one of them is wrong. EfficientNet's ρ on true negatives is 0.013, far below uniform, and its random-weight maps give 0.083. Both suggest the gap between the architectures may partly reflect each architecture's own spatial bias (padding, receptive field) rather than "honesty".
**Evidence Anchor**: `text: §5.3 Grad-CAM "so by this measure its explanations look centre-focused, yet occlusion shows that it depends on the window even less than ConvNeXt-T"`
**Why it matters**: "Grad-CAM can mislead" is a headline finding. Unless the claim states which property of the map is at fault, readers may over-generalise it.
**Suggestion**: Distinguish attribution (where evidence is) from necessity (what removing it changes). Compute ρ against the tumour mask of the full patch rather than the label window, where available from the metadata or the XML annotations. Report ρ for EfficientNet stratified by `tumor_patch` (tumour only in the centre vs. tumour throughout). Phrase the conclusion as "a centre-focused map does not show that the centre is necessary".
**Severity**: Minor (overlaps with the methodology seat; I flag only the domain framing)
**Confidence**: 3 (adjacent: XAI evaluation)

### W6: Small factual inaccuracies about cited work
**Problem**:
1. §1: "deep networks can match pathologists on this task under time constraints". \citet{bejnordi2017camelyon} reports that the best algorithms did *better* than the pathologist panel working under a simulated time constraint, and comparably to a pathologist without one. "Match … under time constraints" understates the first and confuses the two settings.
2. §2: "Camelyon16 ... released 400 annotated whole-slide images". The JAMA paper describes 270 training and 129 test slides (399). Only slides with metastases carry tumour annotations. Write "399 slides (270 training, 129 test), with lesion-level annotations for slides containing metastases". Please check the exact counts against the paper.
3. §2: "Pathology foundation models … are now evaluated on PCam as one task among many \citep{chen2024uni}". `references_check.md` verified the bibliographic data but not this claim ("no numbers quoted"). I am not certain that the UNI paper includes PCam among its tasks. Please verify; if it does not, cite a paper that does (see suggested references; Virchow and Kang et al. 2023 to my knowledge include PCam). Also, the key is `chen2024uni` but the entry is the 2023 arXiv version with a different title from the published Nature Medicine article. Cite the published version.
4. §2: "Residual … and densely connected … networks were common backbones in the competition". There is no source for competition backbone usage. Cite write-ups or drop the claim.
5. §2: "Solution write-ups report that upscaling …, many TTA views and cross-validation grouped by slide mattered" cites a single write-up. Either say "one solution write-up reports" or add citations. Note too that the competition data ship without slide IDs, so the paper should say how slide grouping was obtained in that write-up.
6. §1: "Lymph-node status is one of the strongest prognostic factors in breast cancer" is uncited. \citet{bejnordi2017camelyon} or the CAMELYON17 paper can support it.
**Evidence Anchor**: `text: §2 Related Work "Camelyon16 \citep{bejnordi2017camelyon} released 400 annotated whole-slide images of sentinel lymph nodes"`
**Why it matters**: Each item is small, but the paper's credibility rests on careful sourcing.
**Suggestion**: Make the corrections listed above, and add a "claim verified" column to `references_check.md` for each sentence that states what a cited work found.
**Severity**: Minor
**Confidence**: 4 for items 1, 2, 4, 5, 6; 3 for item 3 (not certain of UNI's task list)

### W7: Slide-level dependence is acknowledged but not used, even though slide IDs are probably available
**Problem**: The limitations note that intervals ignore correlation within a slide, and §4 says no slide is shared between splits. If the PCam metadata `wsi` column exists (see W1), a slide-level (cluster) bootstrap is a small change, and the "no slide shared" claim can be checked rather than cited.
**Evidence Anchor**: `text: §7 Limitations "the bootstrap intervals ignore within-slide correlation"`
**Why it matters**: The headline differences (e.g., the +0.0073 Kaggle selection gap, the 0.016 vs 0.006 occlusion drops) may not stay significant with slide-clustered intervals. Test-set slides number in the dozens, not thousands.
**Suggestion**: Use the `wsi` field for a cluster bootstrap on the main, occlusion and Kaggle-private comparisons, and report the number of test slides.
**Severity**: Minor
**Confidence**: 4 (core expertise; depends on metadata availability, which the authors should verify)

### W8: Missing related work on intervention-based saliency evaluation, shortcut learning, and the CAMELYON dataset papers
**Problem**: The paper's central argument, checking saliency maps against interventions, has a substantial literature: occlusion (Zeiler & Fergus), ROAR, shortcut learning, and saliency trustworthiness in medical imaging. None of it is cited, so the recommendation reads as new when it is an application of existing practice to a setting with a known evidence region. The CAMELYON dataset descriptor and CAMELYON17 are also missing. Both are the standard citations for slide-level and pN-stage evaluation, which the discussion points to.
**Evidence Anchor**: `absence: §2 Related Work — expected citations to occlusion/ROAR-style intervention evaluation, shortcut learning, and CAMELYON17/dataset descriptor; checked §2 paragraphs and references.bib`
**Why it matters**: Placing the work correctly sharpens what is actually new: a free, label-defined ground-truth region for the intervention.
**Suggestion**: Add the references below in §2 "Explanations and their checks" and in the Discussion of slide-level relevance.
**Severity**: Minor
**Confidence**: 4

---

## Detailed Comments (domain-relevant sections only)

- **Abstract / title.** "Relies on Context" is stronger than "the surround suffices" (W1). Consider "Can Predict the Label Without the Label Window".
- **§3.2.** Bilinear upscaling 96→192 px means the "10×" PCam patch is seen at an effective ~20× sampling without any new detail. The finding that upscaling helps (−0.0054 without it) fits ImageNet-pretrained receptive-field matching, not pathology resolution. A sentence would help readers.
- **§3.3.** The HED jitter ranges (α ∈ [0.95, 1.05], β ∈ ±0.05) are at the light end of Tellez et al.'s settings. The finding that removing jitter helps on test is plausible because PCam train and test come from the same two centres. Say so, and do not generalise to multi-centre data.
- **§6.** The ITC/boundary-delineation point is well taken. Under Camelyon conventions, ITCs (≤0.2 mm) are where patch classifiers most often fail. Tie this to the hard-negative stratification in W1.
- **Fig. 4.** The caption says "most confident"; with p=1.00/0.00 for all TP/TN, these are saturated examples. Add a few examples near the decision threshold.

---

## Questions for Authors
1. Do the PCam meta CSVs with `wsi`, `tumor_patch` and `center_tumor_patch` exist in the release you used? If so, what is the window-hidden AUC on negatives with peripheral tumour?
2. What are validation sensitivity and specificity at 0.5, and do they show the same asymmetry as test?
3. For the top-20 FPs, how many have annotated tumour anywhere in the patch?

---

## Suggested references

```yaml suggested-references
- title: "Visualizing and Understanding Convolutional Networks"
  authors: "Zeiler, M. D.; Fergus, R."
  year: 2014
  id: "arXiv:1311.2901"
  certainty: certain
- title: "A Benchmark for Interpretability Methods in Deep Neural Networks"
  authors: "Hooker, S.; Erhan, D.; Kindermans, P.-J.; Kim, B."
  year: 2019
  id: "arXiv:1806.10758"
  certainty: certain
- title: "Shortcut Learning in Deep Neural Networks"
  authors: "Geirhos, R.; Jacobsen, J.-H.; Michaelis, C.; Zemel, R.; Brendel, W.; Bethge, M.; Wichmann, F. A."
  year: 2020
  id: "arXiv:2004.07780"
  certainty: certain
- title: "1399 H&E-stained sentinel lymph node sections of breast cancer patients: the CAMELYON dataset"
  authors: "Litjens, G.; Bandi, P.; Ehteshami Bejnordi, B.; et al."
  year: 2018
  id: "doi:10.1093/gigascience/giy065"
  certainty: certain
- title: "From Detection of Individual Metastases to Classification of Lymph Node Status at the Patient Level: The CAMELYON17 Challenge"
  authors: "Bandi, P.; Geessink, O.; Manson, Q.; et al."
  year: 2019
  id: "doi:10.1109/TMI.2018.2867350"
  certainty: "uncertain (title/venue certain; verify DOI)"
- title: "Towards a general-purpose foundation model for computational pathology (published version of UNI)"
  authors: "Chen, R. J.; Ding, T.; Lu, M. Y.; Williamson, D. F. K.; et al."
  year: 2024
  id: "doi:10.1038/s41591-024-02857-3"
  certainty: "uncertain (verify DOI; also verify whether PCam is among its tasks)"
- title: "A foundation model for clinical-grade computational pathology and rare cancers detection (Virchow)"
  authors: "Vorontsov, E.; Bozkurt, A.; Casson, A.; et al."
  year: 2024
  id: "arXiv:2309.07778"
  certainty: "uncertain (verify arXiv id and that PCam is reported)"
- title: "Benchmarking Self-Supervised Learning on Diverse Pathology Datasets"
  authors: "Kang, M.; Song, H.; Park, S.; Yoo, D.; Pereira, S."
  year: 2023
  id: "arXiv:2212.04690"
  certainty: "uncertain (verify arXiv id; includes PCam to my knowledge)"
- title: "Assessing the Trustworthiness of Saliency Maps for Localizing Abnormalities in Medical Imaging"
  authors: "Arun, N.; Gaw, N.; Singh, P.; et al."
  year: 2021
  id: "arXiv:2008.02766"
  certainty: "uncertain (verify arXiv id)"
```

---

## Recommendation signal
**Major Revision.** The core idea is sound and worth publishing. The domain interpretation needs three things first: separating redundancy, contiguity and sampling shortcut using PCam metadata (W1); correcting the false-positive reading (W2); and either including a pathology-pretrained encoder or narrowing the scope (W3). Operating-point reporting (W4) should be added. None of this needs new data collection.
