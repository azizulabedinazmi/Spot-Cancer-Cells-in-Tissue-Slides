# Peer Review Report

## Manuscript Information
- **Title**: Where Does the Model Look? Transfer-Learned Metastasis Detection on PatchCamelyon Relies on Context Outside the Label Window
- **Manuscript ID**: n/a (arXiv preprint draft, `paper/main.tex`)
- **Review Date**: 2026-12-05
- **Review Round**: Round 1

---

## Perspective Review Report (Peer Reviewer 3)

### Reviewer Role
Peer Reviewer 3 (Perspective)

### Reviewer Identity
Interpretability researcher working on faithfulness metrics and perturbation-based evaluation of attribution methods (deletion/insertion, ROAR/ROAD-style retraining or debiased removal, sanity checks). Outsider to computational pathology: I read the clinical framing as a non-pathologist and defer to Reviewers 1 and 2 on the benchmark protocol and the pathology literature.

### Review Focus
(1) Whether the centre-mass ratio rho_C is a valid faithfulness proxy and how it relates to established perturbation metrics; (2) whether a two-architecture, one-seed, one-method comparison supports the claim that "Grad-CAM can mislead"; (3) whether the recommendation to pair saliency with interventions in review tools is justified; (4) who is assumed to benefit and who bears the cost of context-reliant errors.

### Overall Recommendation
**Major Revision** (as an arXiv preprint it is publishable as-is; this is the revision I would want before the XAI claims are cited as evidence)

### Confidence Score
4 — core expertise in attribution evaluation; adjacent (non-expert) on histopathology practice.

Confidence is an uncertainty/scope disclosure only; it never changes consensus counts, severity, decision bearing, or arbitration.

### Calibration Status
`NOT_CALIBRATED`

### Criterion-Bound Judgements
| Dimension / criterion | Criterion source | Judgement | Evidence anchors | Rationale | Uncertainty or scope limit | Decision bearing? |
|---|---|---|---|---|---|---|
| Originality (XAI angle) | Reviewer card focus (1),(2) | MEETS | text: §1 "PCam has a property that makes this question \emph{testable}" | Using a dataset's label rule as a known evidence region for an intervention test is a clean, under-used design. | Similar "known-region" designs exist in synthetic/medical saliency benchmarks; novelty is in the pathology instantiation. | no |
| Methodological Rigor (faithfulness measurement) | Card focus (1) | PARTLY_MEETS | equation: Eq. 2 rho_C | rho_C is a localisation/plausibility score, compared to an aggregate AUC intervention at population level; no per-sample link, no baseline-normalisation, single seed. | R1 owns general statistics; I assess only the XAI measurement chain. | yes — repairable with existing models |
| Evidence Sufficiency (generality of "Grad-CAM can mislead") | Card focus (2) | PARTLY_MEETS | text: abstract "Heat maps that look centre-focused are therefore not evidence that the decision depends on the centre" | An existence demonstration is supported; the general wording is not. | none identified | yes |
| Significance & Impact (review-tool recommendation, stakeholders) | Card focus (3),(4) | PARTLY_MEETS | text: §6 "For a review tool, this argues for pairing saliency maps with a cheap intervention check whenever the region of interest is known" | Recommendation is reasonable but untested with users and its precondition rarely holds clinically; stakeholder costs are named but not measured. | Outsider to clinical workflow. | no (framing) |
| Writing Quality | — | NOT_ASSESSED | — | Outside remit | — | no |
| Literature Integration (XAI evaluation literature) | Card focus (1) | PARTLY_MEETS | absence: §2 Explanations and their checks — expected perturbation-faithfulness literature (deletion/insertion, ROAR/ROAD, pointing game); checked §2, §3.5, §6, references.bib | Only CAM, Grad-CAM and Adebayo et al. cited for XAI. | R2 owns systematic coverage. | no |

### Summary Assessment
The manuscript fine-tunes ConvNeXt-Tiny and EfficientNet-B2 on PatchCamelyon, then exploits PCam's label rule (tumour in the central 32x32 window) to test where the models look. Hiding the window drops AUC only from 0.973 to 0.957 (ConvNeXt) and 0.968 to 0.962 (EfficientNet), while showing only the window drops it to 0.83/0.80. Grad-CAM's centre-mass ratio is 0.131 for ConvNeXt and 0.187 for EfficientNet on true positives, which the author reads as Grad-CAM misrepresenting EfficientNet's reliance on context. From an XAI-evaluation standpoint, the occlusion design is the paper's strongest contribution and the released code makes it auditable. The weakest link is the bridge between the two probes: rho_C measures overlap of the map with a ground-truth region (a plausibility/localisation score in the pointing-game family), not faithfulness, and it is compared with an occlusion AUC drop only at the level of two population means from one seed. That supports "Grad-CAM localisation did not track window dependence in this pair of models", not the general statement in the abstract. The practical recommendation is sensible but rests on a precondition (a known evidence region) that clinical review usually lacks, and the paper does not quantify the cases where context reliance hurts most (centre-only tumour, tumour-adjacent negatives). These are repairable with the existing models and PCam metadata, hence Major Revision.

### Strengths

### S1: A label-rule-grounded intervention test
Using PCam's construction as a known evidence region turns "does the map look right" into a falsifiable question, and both directions of the intervention (window hidden / window only) are reported with intervals.
**Evidence Anchor**: `figure: Figure 4 (occlusion.pdf) — full / window hidden / window only AUC with 95% CIs for both models`

### S2: Honest framing of occlusion's distribution shift
The method states that mean-colour masks shift the input distribution and treats each AUC as a lower bound; the limitations repeat this and note no retraining. This is the core caveat ROAR-style work raises, and it is acknowledged.
**Evidence Anchor**: `text: §3.5 "Both masks shift the input distribution, the second more than the first because it replaces eight ninths of the patch"`

### S3: Sanity check reported, and its insufficiency named
Reporting the model-randomisation check and noting it did not discriminate the two cases is a useful negative result for practitioners who treat that check as a certificate.
**Evidence Anchor**: `text: §6 "Passing the model-randomisation test did not distinguish the two cases; occlusion did."`

### S4: Stakeholder-relevant failure mode named explicitly
The Discussion identifies isolated tumour cells and boundary delineation as settings where context reliance matters, rather than treating AUC as the end point.
**Evidence Anchor**: `text: §6 "It does matter when patch predictions are used to delineate tumour boundaries or to detect isolated tumour cells"`

### Weaknesses

### W1: rho_C is a localisation/plausibility score, not a faithfulness measure
**Problem**: rho_C measures how much Grad-CAM mass overlaps the label window. It is structurally the energy-based pointing game (Wang et al., Score-CAM) / pointing game (Zhang et al.), i.e. agreement with a human-defined region. Faithfulness in the attribution literature is whether the regions the map ranks highly actually drive the output (deletion/insertion, Samek et al.; Petsiuk et al.; ROAR, Hooker et al.; ROAD, Rong et al.). The paper's finding is therefore "plausibility and window-dependence disagree", which is the expected outcome when the model uses context; it is not by itself evidence that Grad-CAM is unfaithful. In fact, a ConvNeXt map spread over peripheral tumour nuclei (Fig. 3) may be *faithful* to a context-reading model. Additionally, rho_C conflates where tumour is with where the model looks: in a tumour-filled TP patch, a map that follows tumour uniformly also gives about 0.111.
**Evidence Anchor**: `equation: Eq. 2 — rho_C, share of the Grad-CAM map inside window C`
**Why it matters**: The central XAI claim ("Grad-CAM can mislead") requires a faithfulness test of the maps themselves, not of a fixed region.
**Suggestion**: (a) Rename rho_C as a localisation/plausibility score and position it relative to the pointing game. (b) Add a map-guided faithfulness test with existing models: deletion and insertion curves ordering pixels/cells by each model's Grad-CAM vs. random order vs. an occlusion-sensitivity map, reporting AUC-of-curve per architecture (ideally with a ROAD-style noisy-linear imputation fill to reduce the OOD confound). If EfficientNet's Grad-CAM is faithful under deletion while being centre-weighted, the "mislead" claim must be narrowed. (c) Condition rho_C on tumour extent, e.g. via the PCam metadata (if the released meta files include patch-level vs. centre-level tumour flags) or Camelyon16 annotations.
**Severity**: Major
**Confidence**: 5 — core expertise: attribution evaluation

### W2: The Grad-CAM-vs-occlusion comparison is ecological and single-seed
**Problem**: The inversion rests on two population means (rho_C 0.187 vs 0.131 on 2,000 patches) set against two AUC drops (0.006 vs 0.016) from seed 0 only. There is no per-patch link (does a patch with higher rho_C lose more logit when the window is hidden?), no interval on rho_C, and no paired test of the *difference in drops* between architectures. The drop difference (0.010) is of the same order as the seed-to-seed AUC range the paper itself reports (0.0070) as a reason not to trust single-seed ablations.
**Evidence Anchor**: `text: §5.3 "hiding the window costs it \res{occEffDrop} AUC against \res{occCnxDrop}"`
**Why it matters**: Without a per-sample association or seed replication, the direction of the inversion could be an artefact of one training run, and Simpson-type effects across TP/TN strata (EfficientNet TN rho_C is 0.013 vs ConvNeXt 0.142) cannot be ruled out.
**Suggestion**: For each test patch compute the change in logit (or probability) when the window is hidden and correlate it (Spearman, per class) with rho_C, per architecture; repeat occlusion and Grad-CAM on all three ConvNeXt seeds and at least two EfficientNet seeds; bootstrap the drop difference between architectures on paired patches; report rho_C with CIs.
**Severity**: Major
**Confidence**: 4 — core expertise in evaluation design; R1 should confirm the statistics

### W3: General claim exceeds a two-architecture, one-method existence proof
**Problem**: The findings box says "Grad-CAM can mislead" (an existence claim, supported), but the abstract and conclusion generalise: heat maps "are therefore not evidence" and Grad-CAM "hides it for another". Evidence covers one saliency method at 6x6 resolution, one fill, two CNN-family backbones, one dataset. With a stride-32 last layer whose receptive field exceeds the 192 px input, final-layer spatial position is a weak proxy for input-pixel dependence in any architecture; the effect may be about Grad-CAM-on-last-layer rather than saliency in general.
**Evidence Anchor**: `text: abstract "Heat maps that look centre-focused are therefore not evidence that the decision depends on the centre"`
**Why it matters**: Readers outside pathology will cite this as a general statement about saliency.
**Suggestion**: Either reword to an existence claim ("in our two models, a more centre-weighted Grad-CAM accompanied less window dependence") or broaden: add Grad-CAM at an earlier stage (stride 16), an occlusion-sensitivity or Integrated Gradients map, and ideally a third architecture family (e.g. a ViT with attention rollout). Report rho_C relative to each architecture's random-weight baseline (0.083 for EfficientNet, not 0.111) rather than only to the uniform 1/9.
**Severity**: Major
**Confidence**: 5 — core expertise

### W4: Review-tool recommendation lacks a user-side argument and its precondition rarely holds
**Problem**: The recommendation applies "whenever the region of interest is known". In PCam this is a benchmark artefact; in slide review the region is what the tool is supposed to find, so the cheap check is not generally available. No evidence is given that pathologists would interpret intervention results better than heat maps, and the medical-XAI literature (e.g. Ghassemi et al. 2021) questions whether per-case explanations help clinicians at all.
**Evidence Anchor**: `text: §7 "We recommend checking saliency maps against interventions whenever the evidence region is known"`
**Why it matters**: Tool builders may adopt the recommendation for settings where it cannot be executed or where it adds cognitive load without benefit.
**Suggestion**: Scope the recommendation to model *auditing/validation* by tool builders (where annotated regions exist), separately from *per-case* use by pathologists; state that no user study was done; describe a feasible clinical analogue (e.g. checking a flagged region's prediction under masking of the flagged vs. unflagged area) as future work.
**Severity**: Minor
**Confidence**: 3 — adjacent field: clinical workflow

### W5: Costs of context reliance to specific patients and sites are named but not measured
**Problem**: The paper assumes benefit to pathologists (Intro) and to review-tool builders (Discussion). The parties who bear the cost of context-reliant errors are (a) patients whose metastatic burden is small (isolated tumour cells, micrometastases), where tumour may be confined to the centre with no supporting context, so false negatives are likelier; (b) patients whose negative tissue lies next to tumour, where context inference yields false positives that can affect boundary/staging decisions; and (c) patients at other centres and scanners, where contextual cues (stain, texture) may shift. The Discussion names (a), the Limitations name (c), but none is quantified, and at threshold 0.5 sensitivity is already 80%.
**Evidence Anchor**: `text: §7 "PCam comes from two Dutch centres in Camelyon16; we do not test other scanners, stains or organs."`
**Why it matters**: The practical significance of "context, not centre" depends on how errors distribute across these groups; aggregate AUC hides exactly these strata.
**Suggestion**: Stratify the occlusion and error analysis by (i) positives with small tumour extent / centre-only tumour and (ii) negatives with tumour elsewhere in the patch, using PCam metadata if it carries patch- vs centre-level tumour flags, or Camelyon16 annotations; report FN/FP rates per stratum. State the stakeholder distribution neutrally in the Discussion and, as a stretch, test on Camelyon17 centres.
**Severity**: Major
**Confidence**: 3 — core on evaluation design; adjacent on clinical consequences

### W6: XAI evaluation literature is missing
**Problem**: The Related Work covers CAM, Grad-CAM and one sanity-check paper. Perturbation faithfulness (deletion/insertion, ROAR, ROAD), the plausibility-vs-faithfulness distinction, localisation metrics, and medical saliency benchmarks (Arun et al.; Saporta et al.) are absent, so readers cannot place rho_C.
**Evidence Anchor**: `absence: §2 Related Work, "Explanations and their checks" — expected deletion/insertion, ROAR/ROAD, pointing game and medical-saliency benchmark citations; checked §2, §3.5, §6, references.bib`
**Why it matters**: Positions the contribution correctly and pre-empts the objection in W1.
**Suggestion**: Add one paragraph citing the works in the suggested-references block below.
**Severity**: Minor
**Confidence**: 5 — core expertise

### W7: Small inconsistencies in the Grad-CAM reporting
**Problem**: Fig. 5 shows "tumour patches (mean 0.13)" and "normal patches (mean 0.14)" for all patches, whereas the text reports TP only; the EfficientNet histogram is not shown although EfficientNet carries the key claim. For TN patches the tumour-logit Grad-CAM after ReLU can be near zero, so max-normalisation makes rho_C unstable (EfficientNet TN 0.013).
**Evidence Anchor**: `figure: Figure 5 (centre_ratio_hist) — ConvNeXt only, all tumour vs normal patches`
**Why it matters**: The figure does not show the model the claim depends on.
**Suggestion**: Add the EfficientNet panel, label by TP/TN/FP/FN, report how many maps were all-zero and how they were handled.
**Severity**: Minor
**Confidence**: 4 — direct reading of figures and generated numbers

### Detailed Comments

#### Assumption Audit
- **Explicit assumptions**: The label depends only on window C, so dependence on C is the "correct" reasoning. This is true of the label, but tumour contiguity makes periphery a legitimate, causally related cue; the paper acknowledges this ("This is plausible"). The XAI implication is that Grad-CAM mass outside C is not wrong per se.
- **Implicit assumptions**: (i) A good explanation should be centre-focused, i.e. plausibility is treated as the target; (ii) aggregate AUC drop is a model-level measure of reliance comparable with a per-map overlap mean; (iii) the uniform 1/9 is the right null for rho_C, whereas the random-weight baselines differ by architecture (0.109, 0.083).
- **Paradigmatic assumptions**: Explanation quality is judged by a single scalar per model. Interpretability work increasingly treats faithfulness as per-input and method-relative; the paper would gain from that framing.

#### Cross-Disciplinary Connections
- **Parallel research**: Deletion/insertion (RISE), ROAR, ROAD; pointing game/energy pointing game; plausibility vs faithfulness (Jacovi & Goldberg) in NLP; medical saliency benchmarks in radiology; shortcut learning (Geirhos et al.) as the conceptual frame for "context, not centre".
- **Borrowing opportunities**: Treat the PCam window as a known-ground-truth benchmark for faithfulness metrics themselves, in the spirit of synthetic-ground-truth attribution benchmarks: the window-only/window-hidden pair gives a model-specific reference to which several saliency methods can be scored.
- **Methodological borrowing**: Retrain-with-masking (ROAR-style) for a subset to separate distribution shift from genuine reliance; noisy linear imputation fills (ROAD) as an alternative to mean colour.

#### Practical Impact
- **Real-world application**: Most actionable for tool builders auditing patch classifiers before slide-level aggregation.
- **Implementation feasibility**: The intervention check needs a known evidence region; in deployment this exists only for annotated validation sets.
- **Stakeholders**: See W5. Pathologists and tool builders are the assumed beneficiaries; patients with low-volume metastases, patients with tumour-adjacent negative tissue, and patients at other centres/scanners carry the residual risk.

#### Broader Implications
- **Ethical dimensions**: Explanations that look centre-focused may increase unwarranted trust (automation bias); the paper's own finding argues for stating this explicitly.
- **Social impact**: Site-specific cues are a known source of performance disparities in histopathology; a two-centre benchmark cannot show whether context reliance carries across.
- **Future directions**: Faithfulness-metric benchmarking on PCam's known window; stratified error analysis by tumour burden; a small reader study comparing heat maps vs. intervention summaries.

### Cross-Disciplinary Reading Recommendations
- Petsiuk et al. (RISE) and Samek et al. — deletion/insertion and region-perturbation faithfulness curves; direct template for W1(b).
- Hooker et al. (ROAR) and Rong et al. (ROAD) — handling the masking distribution shift the paper flags.
- Zhang et al. (excitation backprop, pointing game) and Wang et al. (Score-CAM, energy-based pointing game) — the localisation family rho_C belongs to.
- Jacovi & Goldberg — plausibility vs faithfulness distinction.
- Kindermans et al. — further saliency reliability failure modes.
- Arun et al. and Saporta et al. — medical-imaging saliency benchmarks that report localisation/faithfulness gaps.
- Geirhos et al. — shortcut learning framing.
- Ghassemi et al. — limits of per-case explanations for clinicians (relevant to W4).
- Sundararajan et al. — Integrated Gradients, a second attribution method for W3.

```yaml suggested-references
- title: "RISE: Randomized Input Sampling for Explanation of Black-box Models"
  authors: ["Petsiuk, V.", "Das, A.", "Saenko, K."]
  year: "2018"
  doi: null
  arxiv_id: "1806.07421"
- title: "A Benchmark for Interpretability Methods in Deep Neural Networks"
  authors: ["Hooker, S.", "Erhan, D.", "Kindermans, P.-J.", "Kim, B."]
  year: "2019"
  doi: null
  arxiv_id: "1806.10758"
- title: "Evaluating the Visualization of What a Deep Neural Network Has Learned"
  authors: ["Samek, W.", "Binder, A.", "Montavon, G.", "Lapuschkin, S.", "Müller, K.-R."]
  year: "2017"
  doi: null
  arxiv_id: "1509.06321"
- title: "A Consistent and Efficient Evaluation Strategy for Attribution Methods"
  authors: ["Rong, Y.", "Leemann, T.", "Borisov, V.", "Kasneci, G.", "Kasneci, E."]
  year: "2022"
  doi: null
  arxiv_id: "2202.00449"
- title: "Top-down Neural Attention by Excitation Backprop"
  authors: ["Zhang, J.", "Lin, Z.", "Brandt, J.", "Shen, X.", "Sclaroff, S."]
  year: "2016"
  doi: null
  arxiv_id: "1608.00507"
- title: "Score-CAM: Score-Weighted Visual Explanations for Convolutional Neural Networks"
  authors: ["Wang, H.", "Wang, Z.", "Du, M.", "Yang, F.", "Zhang, Z.", "Ding, S.", "Mardziel, P.", "Hu, X."]
  year: "2020"
  doi: null
  arxiv_id: "1910.01279"
- title: "Towards Faithfully Interpretable NLP Systems: How Should We Define and Evaluate Faithfulness?"
  authors: ["Jacovi, A.", "Goldberg, Y."]
  year: "2020"
  doi: null
  arxiv_id: "2004.03685"
- title: "The (Un)reliability of Saliency Methods"
  authors: ["Kindermans, P.-J.", "Hooker, S.", "Adebayo, J.", "Alber, M.", "Schütt, K. T.", "Dähne, S.", "Erhan, D.", "Kim, B."]
  year: "2017"
  doi: null
  arxiv_id: "1711.00867"
- title: "Axiomatic Attribution for Deep Networks"
  authors: ["Sundararajan, M.", "Taly, A.", "Yan, Q."]
  year: "2017"
  doi: null
  arxiv_id: "1703.01365"
- title: "Shortcut Learning in Deep Neural Networks"
  authors: ["Geirhos, R.", "Jacobsen, J.-H.", "Michaelis, C.", "Zemel, R.", "Brendel, W.", "Bethge, M.", "Wichmann, F. A."]
  year: "2020"
  doi: null
  arxiv_id: "2004.07780"
- title: "Assessing the Trustworthiness of Saliency Maps for Localizing Abnormalities in Medical Imaging"
  authors: ["Arun, N.", "et al."]
  year: "2021"
  doi: null
  arxiv_id: "2008.02766"
  note: "[UNVERIFIED] author list abbreviated; confirm venue (Radiology: Artificial Intelligence)"
- title: "Benchmarking saliency methods for chest X-ray interpretation"
  authors: ["Saporta, A.", "et al."]
  year: "2022"
  doi: null
  arxiv_id: null
  note: "[UNVERIFIED] Nature Machine Intelligence; look up DOI"
- title: "The false hope of current approaches to explainable artificial intelligence in health care"
  authors: ["Ghassemi, M.", "Oakden-Rayner, L.", "Beam, A. L."]
  year: "2021"
  doi: null
  arxiv_id: null
  note: "[UNVERIFIED metadata] The Lancet Digital Health; look up DOI"
```

### Questions for Authors
1. Per test patch, does the change in tumour logit when the window is hidden correlate with rho_C, and does the sign of the architecture difference survive on other seeds?
2. Under a Grad-CAM-ordered deletion curve, is EfficientNet's Grad-CAM more or less faithful than ConvNeXt's? If more, how would you restate "Grad-CAM can mislead"?
3. Does the released PCam metadata let you separate positives with tumour only in the centre and negatives with tumour only outside it, and what are the error rates in those strata?
4. Who do you envisage running the intervention check in practice — tool builders during validation, or pathologists per case?

### Minor Issues
- §3.5: state how all-zero Grad-CAM maps (common for TN after ReLU) are handled in rho_C.
- §5.3: "its explanations look centre-focused" — 0.187 still leaves about 81% of mass outside the window; "more centre-weighted" is more accurate.
- Fig. 5 caption: specify ConvNeXt seed 0 and that patches are all tumour/normal, not TP/TN.
- Findings box: "Grad-CAM can mislead" is fine; align abstract/conclusion wording with this existence framing.

### Recommendation Signal
**Major Revision** — repairable with existing trained models: reframe rho_C as plausibility, add a per-patch and map-guided (deletion/insertion) faithfulness test, replicate over seeds, narrow the generality of the Grad-CAM claim, and stratify errors by tumour configuration to substantiate the stakeholder discussion.
