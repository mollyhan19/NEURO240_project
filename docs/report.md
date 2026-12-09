# Decodable vs. Used: Tracing the Causal Role of Grammatical Number in a Language Model

Molly Han, Xiaoman Xu | Harvard University

NEURO 240 / PHYS 240 | December 14, 2026

## Abstract

Successful linear decoding does not establish whether a model uses the decoded information. We study grammatical-number agreement in Pythia-160M using noun-held-out probing, concept erasure, activation patching, attention knockout, and head-level interventions. Number remains widely decodable, but behavioral sensitivity shifts from the subject to the last prefix token around layers 6–7. Original probe-coordinate patching substantially changes verb predictions. Attention interventions support distributed transfer, with a prominent contribution from the training-selected head L7H4. After localized erasure, decoding recovers despite incomplete behavioral recovery. Condition-matched patching shows that recovered logistic coordinates retain causal efficacy, although complementary and full-state replacements have larger effects. These findings distinguish information accessibility, causal efficacy under intervention, and native computational use.

## 1. Introduction

Linear probes reveal information accessible in neural representations, but a classifier may exploit a correlate that the underlying model does not use. Conversely, localized erasure may have little effect if related information remains elsewhere or can be reconstructed. Neither high decoding accuracy nor weak erasure effects alone establish computational relevance.

Grammatical number offers a controlled test. In “The dog next to the rivers,” the correct continuation is “is”: the verb agrees with the singular subject rather than the nearby plural attractor. Independently varying subject and attractor number permits matched behavioral contrasts and position-specific interventions.

We investigate four questions in frozen Pythia-160M: where number is decodable versus behaviorally consequential; whether probe-aligned coordinates can control predictions; which positions and attention components support number transfer; and whether representations recovered after erasure influence behavior. Our initial finding—high early last-token decoding with little erasure effect—motivates progressively targeted experiments. Our contribution is this integrated, controlled investigation in an autoregressive agreement task, rather than identification of a complete grammatical-number circuit.

## 2. Related Work

Diagnostic probes characterize predictive information across layers [1], and structural probes recover syntactic relationships from contextual representations [2]. Probe performance nevertheless reflects both representation content and decoder capabilities. Hewitt and Liang’s word-type control tasks [3] motivate selectivity checks for lexical memorization. We distinguish these shared-vocabulary controls from noun-held-out evaluation, which tests generalization to unseen subject identities.

INLP removes predictive linear directions iteratively [4]; amnesic probing tests behavior after removal [5]. LEACE supplies a closed-form affine eraser satisfying a linear guardedness criterion with minimal distortion [6]. Finite-sample fitting does not guarantee held-out erasure or remove higher-order structure, motivating fresh, calibrated, nonlinear, and multi-position probes.

Agreement studies test syntactic dependencies [7] and generalization beyond familiar lexical combinations [8]; BLiMP supplies broader linguistic minimal pairs [9]. Most directly related, Lasri et al. studied grammatical-number usage in BERT [10], including distinct encodings and indirect transfer. We extend this usage-oriented approach to autoregressive prediction with position-specific erasure, directional replacement, head/source interventions, and condition-matched recovery tests. We make no claim to originate the distinction between decoding and use.

Activation patching and causal tracing locate behaviorally relevant representations [11], while attention-circuit analyses identify participating components [12]. Their conclusions depend on donor construction, intervention location, metrics, and perturbation magnitude [13]. We compare full, directional, complementary, and norm-matched random edits, with bidirectional and same-number donors, to limit confounding from generic replacement.

## 3. Methods

### 3.1 Model and representation extraction

Frozen Pythia-160M [14] has 12 GPT-NeoX blocks, residual dimension 768, and 12 heads per block (64 dimensions each). Interventions use float32 evaluation mode and the pinned model/tokenizer revision 50f5173d932e8e61f858120bcb800b97af589f46. Inputs contain BOS plus a prefix excluding the target verb; right-padding masks identify valid tokens.

Layer 0 denotes embeddings; layer L denotes block L−1’s residual output, before final LayerNorm. We extract/edit the subject’s final subtoken and the last real prefix token. These coincide in simple prefixes. Forward hooks preserve untargeted positions and tensor structure and allow downstream computation to proceed.

![Figure 1](../results/report_figures/fig01_setup.png)

Figure 1. Agreement task and interventions. The next verb agrees with the subject despite a potentially conflicting attractor. Probes read, and forward-pass interventions edit, subject and last-prefix-token states; these positions coincide only in simple prefixes. For training mean μ, raw unit probe direction u, and fitted operator P, the schematic contrasts centered directional ablation with affine LEACE. Behavior is measured by correct-minus-incorrect candidate-verb logits.

### 3.2 Dataset construction and cohorts

Templates are “The S,” “The S {PP} A,” and “The S that the A {RC verb}.” S is the subject; A is the attractor. RC embedded verbs agree with A, whereas the target verb agrees with S. The generator uses 42 subject lemmas, 18 PP and 11 RC attractor lemmas, five PP phrases, five RC verb pairs, and is/are, was/were, has/have target contrasts. Seed 0 samples four examples per subject-number × attractor-number × complex-structure cell per subject lemma, plus one simple prefix per subject form. Deduplication by prefix and correct verb leaves 1,427 examples: 84 simple, 671 PP, and 672 RC.

Entire subject lemmas, including both forms, are split 29/6/7 into train/validation/test. The original partitions contain 985/204/238 items, with singular/plural counts 492/493, 102/102, and 119/119. PP/RC partitions contain 927/192/224 items. Supported all-token partitions contain 904/191/223 items. The PP/RC test cohort has 28 items per structure × congruence × subject-number cell (112 congruent and 112 incongruent); congruence means matching subject and attractor number.

Strict patching generates 224 singular/plural pairs and 448 recipients, not independent additions to the original test set. Every comparison uses its cohort-specific reference. Templates and other vocabulary are shared across noun splits: this tests controlled lexical rather than unrestricted linguistic generalization.

### 3.3 Behavior and external benchmark

For correct and incorrect verb logits, m(x) = z(correct) − z(incorrect); agreement accuracy is the proportion with m > 0. Margin loss is D(x) = m(reference) − m(edited), using clean references except in recovered patching, which uses LEACE-only references. Relative removal divides mean loss by mean reference margin and can exceed 100%. Negative margins imply attractor-number preference only on incongruent items; zero means equal logits for the two candidates, not uncertainty over the vocabulary. Flip rates condition on reference-correct recipients; mean losses include everyone.

Four BLiMP subsets [9] cover regular, irregular, relational-noun, and relative-clause agreement. Explicit verb-form sets followed by first-word suffix matching assign number labels; 30 ambiguous pairs are excluded. The remaining 3,970 examples include 2,161 singular items (54.43% majority baseline). Multi-token continuations use summed log probabilities. BLiMP supports behavioral evaluation and template-probe transfer, without causal interventions.

### 3.4 Linear probes and selectivity

Separate layer/position L2-logistic probes standardize features using training statistics. Validation accuracy selects C ∈ {0.001, 0.01, 0.1, 1}, breaking ties toward stronger regularization; maximum iterations = 2,000. With standardized coefficients β, scaler mean μs, and feature scales s, raw coefficients are w = β/s and b = b<sub>s</sub> − μsᵀw; interventions use u = w/‖w‖ without additional standardization.

Selectivity is real-label minus random word-type-label accuracy [3]. Its shared-vocabulary control uses approximately 25% Bernoulli holdout within training vocabulary (split seed 0, label seed 1), retaining the selected regularization. Arbitrary lexical labels cannot meaningfully generalize to unseen nouns, so this control remains separate from noun-held-out accuracy.

### 3.5 Erasure and residual-information diagnostics

For training mean μ and raw unit probe direction u, centered ablation is h′ = h − u[uᵀ(h − μ)]. LEACE [6] applies h′ = μ + P(h − μ), with P fitted on training number labels. concept-erasure 0.2.4 fits float64 statistics; online application is float32. Original experiments use float16-stored fitting caches; later matched PP/RC experiments use unquantized float32 activations. The fitted training class-mean constraint does not guarantee held-out or higher-order erasure.

Joint erasure fits separate subject and last-token maps. All-token erasure fits each role-frame/absolute slot, including BOS. Frames preserve role/subtoken order and require ten training items per class; four of ten qualify. Unsupported frames are excluded without fallback. Matched joint comparisons use the same supported cohort; random controls match each item/slot’s edit norm. Sequential erasers are fitted on training states generated under preceding interventions.

Fresh probes train and validate on edited representations. We report default accuracy, AUC, and validation-calibrated balanced accuracy. Calibration maximizes validation balanced accuracy over zero, ±infinity, and unique scores, breaking ties toward smaller absolute thresholds. Position-wise and fixed-frame concatenation probes test distributed residual information. Nonlinear probes use standardized features, alpha = 0.01, internal-training early stopping, and seeds 0–2: 256 hidden units/500 maximum iterations in original cached analyses, and 64 units/300 iterations in layer-6 all-token analyses.

### 3.6 Full and directional patching

Strict opposite-number donors share subject lemma, suffix, and verb pair and differ at exactly one aligned subject token. We test both donor directions. Three same-number donors per recipient change the subject lemma while preserving number, suffix, verb pair, and alignment; selection is independent of outcomes.

For δ = h<sub>d</sub> − h<sub>r</sub>, full replacement adds δ; probe replacement adds u(uᵀδ); complementary replacement adds δ − u(uᵀδ). Five random directions (seeds 0–4) match each probe edit’s norm, with sign determined by the projected donor difference. Downstream nonlinearity means these effects need not add to the full-patch effect.

### 3.7 Attention and head interventions

For standard attention [15], selected query–key logits become −infinity before softmax, with remaining weights renormalized. We cross last-query-only versus all post-subject queries with single-block versus cumulative blocks L–12 knockout; all subject subtokens are masked. Erasure-conditioned knockout starts after the edited residual output, in blocks L+1–12. The broad variant blocks last-query reads to every earlier key, including BOS, retaining self-attention and other queries.

We compare raw logistic and training plural-minus-singular mean directions by cosine and held-out transfer AUC; 200 shared label permutations provide cell-specific cosine nulls. Attention-weighted head values are mapped through each head’s output-projection block and projected onto the training layer-8 last-token class-mean unit direction. Plural-minus-singular projected gaps describe alignment, not behavioral shares.

Exploratory head analysis uses 416 validation+test PP/RC items. Causal candidates instead rank absolute gaps on 927 training items: L7H4, L12H7, L10H3, L12H11, L5H2, L8H1. L7H4 is head index 4 in zero-based block 6. Patching/mean ablation edits only the selected head at the last token before output projection. Means are unconditional clean-training means. Individual and cumulative top-k tests include same-number donors and five layer/count-matched random-head controls; these random heads are not norm-matched.

Source knockout covers subject, pooled intermediate, attractor, opening determiner, and self. Attractor/self overlap in PP; renormalization prevents additive interpretation.

### 3.8 Recovery geometry and conditional interventions

For training mean difference d = μ(plural) − μ(singular), recovered–clean cosine and norm ratios characterize alignment and signal magnitude; raw logistic alignment is measured separately. These are not causal fractions. Geometry uses the original cache-fitted layer-7 eraser; later PP/RC conditional experiments use the full-precision fit.

After layer-7 LEACE, candidate late heads are L8H1, L10H3, L12H7, L12H11. L7H4 has already run; its conditioned test uses layer-6 erasure. We compare head-only, erasure-only, attention-only, and combined conditions with matched references.

Residual diagnostics at layers 7/8/12 use float64 class means μc, covariance traces V<sub>c</sub> (ddof = 0), and mean activation norms N<sub>c</sub>. Metrics are ‖μ1 − μ0‖/√[(V1 + V0)/2], (V1 − V0)/[(V1 + V0)/2], and the analogous relative norm difference. Clean, attention-only, LEACE-only, and combined states are compared descriptively.

### 3.9 Recovered-direction patching

Donors and recipients both undergo the same full-precision PP/RC layer-7 last-token LEACE, retained during extraction and scoring, with subsequent attention intact. Recovered logistic probes fit 927 training items, select hyperparameters on 192 validation items, and convert weights to raw unit coordinates. Training class-mean directions provide a secondary analysis.

At layers 8–11, 448 strict recipients receive full, directional, complementary, same-number, and five norm-matched random replacements. Losses use recipient-specific LEACE-only references; flip rates condition on 372 LEACE-correct recipients, versus 443 clean-correct recipients. Logistic and class-mean edits have separate norm-matched controls but are not magnitude-matched to one another.

### 3.10 Uncertainty and reproducibility

Paired percentile bootstrap intervals resample seven held-out noun lemmas with replacement, retaining their items and recomputing item-weighted means. Seed 0 uses 2,000 draws for original interventions, patching, sources, heads, and recovery; 5,000 for congruence, extended attention, and unified erasure; 10,000 for joint factorial analysis. Donors/seeds are averaged within recipients where applicable; random-seed SD is reported separately. Intervals are descriptive, pointwise, and uncorrected for multiple comparisons; reused donors/templates limit inference.

Factorial interaction is I = M(A) + M(B) − M(reference) − M(AB); positive values mean extra joint margin loss. Head non-additivity instead compares joint loss minus summed individual losses. Neither identifies a unique mechanism.

Implementation uses PyTorch [16], Transformers [17], scikit-learn [18], and concept-erasure [6]. Recorded recovered-patching versions are torch 2.15.0, transformers 5.22.1, NumPy 2.5.4, pandas 3.1.0, scikit-learn 1.9.1; device MPS, eager attention, batch size 64. Checks cover identity hooks, targeting, batching, split isolation, cached/online algebra, and edit norms. Code, configurations, saved results, and reproduction commands: https://github.com/mollyhan19/NEURO240_project.

## 4. Results

### 4.1 Decodability and behavioral sensitivity diverge

![Figure 2](../results/mechanism/unified_summary/figures/fig_unified_summary.png)

Figure 2. Integrated evidence across distinct cohorts. (A) Original logistic accuracy at subject/last positions on 238 test items; dotted line: 50%. (B) Full-precision single-position LEACE margin loss on 224 matched PP/RC items. (C) Full-state (solid) and original probe-coordinate (dashed) opposite-number replacement on 448 strict recipients, pooling donor directions. (D) Individual-head replacement and training-mean ablation on those strict recipients, using training-only candidate selection. Green/black denote subject/last in A–C. Gray shading marks the observed layers-6–7 transition, not a circuit boundary. Bands/bars in B–D are 95% paired noun-cluster CIs (5,000 draws in B; 2,000 in C–D). Losses use matched clean references; cohorts must not be pooled or subtracted across panels.

On 238 original test items, clean agreement is 99.58% and mean margin 3.673 logits. Subject number is decodable throughout the model; last-token decoding rises from 59.66% at embeddings to 97.06% at layer 4 and 100% at layer 7. Yet last-token LEACE at layers 6/7/12 retains 98.32/89.08/60.92% agreement and removes 5.09/51.32/93.17% of the margin. Subject erasure shows the opposite early pattern: layer-1 agreement is 76.47% versus 99.58% for last-token erasure; at layer 7, it is 97.48% versus 89.08%.

Last-token selectivity is 0.304/0.242 at layers 7/12, whereas subject selectivity remains near zero: high subject decoding coexists with arbitrary lexical-label prediction. BLiMP agreement is 84.46% overall and 87.07/87.18/87.40/76.14% across regular/irregular/relational-noun/RC subsets. Template-trained last-token probes transfer at 91.96/92.97/88.34% accuracy in layers 7/9/12; causal transfer is untested.

### 4.2 Multiple positions contribute

On 224 matched PP/RC items, layer-7 joint erasure leaves 74.55% agreement, versus 98.66% subject-only and 86.16% last-only. Its factorial interaction is +0.023 logits [0.0005, 0.040]; PP is −0.001 [−0.045, 0.036], RC +0.048 [0.024, 0.071]. On the separate 223-item supported cohort, layer-6 all-token erasure removes 85.16% of the margin versus 43.44% for matched joint erasure, with agreement 64.13% versus 90.58%. Additional positions matter, but surviving information prevents claims of complete concept removal.

### 4.3 Original probe coordinates are causally effective

Among 443 clean-correct strict recipients, full subject-patch flips fall from 49.44% at layer 6 to 9.48% at layer 7; last-token flips rise from 1.13% to 81.94%. Both PP and RC show the crossover.

![Figure 3](../results/report_figures/fig03_directional_patching.png)

Figure 3. Original-direction patching on 448 strict PP/RC recipients, pooling donor directions. Subject (A) and last-token (B) edits compare full-state, raw logistic-coordinate, complementary, and per-item probe-norm-matched random replacements. Loss is clean minus edited verb margin (logits). Shading: 95% paired noun-cluster CIs (2,000 draws); random controls average five seeds. Full replacement is a comparison intervention, not the reference. Relative magnitudes are not exclusive or additive causal shares.

At the layer-7 last token, full replacement loses 4.760 logits, probe-coordinate replacement 4.095 [3.811, 4.394], complement 0.572, and norm-matched random edits 0.040 (seed SD 0.042). Same-number controls rarely flip predictions. Probe-coordinate flips differ by donor number: 46.88% singular, 87.67% plural. Deleting this direction removes 46.83% of the margin while fresh decoding remains 98.74%. Thus, a behaviorally effective coordinate coexists with other accessible information; these effects do not quantify exclusive contributions.

### 4.4 Erasure exposes attractor preference

![Figure 4](../results/report_figures/fig04_erasure_failure.png)

Figure 4. Erasure effects on 224 PP/RC items (112 congruent, 112 incongruent). (A–B) Layer-wise agreement and signed verb margin after subject/last-token LEACE; solid/dashed denote congruent/incongruent. Shading: 95% paired noun-cluster CIs (5,000 draws). (C–D) Empirical margin distributions after subject-layer-1 and last-layer-12 erasure, without uncertainty bands. Negative margins imply attractor-number preference only in incongruent sentences, not increased attention to attractors.

After layer-12 last-token LEACE on 224 PP/RC items, congruent agreement is 75.00% with +0.680-logit margin; incongruent agreement is 41.07% with −0.328 margin [−0.595, −0.101]. Approximately 59% of incongruent items prefer the attractor-number verb. Degradation therefore includes systematic preference reversal, not merely equal candidate logits; increased attention to attractors is not established.

### 4.5 Attention supports distributed transfer

![Figure 5](../results/report_figures/fig05_attention_extension.png)

Figure 5. Attention knockout on 224 PP/RC items. (A–B) Agreement and clean-reference margin loss cross last-query-only versus all post-subject queries with single-block versus cumulative L–12 subject-key blocking. (C–D) Cumulative-knockout margins by congruence. Shading: 95% paired noun-cluster CIs (5,000 draws). Zero margin means equal candidate logits. Remaining attention renormalizes. Knockout begins at block L; erasure-conditioned blocking instead begins after the layer-L output.

Cumulative last-query-to-subject knockout retains 98.21% PP/RC agreement despite 28.63% margin removal (238-item values: 98.32%, 26.35%). Blocking every post-subject query’s subject reads across blocks 1–12 reduces PP/RC agreement to 51.79%. Congruent/incongruent margins are +1.043/−0.970 logits, versus +0.037 pooled. Surviving direct-read knockout supports possible indirect transfer; broader knockout reveals systematic attractor preference without identifying a specific pathway.

### 4.6 Causal head validation

Early subject layers 1–6 versus late last-token layers 7–11 have mean class-mean cosine 0.195 and transfer AUC 0.696: partially shared structure, not identical directions. Exploratory L7H4 projection gap is 1.818, or 74.2% of the layer-8 residual gap along the reference direction; this is not a causal share. Causal tests use training-only selection.

![Figure 6](../results/report_figures/fig07_head_validation.png)

Figure 6. Training-selected head interventions on 448 strict recipients. (A) Individual candidates; (B) cumulative top-k opposite-number replacement and unconditional clean-training-mean ablation. Only selected last-token head components are edited before output projection. Losses use matched clean references. Solid bars/bands: 95% paired noun-cluster CIs (2,000 draws). Dashed random-head curves/bands: mean ± sample SD over five layer/count-matched selections. Random heads are not norm-matched, limiting attribution to head identity.

L7H4 opposite-number replacement loses 4.375 logits and flips 74.94% of clean-correct predictions; mean ablation loses 1.950 logits and leaves 88.39% agreement. Six-head replacement loses 6.564 logits and flips 97.97%; six-head mean ablation loses 3.188 logits and leaves 61.61% agreement. Same-number replacement yields zero flips for both. Joint-minus-summed losses are −0.136 [−0.181, −0.101] for replacement and +0.151 [0.108, 0.189] for ablation. Non-norm-matched random heads limit attribution to head identity alone.

### 4.7 Multiple sources contribute to L7H4

![Figure 7](../results/report_figures/fig08_head_sources.png)

Figure 7. L7H4 sources on 224 PP/RC items. (A) Plural-minus-singular gaps in attention-weighted source values, mapped through output projection onto the training layer-8 last-token class-mean direction. (B) Clean-reference margin loss under source-specific knockout. Bars: 95% paired noun-cluster CIs (2,000 draws). Subject/intermediate sources show positive gaps and knockout losses. Attractor/self overlap in PP, and knockout renormalizes attention; effects are neither additive nor evidence of a unique serial pathway.

On 224 PP/RC items, subject and intermediate projected class gaps are 0.688/1.021; their source knockouts lose 0.267/0.338 logits. Attractor, determiner, and self knockouts yield −0.091/−0.035/−0.032 losses. This supports multiple sources but, given renormalization and overlapping categories, not additive effects or a unique serial pathway.

### 4.8 Decoding and geometry recover after erasure

![Figure 8](../results/report_figures/fig_recovery_geometry.png)

Figure 8. Recovery under the original cache-fitted layer-7 last-token eraser (238 test items). (A) Fresh condition-matched logistic accuracy at layers 7–12; dotted line: 50%. (B) Recovered–clean cosine for training class means and raw logistic weights. (C) Recovered/clean mean-difference norm; dotted line: equal norms. B–C cover layers 8–11, excluding near-zero layer-7 and high-norm-sensitive layer-12 geometry. Points have no uncertainty bars. This condition differs from later full-precision PP/RC fits. Geometry is not a causal fraction; historical recovery states/weights were not exported for exact replay.

Original layer-7 last-token LEACE leaves chance decoding, followed by approximately 95% at layer 8 and 99% at layer 12. Sequential layers-1–6 erasure retains 97.90% agreement and approximately 99% decoding before layer-7 erasure. Joint layer-7 erasure still permits 88.39% final-layer decoding on matched PP/RC items. Historical recovered class-mean directions align increasingly with clean directions across layers 8–11 (cosines 0.55–0.89), but retain only 29–41% of their norms; raw logistic cosines are 0.28–0.51. Decoding recovery therefore need not restore the original geometry.

### 4.9 Recovery survives pathway interventions

After layer-7 LEACE, subsequent last-query-to-subject knockout reduces 224-item agreement from 86.16% to 69.20%; factorial interaction is +0.124 [0.084, 0.161] logits. Blocking all earlier reads leaves 55.36% agreement but 87.95% final-layer decoding.

![Figure 9](../results/report_figures/fig_conditioned_recovery.png)

Figure 9. Recovery on 224 PP/RC items. All conditions include layer-7 last-token LEACE. +heads replaces L8H1, L10H3, L12H7, L12H11 with unconditional clean-training means; +block prevents last-query reads to earlier keys in blocks 8–12; +both combines them. (A) Agreement; (B) fresh condition-specific layer-12 logistic accuracy at the default threshold. Descriptive values have no uncertainty bars. These heads also affect clean behavior; this is not identification of a dedicated recovery circuit.

Four late-head mean ablations lower LEACE-conditioned agreement to 60.71% and final decoding from 98.21% to 92.86%. Additional margin loss is 1.164 logits versus 1.101 without LEACE; the LEACE-specific interaction is only +0.063 [0.026, 0.095]. Combining ablation with broad blocking leaves 86.16% decoding and approximately 56% agreement. These heads affect clean behavior too; the results do not identify a dedicated recovery circuit.

### 4.10 Residual information offers another recovery explanation

Original cached layer-7 erasure yields 50% default linear accuracy but 95.38% accuracy with a 256-unit nonlinear probe. All-token erasure yields 50% default balanced accuracy in 162 slot/layer probes and 24 concatenation cells, yet validation calibration reaches 64.29% in one layer-6 RC slot and nonlinear probes detect residual structure. At layer 8 after LEACE plus late-head ablation, default accuracy is 87.95%, calibrated accuracy 98.66%, and AUC 0.997. Small score ranges and multiple inspected cells warrant caution.

The layer-7 training mean gap is approximately 9.68 × 10⁻⁶, but held-out gap decreases from 3.034 to 1.545 rather than vanishing. Normalized gaps at layers 8/12 are 0.1452/0.1887 under LEACE and 0.1256/0.1474 with later reads blocked; variance/norm differences persist. These descriptive moments support surviving linear and higher-order information without identifying the transformation that produces recovery.

### 4.11 Recovered coordinates retain causal efficacy

On 448 strict recipients, clean agreement is 98.88%, LEACE-only agreement 83.04%, and LEACE-only margin 1.444 logits. Recovered logistic accuracy is 94.64/97.32/94.64/94.20% at layers 8–11 and 97.10% at layer 12; this differs from 98.21% on the original 224 PP/RC items.

Recovered logistic-coordinate losses at layers 8–11 are 0.232 [0.204, 0.264], 0.087 [0.072, 0.101], 0.330 [0.306, 0.351], and 0.282 [0.250, 0.310] logits. Norm-matched random means are near zero (−0.0012 to 0.0129; seed SD 0.0043–0.0219). Both donor directions and structures show positive average effects. Same-number losses are −0.00345 to +0.00087 logits, with 0.27–0.81% flips. Full and complementary replacements have consistently larger effects (Fig. 10B), so recovered decoding does not imply concentration of behavioral sensitivity in one logistic coordinate.

Secondary class-mean losses are 0.275/0.257/0.839/1.000 logits. Their larger late-layer effects accompany larger edits: layer-11 mean norm is 1.869 versus 1.246 for logistic edits. Direction definitions therefore cannot be compared as equal-magnitude causal contributions.

![Figure 10](../results/mechanism/recovered_patching/figures/fig_recovered_patching.png)

Figure 10. Recovered-direction patching on 448 strict PP/RC recipients with condition-matched layer-7 LEACE donors/recipients and later attention intact. (A) Fresh logistic accuracy; horizontal lines: clean agreement (98.88%) and LEACE-only agreement (83.04%). (B) Full, recovered-logistic, complementary, and per-item logistic-norm-matched random losses at layers 8–11. (C) Logistic effects by donor direction; dashed: three-donor same-number means. (D) Logistic versus secondary class-mean edits, each with its own norm-matched random control. Losses use recipient-specific LEACE-only references. B–D bands: 95% paired noun-cluster CIs (2,000 draws), averaging donors/seeds within recipients. A and dashed controls lack intervals. Unequal logistic/class-mean edit norms prevent equal-magnitude comparison; seven noun clusters and reused donors limit inference.

## 5. Discussion

### 5.1 Accessibility, efficacy, and native use

Removal and replacement converge on a shift from early subject sensitivity to later last-token sensitivity around layers 6–7. This is stronger evidence than decoding alone, but not a sharply isolated circuit boundary. Original probe-coordinate replacement is highly effective relative to complementary and random edits, establishing causal efficacy under intervention. It does not establish that the native model computes the probe’s classifier or exclusively relies on that coordinate: downstream nonlinear transformations and correlated features may mediate the response.

### 5.2 Distributed transfer and competing preferences

Weak direct last-query knockout, stronger broad subject-read knockout, all-token erasure, and L7H4’s multiple sources support distributed transfer. L7H4 is a prominent component around the transition, not a unique pathway. Intermediate positions may acquire number through several upstream operations. Negative incongruent margins show that near-chance aggregate agreement can conceal systematic attractor preference, consistent with reduced subject influence exposing a competing bias.

### 5.3 Recovery is not restoration

Decoding persists when downstream reads and candidate heads are blocked. Held-out mean gaps and higher-order differences survive erasure, leaving local amplification/reorganization as an alternative to cross-token retrieval. Neither normalization nor MLPs have been identified as the responsible transformation. Recovered class means partially realign while logistic weights remain different; accessible information need not restore the state on which native predictions depend.

Condition-matched patching shows that recovered coordinates are not behaviorally inert, but full/complementary states remain more effective. Comparing clean and recovered effect ratios is inappropriate because references, trajectories, and magnitudes differ. Equal-norm direction comparisons and necessity tests remain open.

### 5.4 Neuroscience connection

Neural decoding likewise establishes extractable information rather than functional relevance. Position/time-dependent perturbations and post-intervention measurements help distinguish representation from computation, and decoding recovery need not imply functional recovery. This is a parallel in inferential logic; transformer layers, heads, and coordinates are not direct biological equivalents.

### 5.5 Limitations and future work

One small model and controlled English templates limit generalization; BLiMP transfer does not establish causal transfer. Seven noun clusters, reused donors/templates, and multiple comparisons qualify uncertainty. Split nouns affect 69 items: 17 include split subjects and 52 additional items only split attractors; seven occur in test. Exclusion preserves headline effects (maximum 0.77 percentage-point change; minimum refitted cosine 0.946), although early probe accuracy changes by up to 3.46 points.

Fitted LEACE constraints do not ensure held-out or nonlinear erasure. Patching may alter correlated features or create atypical states; non-additivity, attention renormalization, non-norm-matched random heads, and unequal direction-edit magnitudes limit attribution. Upstream writers and the balance of local versus cross-token recovery remain unidentified.

Original-cache static replay reproduces 26 class-mean directions and 1,352 transfer AUCs, with only floating-point cosine differences. Alternative caches yield small strict discrepancies without changing the static conclusions. Historical recovery states/weights were not exported, preventing exact independent replay; new recovered patching is separate evidence, not reconstruction of that run.

Future work should target upstream writers, recovered-coordinate necessity, equal-magnitude direction comparisons, and local recovery transformations before extending to further models and tasks.

## 6. Conclusion

Number is widely decodable, but its causal sensitivity varies across positions, layers, and intervention conditions. Erasure and replacement locate a positional transition; attention/head experiments support distributed transfer. Original and recovered probe coordinates can influence predictions, yet decoding recovery does not restore agreement or establish exclusive native use. Linear probes are useful starting points whose computational interpretation requires controlled causal evidence.

## 7. AI Reflection

Throughout this project, we used AI tools, primarily ChatGPT and Claude, to assist with background research, technical implementation, coding, and debugging. The overall research design, experimental workflow, and scientific direction were developed independently by us. We carefully reviewed AI-generated outputs and verified our findings by running experiments ourselves, conducting validation checks, consulting relevant literature, and cross-checking against independent sources. We found AI particularly useful for implementing and automating labor-intensive experiments, substantially reducing development time and manual effort. However, it was less effective at developing a coherent research framework, making methodological decisions, and maintaining a consistent scientific direction across the project. These aspects required our own critical thinking, domain understanding, and scientific judgment.

## References

[1] G. Alain and Y. Bengio. Understanding intermediate layers using linear classifier probes. arXiv:1610.01644, 2016.

[2] J. Hewitt and C. D. Manning. A Structural Probe for Finding Syntax in Word Representations. NAACL-HLT, 2019.

[3] J. Hewitt and P. Liang. Designing and Interpreting Probes with Control Tasks. EMNLP-IJCNLP, 2019.

[4] S. Ravfogel, Y. Elazar, H. Gonen, M. Twiton, and Y. Goldberg. Null It Out: Guarding Protected Attributes by Iterative Nullspace Projection. ACL, 2020.

[5] Y. Elazar, S. Ravfogel, A. Jacovi, and Y. Goldberg. Amnesic Probing: Behavioral Explanation with Amnesic Counterfactuals. TACL, 2021.

[6] N. Belrose, D. Schneider-Joseph, S. Ravfogel, R. Cotterell, E. Raff, and S. Biderman. LEACE: Perfect linear concept erasure in closed form. NeurIPS, 2023.

[7] T. Linzen, E. Dupoux, and Y. Goldberg. Assessing the Ability of LSTMs to Learn Syntax-Sensitive Dependencies. TACL, 2016.

[8] K. Gulordava, P. Bojanowski, E. Grave, T. Linzen, and M. Baroni. Colorless Green Recurrent Networks Dream Hierarchically. NAACL-HLT, 2018.

[9] A. Warstadt et al. BLiMP: The Benchmark of Linguistic Minimal Pairs for English. TACL, 2020.

[10] K. Lasri, T. Pimentel, A. Lenci, T. Poibeau, and R. Cotterell. Probing for the Usage of Grammatical Number. ACL, 2022.

[11] K. Meng, D. Bau, A. Andonian, and Y. Belinkov. Locating and Editing Factual Associations in GPT. NeurIPS, 2022.

[12] K. Wang, A. Variengien, A. Conmy, B. Shlegeris, and J. Steinhardt. Interpretability in the Wild: a Circuit for Indirect Object Identification in GPT-2 small. ICLR, 2023.

[13] F. Zhang and N. Nanda. Towards Best Practices of Activation Patching in Language Models: Metrics and Methods. ICLR, 2024.

[14] S. Biderman et al. Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling. ICML, PMLR 202, 2023.

[15] A. Vaswani et al. Attention Is All You Need. NeurIPS, 2017.

[16] A. Paszke et al. PyTorch: An Imperative Style, High-Performance Deep Learning Library. NeurIPS, 2019.

[17] T. Wolf et al. Transformers: State-of-the-Art Natural Language Processing. EMNLP: System Demonstrations, 2020.

[18] F. Pedregosa et al. Scikit-learn: Machine Learning in Python. JMLR 12:2825–2830, 2011.

