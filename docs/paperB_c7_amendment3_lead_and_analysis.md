# C7 amendment 3: LEAD settings and the analysis details the design left open

Amends docs/paperB_c7_estimators_design.md (with amendments 1 and 2). Written on 2026-12-18, before
any LEAD score and before any C7 rank correlation with a gold was computed. At that time the
c7r2 scores of SFDA, PED, TransRate and GBC existed (code b3c55f3) and had been checked only for
md5s, row counts, status and agreement between two compute nodes (score rankings per target,
not against any gold).

## LEAD (source: ours, from the paper)

No code by the authors was found (amendment 2). The implementation follows the paper (Hu et al.,
arXiv 2507.14559 v1): Section 3.3, Section 4.1, Section 5.1 and Appendix Algorithm 1 and
Eq. (24). Settings the paper states are used as stated; settings it leaves open are fixed here.

Stated by the paper:
- Initial state: a one-vs-rest multi-class SVM fit on the target features and labels, its
  prediction values normalized to class probabilities (loginit).
- Head: a randomly initialized MLP with two hidden layers of widths 1024 and 2048 after the
  frozen backbone (here: on the cached C6 features), output dimension K.
- NTK per class: S = 64 samples of the class, Phi[u, v] = gradient of the sum of the K outputs at
  sample u dotted with the same at sample v, gradients over the MLP parameters only; lambda =
  the mean eigenvalue of Phi.
- Final state per sample of class k: (1 - c_k) * onehot(y) + c_k * loginit(x), with
  c_k = exp(-lambda_k * t) and time t = 1; score = minus the cross-entropy of the final state
  against the label, averaged over all training samples (higher is better).

Fixed here (the paper does not say):
- Time unit: the paper keeps "the unit as 1e6"; read as c_k = exp(-lambda_k * t / 1e6). The
  other reading, exp(-lambda_k * t * 1e6), sends every c_k to 0 and gives every model the same
  score, which cannot rank.
- SVM: scikit-learn LinearSVC (one-vs-rest, squared hinge, C = 1, primal solver dual=False,
  random_state 0), fit and predicted on the same training features, as SFDA, PED and LogME score
  in-sample. Normalization: softmax over the K decision values.
- MLP: ReLU activations; weights He-normal (standard deviation sqrt(2 / fan_in), the paper cites
  He et al. for the initialization), biases zero; biases are parameters of the NTK.
- Randomness: one numpy generator with seed 0 per score draws the MLP weights and then the S
  samples of each class (without replacement; all samples when a class has fewer than 64).
- Computation in float64. The NTK is computed in closed form from the layer activations and
  backpropagated signals (exact for this MLP; a test checks it against autograd).
- LEAD needs at least 3 classes; all four C6 targets have 8 or more.
- The scorer prints the minimum, median and maximum c_k per score, so a reader can see whether
  the dynamics term is active (c_k near 1 means the score is the SVM cross-entropy alone; near 0
  means every sample is pulled to its label).

LEAD runs through scripts/c7_score.py like the other four estimators, on both zoos, as its own
jobs; the four earlier score files are not rerun.

## Analysis details

- Weighted Kendall tau (Outcome 2 and 4): scipy.stats.weightedtau(score, gold) with its defaults,
  score first, as the official SFDA and PED code calls it (rank_correlation.py,
  w_kendall_metric, both repositories at the commits pinned in amendment 2).
- Outcome 4 inputs: configs/c7/published_tauw.tsv, copied on 2026-12-18 and checked against the
  rendered PDF pages: SFDA Table 1 (page 10; LogME and SFDA) and LEAD Table 1 (page 6; LogME,
  SFDA, GBC, PED and LEAD), CIFAR-100 and Pets only. The PED paper publishes tau_w only for a
  self-supervised zoo, so no PED-paper value enters Outcome 4; TransRate has no published value
  on these targets in these papers. Our value is tau_w of each estimator's score against the
  LogME Table 5 golds (configs/c6/logme2021_table5.tsv) over the 9 standard models those golds
  cover. Their zoos (11 or 12 models) and golds (their own fine-tuning) differ from ours, so
  Outcome 4 is descriptive and not a gate, as the design says.
- Outcomes 1 and 3 reuse the C6 definitions and functions (analysis/paperB_c6_vision.py) for
  rho, top-1, regret and the H1 and H2 counts; the script reproduces the C6 H-score and LogME
  values of benchmark_final/paperB_c6_vision.tsv and stops if any differs.
- Scores with a status other than "ok" are dropped from that estimator's ranking and counted
  (design: not scorable, never imputed).
- The four earlier estimators were scored on two compute nodes for the standard zoo (first
  attempt and the c7r2 rerun); TransRate and GBC scores differ by at most 3.2e-6 relative
  between nodes, with the same per-target rankings. The c7r2 files are the record.
