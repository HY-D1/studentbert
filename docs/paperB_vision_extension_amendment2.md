# Amendment 2 to docs/paperB_vision_extension_design.md: H-score at its ceiling on DTD, and where the refits run

Written on 2026-12-28, while experiment 2 is training. The second point also applies to 5e of
docs/paperB_seed_noise_and_checks_design.md, which uses the same refits. Known when this is written: the
estimator scores of the three new targets, and that all 16 pilot runs per new target finished. No fine-tuned
accuracy of a new target has been looked at, and no gap that uses one and no resampling result exists.

## 1. H-score on DTD, standard zoo

### What was found

The design says that with no more training images than independent features plain H-score is K - 1 for every
such model, names resnet50, resnet101, resnet152 and inception_v3 on DTD, and calls H-score and LogME not
defined when the centered training features have rank n - 1. The scoring step (job 13044087) measured rank
1,876 for these four models, not n - 1 = 1,879, so its test did not mark them. Their H-scores are K - 1 all
the same:

| model | measured rank | H-score |
|---|---|---|
| resnet50 | 1,876 | 45.99999999998164 |
| resnet101 | 1,876 | 46.00000000000378 |
| resnet152 | 1,876 | 45.99999999994857 |
| inception_v3 | 1,876 | 46.00000000000411 |

DTD has K = 47 classes. The four values differ only by rounding error, so their order carries no information.
The seven other models lie between 25.68 and 40.30. Why the rank is 3 below n - 1 was not checked. LogME is
already marked for these four and for densenet201, because its code stops there.

### What changes

An H-score within 1e-6 of K - 1, its largest possible value, is not defined. The condition on the rank stays
beside it. As the design already says, a target with such a model is left out of every mean, interval and test
of that score in that zoo, so DTD leaves them for H-score as it does for LogME in the standard zoo. The
secondary row on training plus validation images stays (H-scores 21.57 to 36.57). The rule is applied to all
six tables of the new targets by scripts/c6x_hscore_ceiling.py, which changes the status column only and keeps
the original table.

## 2. Where the refits of the frozen readouts run

### What was found

A refit is accepted if its numbers of correct validation and test images are within 2 of the record. Both
refit jobs stopped on this rule on 2026-12-28:

| job | node | refits accepted before the stop | stopped at | validation | test |
|---|---|---|---|---|---|
| 13044086, standard | c0687 | 4 on CIFAR-100, all with differences of at most 2 | densenet121 on CIFAR-100 | -1 | +3 |
| 13044091, heterogeneous | c0625 | 12 on CIFAR-100 and 3 on Pets, 14 of them exact | vit_base_patch16_224.mae on Pets | +1 | +6 |

RESULTS.md 14.18 met the same dependence on the node. There, refits on the node that made the record, or on one
of its CPU type, matched all 24 readouts exactly.

### What changes

The rule of 2 images stays. The refits run as one job per zoo and target, with the 8 CPUs and 32 GB of the C6
scoring jobs and, as in the readout jobs of 14.18, no thread variable, on the nodes below in this order. The
first node on which every model of the target is accepted is used. A larger difference ends the attempt on that
node only. A job that stops for another reason is sent once more to the same node, then the next node is taken.

| zoo | target | node of the C6 record | nodes, in order |
|---|---|---|---|
| standard | CIFAR-100 | d0097 | d0097, d0038, d0142 |
| standard | Pets | d0142 | d0142, d0146 |
| standard | EuroSAT | d0144 (draining) | d0142, d0146 |
| standard | BloodMNIST | d0146 | d0146, d0142 |
| heterogeneous | CIFAR-100 | d0147 (drained) | d0142, d0146, c0625 |
| heterogeneous | Pets | c3022 (down) | up to two free 20-CPU nodes whose names start with c3, picked once by name, then d0142 |
| heterogeneous | EuroSAT | d0031 | d0038, d0031 |
| heterogeneous | BloodMNIST | d0142 | d0142, d0146 |

d0142, d0144, d0146 and d0147 all have 128 CPUs; d0038 gave the EuroSAT readouts of 14.18. A node that is down
or draining when its turn comes is skipped. The choice looks only at the agreement with the recorded frozen
accuracies, never at a fine-tuned accuracy, a gap or an interval. Every attempt, with its node, CPU model and
differences, is reported, the two above included.

The refits of a zoo are used once all four targets are accepted. If a zoo is still open when experiment 2 and
its outcomes are done, the job runner sends that zoo's stopped job a second time, on a node the scheduler
picks; the 2-image rule decides on it in the same way, for the whole zoo. If that fails too, 5e and the LP-FT
cases that need refits of that zoo wait for another amendment.

All other rules are unchanged.
