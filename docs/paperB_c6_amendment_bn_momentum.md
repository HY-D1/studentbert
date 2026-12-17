# C6 amendment: BatchNorm momentum 0.1 in every network (before launch)

Amends docs/paperB_c6_finetune_protocol.md (md5 85992c3e, unchanged) after the 12-run pilot of
2026-12-17 (report benchmark_final/c6_pilot_report.md, md5 d6543ddc) and before any main run.
Decided by Harry on 2026-12-17. The design (docs/paperB_c6_vision_design.md) is unchanged.

## Finding in the pilot

mnasnet1_0 on CIFAR-100, seed 42: fine-tuned validation accuracy 49.20, 52.10 and 22.00 at rates
1e-4, 3e-4 and 1e-3, against 65.90 for its frozen logistic reference, with a final training loss of
0.1371 at 1e-3. The other three pilot models exceed their frozen reference at their best rate.
torchvision's MNASNet builds its BatchNorm layers with momentum 1 - 0.9997 (a value taken from the
TensorFlow original), against PyTorch's default 0.1 in the other standard models. At that momentum
the running statistics move little in 10 epochs, so evaluation in eval mode uses statistics that no
longer match the fine-tuned weights. This is the likely cause; the rerun below tests it.

## Change

- Every BatchNorm layer of every network gets momentum 0.1 (PyTorch's default) after it is built and
  before training (scripts/c6_finetune.py build_model). The run record lists the momentum values
  found before the change and the number of layers changed.
- Expected: only mnasnet1_0 changes. The CPU test asserts that every BatchNorm layer has momentum 0.1
  after the build and that layers change in mnasnet1_0 and in no other network; if that fails, the
  launch waits.
- Each run record now carries the md5 of scripts/c6_finetune.py.

## Pilot runs

- The 3 mnasnet1_0 pilot runs are moved aside (not deleted) to
  /projects/algl/dai.hany/c6_runs_superseded/ and rerun with the change.
- The other 9 pilot runs count as main runs: the change leaves their computation unchanged (no
  BatchNorm layer of theirs changes, which the test checks). Their records predate the md5 field.
- The projection is recomputed with the rerun mnasnet1_0 seconds (new report file).

## Reading

The 3 superseded runs are reported with the C6 section as a pilot finding, with this amendment. A
rerun that still trails the frozen reference is reported as found; the recipe is not changed again
for it without a new amendment.
