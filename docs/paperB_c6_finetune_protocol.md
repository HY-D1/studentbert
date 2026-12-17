# C6 fine-tuning protocol and pilot (details the design leaves open)

Companion to docs/paperB_c6_vision_design.md (md5 1dfd7a9a), which stays unchanged. That file fixes
the recipe (full fine-tuning with a new linear head; AdamW, weight decay 0.05, batch 64, 10 epochs,
cosine schedule with 1 epoch of linear warmup, random resized crop with scale 0.5 to 1 and
horizontal flip, float16 autocast with a gradient scaler, final epoch evaluated), the learning-rate
grids, the seeds and the pilot size. This file fixes the implementation details it does not name.
It is written on 2026-12-17, after the frozen side ran (RESULTS.md not yet patched) and before any
fine-tuning run; it changes no outcome, estimator or reading rule. Script: scripts/c6_finetune.py.

## Network

- Backbone: the module the frozen features came from (scripts/c6_extract.py), so the fine-tuned
  network is the frozen feature map plus one new layer. Standard zoo: torchvision IMAGENET1K_V1 with
  its fc or classifier replaced by an identity (this also drops the dropout inside the MobileNetV2
  and MNASNet classifiers). Heterogeneous zoo: timm with num_classes=0, output
  forward_head(forward_features(x), pre_logits=True); DINOv2 at img_size 224.
- Head: one torch.nn.Linear(feature dimension, number of classes) with PyTorch's default
  initialization, created after the run's seed is set, the same for both zoos.
- Auxiliary heads off: GoogLeNet and Inception v3 run without their auxiliary classifiers
  (aux_logits False, auxiliary modules removed), so every model has one loss.
- Stochastic depth and dropout: the library defaults with num_classes=0 (timm drop_path_rate 0).
- Number of classes: the distinct training labels of the target, which must be 0 to K-1.

## Data and optimization

- Training transform: RandomResizedCrop to the checkpoint's input size (scale 0.5 to 1, default
  aspect ratios, the checkpoint's interpolation), RandomHorizontalFlip, ToTensor, Normalize with the
  checkpoint's mean and std. Evaluation transform: the checkpoint's own (the one used for the frozen
  features). Images are the setup job's splits; labels are checked against the splits file.
- Batches: 64, shuffled each epoch by a generator seeded with the run's seed, drop_last=True (a
  last partial batch is dropped, so no batch is smaller than 64; at most 63 images per epoch).
- AdamW (torch defaults besides lr and weight decay 0.05), weight decay on every parameter, one
  learning rate for backbone and head.
- Schedule per optimizer step s (0-based), with W the steps of one epoch and T those of 10 epochs:
  factor (s + 1) / W for s below W, else 0.5 (1 + cos(pi (s - W) / (T - W))).
- float16 autocast and torch.amp.GradScaler on the GPU; no gradient clipping; no label smoothing.
- Seeds: random, numpy and torch seeded with the run's seed (src/utils.py set_seed) before the
  network is built. GPU kernels are not made deterministic.

## Outputs per run

<out>/<target>/<model>/lr<rate>_seed<seed>.json (accuracies on validation and test in points,
training loss per epoch, count of non-finite losses, seconds, peak GPU memory, GPU name, library
versions, input size, feature dimension, md5 of the predictions file) and .npz (validation and test
predictions with their labels). A run that raises writes .error.txt with the traceback and is
retried on the next invocation; existing .json files are skipped.

## Pilot

- Runs: CIFAR-100, seed 42, the zoo's 3 learning rates, 2 models per zoo (12 runs), as the design
  says. Models, by a rule fixed here: in each zoo, the slowest and the fastest CIFAR-100 frozen
  extraction (seconds in the extract logs; the job of 2026-12-16): standard resnet152 (146.6 s) and
  mnasnet1_0 (23.5 s); heterogeneous vit_base_patch14_dinov2.lvd142m (338.0 s) and
  convnext_base.fb_in1k (243.2 s). This brackets the time per run and covers both architectures of
  the heterogeneous zoo. Before the GPU pilot, a CPU test builds all 23 networks without pretrained
  weights and runs a training-mode forward pass (catches head and auxiliary-output errors).
- Projection (scripts/c6_pilot_report.py): in each zoo, r = mean over its 6 pilot runs of run
  seconds divided by that model's CIFAR-100 extraction seconds; projected GPU-hours = sum over the
  zoo's models and the 4 targets of 9 x r x extraction seconds / 3600, summed over both zoos. It is
  an estimate (extraction and training may run on different GPU types; the report names both).
  Above 300 GPU-hours, the design's amendment applies (training cap 5,000) before launch.
- A failure (an error, a non-finite loss, or accuracy at chance level, 1 point on CIFAR-100) is
  reported. Any fix is a new amendment committed before launch; the pilot runs then count as main
  runs only if the fix does not change them, as the design says.
