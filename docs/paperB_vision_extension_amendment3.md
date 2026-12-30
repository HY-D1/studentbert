# Amendment 3 to docs/paperB_vision_extension_design.md: one LP-FT case in 32-bit precision

Written on 2026-12-30, after experiments 1 and 2 and the other runs of experiment 3 finished. It concerns
one case of experiment 3a: LP-FT of densenet121 on Pets (standard zoo, rate 1e-4, seeds 42, 1, 2).

Known when this is written: the outcomes of experiments 1 and 2, the reports of 3c and 5e, the normal
fine-tuning result of this case (90.94 against a frozen reference of 91.50, test accuracy in points), and
that the 45 other runs of experiment 3 finished. Of those runs only the start accuracy, the reference on
the validation images and the count of non-finite losses were looked at. No LP-FT or block test accuracy
was read, and no report of 3a or 3b exists.

## What was found

The job stopped at its start check on both tries (13125060 and 13127073), before any training step. The
check asks that the model with the frozen readout as its head is within 1.0 point of the frozen reference
on the validation images. The start accuracy was 2.72, the reference 92.80.

The readout itself is right: its refit has the same number of correct validation and test images as the
record. The cause is the number format. Prediction and training use 16-bit floating point (float16) on the
GPU, whose largest value is 65,504. In the saved readout (md5 ab8aa6eb443aa849839152deb6251a90), 26 of the
37 weights of one feature (index 700 of 1,024) are larger than that, up to 570,206; the median over features
of the largest weight is 0.19. The readout divides each feature by its standard deviation, so a feature that
is almost constant on the training images gets a very large weight. In float16 these weights become infinite,
the outputs are not numbers, and the first class is predicted for every image. The first class has 2.72% of
the validation images, which is the start accuracy.

## What changes

For this case only, the whole model runs in 32-bit floating point (float32) in the start check, the training
and the evaluation. Readout, rate, seeds, epochs, batch size, optimizer, data order, the start check and its
limit of 1.0 point stay. scripts/c6x_adapt_fp32.py does this by calling scripts/c6x_adapt.py with a model
that switches the 16-bit mode off, and each record says so ("precision": "float32"). The report script stays
the same.

Two other fixes were not chosen. Running only the head in float32 would leave gradients of the same size in
the 16-bit part, so steps would be skipped. Setting the weights of the feature to zero would change the
readout, so LP-FT would no longer start from the recorded reference.

The job is sent once, and once more after an error, a node fault or a timeout. If the start check fails
again, or the second try fails, the case is listed as failed without LP-FT runs. The report script needs
every run on the list, so in that event alone a new script makes the same report without this case.

## Limits

- The very large weights stay in the head. If the feature is no longer almost constant on augmented training
  images, the first steps can be unstable. A poor result is a result and stays, as in the design.
- This is the one LP-FT case in another precision. The report script prints neither the precision nor a count
  without this case. The RESULTS.md section on 3a states the precision and gives that count, taken from the
  row of each case in the report.

All other rules are unchanged.
