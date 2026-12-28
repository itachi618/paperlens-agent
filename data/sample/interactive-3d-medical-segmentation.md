# Interactive Promptable Segmentation for 3D Medical Images (Sample Note)

> SAMPLE NOTE: This is an original, paraphrased summary written for the
> PaperLens demo corpus. It is inspired by the research direction of
> promptable 3D medical segmentation models such as VISTA3D (CVPR 2025),
> but it is not the paper text and its numbers are illustrative only.

## Abstract

Automatic segmentation of organs and lesions in 3D CT and MRI volumes
usually requires training a separate specialist model for every task.
This work explores a single interactive model that segments many
anatomical structures automatically and accepts point clicks to correct
its mistakes, so a clinician can fix a mask in seconds instead of
annotating slice by slice.

## Introduction

Manual delineation of 3D medical images is slow and tedious, yet
downstream diagnosis and treatment planning depend on accurate masks.
Unlike natural images, the set of clinically relevant anatomical
structures is finite, which makes a unified foundation-style model
plausible. The key requirement is not only accuracy but a workflow that
genuinely reduces human effort.

## Method

The model combines an automatic segmentation head for known structures
with an interactive head conditioned on point prompts. Training mixes
fully labeled volumes with simulated clicks sampled from error regions,
so the network learns to respond to corrections. At inference time the
user can accept the automatic mask, click on a missed region to add it,
or click on a false positive to remove it.

## Experiments

Experiments on public CT benchmarks compare the unified model against
per-task specialist baselines using Dice score and inference time. The
automatic mode is competitive with specialists on common organs, and a
small number of corrective clicks closes most of the remaining gap on
hard structures such as small lesions. Annotation-time studies suggest
the interactive workflow is several times faster than manual editing.

## Limitations

Performance drops on rare pathologies and on scanners whose contrast
differs strongly from the training distribution. Click-based correction
still requires a trained user, and the model does not explain its
uncertainty, so reviewers cannot easily see which regions deserve
attention first.

## Conclusion

A unified interactive segmentation model can replace many specialist
models and turn annotation into a fast correction loop, provided its
failure modes on unusual cases are handled by human review.
