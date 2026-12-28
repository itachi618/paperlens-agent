# Promptable Lesion Segmentation in PET Imaging (Sample Note)

> SAMPLE NOTE: This is an original, paraphrased summary written for the
> PaperLens demo corpus. It is inspired by the research direction of
> promptable PET segmentation models such as SegAnyPET (ICCV 2025), but
> it is not the paper text and its numbers are illustrative only.

## Abstract

Positron emission tomography (PET) highlights metabolically active
tissue, which makes it valuable for finding tumors, but PET images are
noisy, low resolution, and hard to segment. This work studies a
promptable segmentation model for PET lesions that accepts point or box
prompts and generalizes across cancer types and imaging centers.

## Introduction

Lesion masks in PET support staging, treatment response assessment, and
radiation planning. Manual contouring is inconsistent because lesion
boundaries are blurry and uptake varies between patients. A model that
responds to simple prompts could standardize contouring while keeping
the physician in control.

## Method

The approach adapts a promptable segmentation architecture to PET by
normalizing uptake values, augmenting with simulated noise and blur, and
training with prompts sampled from reference masks. A multi-scale
encoder captures both the bright lesion core and its faint halo, which
matters because the visible boundary depends on the display threshold.

## Experiments

Evaluation covers several PET datasets with different tracers and tumor
types, reporting Dice score and lesion-wise detection sensitivity. The
promptable model transfers to unseen centers better than fixed
thresholding and fully automatic baselines, and one or two prompts per
lesion substantially improve boundary accuracy.

## Limitations

Very small lesions near high-uptake organs such as the bladder remain
difficult, and physiological uptake can be mistaken for disease. The
method depends on prompt quality, and prospective clinical validation
is still needed before routine use.

## Conclusion

Promptable segmentation is a practical fit for PET because it combines
learned appearance priors with physician guidance, but ambiguous uptake
patterns still require expert judgment.
