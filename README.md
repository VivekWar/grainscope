# GrainScope

GrainScope segments steel micrographs, measures connected regions and helps a reviewer find errors. The experiment trains a small U-Net on a CPU. A separate registration module aligns overlapping microscope tiles.

**On 36 images from six held-out specimens, the U-Net achieved mean Dice 0.725 versus 0.438 for local thresholding.** Counting remains exploratory. The masks identify foreground regions and do not assign individual particle identities.

## Run locally

Install uv, curl and Make. From this directory, run the following with Python 3.12.

```sh
make demo
make test
make view
```

The first command creates a virtual environment, downloads and checks the data, audits all frames, trains for 16 epochs and generates the review report. No API keys are required. The dataset archive is about 208 MB. A GPU is optional and the supplied training path uses the CPU.

Open [GrainScope](http://127.0.0.1:8093/) while the server runs or open `runs/review/index.html` directly. The report is self-contained within the review directory. Switch between the original frame, prediction, reference and errors. Coral marks false positives and amber marks missed pixels. Sort by uncertainty to prioritize review, or by lowest Dice when a reference exists.

For a cached run, `make audit` checks the splits and `make benchmark` rebuilds the report from `runs/model.pt`. Training is reproducible with the recorded seed, though floating point details may differ across systems. The raw archive, checkpoint and generated images stay local.

## Analyze another image

```sh
.venv/bin/python -m micro analyze sample.tif
```

Use an 8-bit grayscale or RGB image from a comparable microscope setup. Supply `--pixel-um` only with a known calibration in micrometers per pixel. The command writes a binary mask, outline image, measurements JSON and a per-region CSV under `runs/analysis/sample/`. It rejects flat frames. The region count includes border objects. The median area-equivalent diameter excludes them. The optional physical units assume square pixels.

## Evaluation

The [manifest](benchmarks/manifest.csv) records the source split, new split, specimen ID and image quality for all 550 frames. The segmentation task uses the A subset and treats mask value 1 as the positive class. The other label schemes are excluded. Of 261 A images, 23 lack specimen metadata and remain outside the experiment.

The original A split has 22 known specimen IDs in more than one partition, including 20 shared by training and test. This experiment shuffles the sorted specimen IDs with seed 2027 before assigning entire groups. The [partition check](benchmarks/partition.json) found zero shared IDs or flagged exact or near duplicates across the new A partitions. Thumbnail similarity is a heuristic and can miss crops or rotations. The specimen IDs come from a separate metadata archive joined by micrograph number.

| Partition | Specimens | Frames |
|---|---:|---:|
| Training | 18 | 168 |
| Validation | 5 | 34 |
| Test | 6 | 36 |

The model sees two random 128 × 128 crops per training frame per epoch, with flips and quarter turns. The loss combines binary cross entropy and soft Dice. Full-frame validation selected epoch 15 and a probability threshold of 0.6. The baseline comparison used Otsu on the full image or on the residual after Gaussian background subtraction. Validation selected the latter. No test images were used for training or threshold selection. One source training example inspected to understand the label format was reassigned to the specimen-level test partition.

| Test measure | Result |
|---|---:|
| Global Otsu mean Dice | 0.408 |
| Local Otsu mean Dice | 0.438 |
| U-Net mean Dice | 0.725 |
| U-Net mean IoU | 0.584 |
| U-Net Dice averaged equally over specimens | 0.711 |
| Mean absolute foreground area error | 2.11 percentage points |

The U-Net beat local Otsu on 34 of 36 images. Average Dice varied from 0.556 to 0.816 across specimens. These six specimens support a small internal comparison. Generalization to other laboratories remains untested. The review score averages `4p(1-p)` over pixels and is a prioritization heuristic, not a calibrated error probability.

**Region counts.** The raw mean absolute error was 139.1 connected regions per frame. After seeing the raw error, a secondary analysis selected a 32-pixel minimum area on validation from the powers of two from 1 through 64. It reduced test count error to 71.9 regions per frame. Both counts are visible in the report. The filter leaves the reported pixel scores unchanged. Touching particles can merge, small objects can disappear and one fragmented particle can contribute several regions. Use the output for visual review.

[Per-frame results](benchmarks/test.csv) · [Training history](benchmarks/history.csv) · [Full metrics](benchmarks/summary.json)

## Tile registration

`micro.mosaic.stitch(tiles, origins, max_shift=8)` accepts grayscale arrays in [0, 1] with nominal top-left coordinates in (row, column) pixels. It estimates pairwise translations from overlap, solves a weighted position system, and feathers the result. Low-confidence matches are rejected. Inspect the diagnostic fields for disconnected components and nominal fallbacks.

The [registration check](benchmarks/registration.csv) took nine overlapping crops from each of 36 real images, perturbed nominal positions by up to three pixels per axis and added intensity offsets and noise. The first tile was fixed. The mean error across the remaining tile origins fell from 2.61 pixels to zero in this controlled integer-translation simulation. Rotation, drift, lens distortion and independently acquired scans were not tested.

## Data and attribution

- WUT-AI-AI4Mat, [Microscopy image segmentation datasets with mask annotations](https://doi.org/10.5281/zenodo.24402746), UHCS archive, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This project changes the split, maps the masks to a binary target and generates evaluation overlays.
- Hecht, DeCost, Francis, Holm, Picard and Webler, [Ultrahigh Carbon Steel Micrographs](https://hdl.handle.net/11256/940). The specimen mapping comes from [the UHCS segmentation repository](https://github.com/bdecost/uhcs-segment/tree/7aea6f37f5246bb2570e0300f224db7f186a5fc3/data). See the [original metallography study](https://doi.org/10.1017/S1431927618015635).
- The [loader](micro/dataset.py) pins both data sources by SHA-256. This repository includes derived metrics and code. The original micrographs and masks are fetched separately.
