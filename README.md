# GrainScope

GrainScope segments ultrahigh-carbon steel micrographs and helps reviewers check which foreground regions the model counted. It runs a small PyTorch U-Net locally on the CPU. A separate registration module aligns overlapping microscopy tiles.

**On 36 images from six specimens, the new model reached 0.752 mean Dice and reduced mean absolute count error by 6.3% compared with the previous version.** The reference masks label foreground pixels. They cannot establish how many physical particles are in a touching cluster.

## Run locally

Install uv, curl and Make. Use Python 3.12 and run these commands from the repository root.

```sh
make demo
make test
make view
```

The first command prepares the environment, downloads and verifies the data, audits all 550 images, trains for 32 epochs, calibrates the count rule and builds the report. The archive is about 208 MB. No API keys or GPU are required. If the checkpoint and report already exist, run only `make view`.

Open [GrainScope](http://127.0.0.1:8093/).

1. Select **Count error** to start with the largest discrepancy. The first image in this run, A_micrograph517, has 215 counted regions and 449 reference regions.
2. Drag the divider in **Counted** to compare the original image with screened outlines and yellow center markers. Double-click to zoom, then drag to pan. **Errors** highlights extra pixels in coral and missed pixels in amber.
3. Choose **Analyze image** and **Try current sample** to run the same model without passing in any reference data. Alternatively, choose a local 8-bit PNG, JPEG or TIFF. Download the binary mask, counted overlay or screened region CSV.
4. Use the sample list’s **CSV** button to export the whole benchmark in the current sort order. Uploaded frames stay separate.

The viewer binds to loopback, processes one image at a time in memory and writes no uploaded files to disk. The web limit is 8 MiB, two million pixels and 16–4096 pixels per side. Use comparable steel micrographs at a similar magnification. The analysis uses the first frame of a multi-page image. No width or scale is inferred from the filename.

Opening `runs/review/index.html` directly supports offline review with the adjacent PNG files. The live analyzer requires `make view`. With a cached model, `make audit` checks data quality and `make benchmark` rebuilds the report. Restart the server after rebuilding.

## Analyze another image from the command line

```sh
.venv/bin/python -m micro analyze sample.tif
```

The CLI writes to `runs/analysis/sample/`. It rejects flat frames. Include `--pixel-um` only when you have a verified calibration in micrometers per pixel. Physical dimensions assume square pixels.

| Output | Meaning |
|---|---|
| `mask.png`, `image-pred.png`, `regions.csv` | Binary segmentation, outline and raw connected regions |
| `image-counted.png`, `counted-labels.npy`, `counted-regions.csv` | Screened overlay and integer region map with IDs matching the CSV |
| `measurements.json` | Quality flags, thresholds, raw and screened measurements |

Counts include regions touching the image border. Median area-equivalent diameter excludes those regions. Screening uses a separate probability threshold, so its region boundaries can differ from the binary segmentation.

## Evaluation

The [manifest](benchmarks/manifest.csv) records the source split, new split, specimen ID and image quality for all 550 frames. The segmentation task uses the A subset and treats mask value 1 as the positive class. The other label schemes are excluded. Of 261 A images, 23 lack specimen metadata and remain outside the experiment.

The original A split has 22 known specimen IDs in more than one partition, including 20 shared by training and test. This experiment shuffles the sorted specimen IDs with seed 2027 before assigning entire groups. The [partition check](benchmarks/partition.json) found zero shared IDs or flagged exact or near duplicates across the new A partitions. Thumbnail similarity is a heuristic and can miss crops or rotations. The specimen IDs come from a separate metadata archive joined by micrograph number.

| Partition | Specimens | Frames |
|---|---:|---:|
| Training | 18 | 168 |
| Validation | 5 | 34 |
| Test | 6 | 36 |

The U-Net receives normalized intensity, a fine-scale difference of Gaussians and local contrast corrected for background variation. Each epoch uses two random 128 × 128 crops per training image with flips and quarter turns. The loss combines binary cross entropy and soft Dice. Full-frame validation selected epoch 31 and a segmentation threshold of 0.4. Averaging four aligned probability maps from the original and its horizontal, vertical and combined reflections raised validation Dice from 0.768 to 0.775. This costs four network passes per image.

The model and count rule were selected on validation data. The test specimens were excluded from fitting, but their earlier results informed the project direction. One image inspected to understand the label format was also reassigned to the new test partition. Treat this as a repeated internal comparison on six specimens. Performance in other labs is unknown.

| Test measure | [V1](benchmarks/v1/summary.json) | [Current](benchmarks/summary.json) |
|---|---:|---:|
| Mean Dice | 0.725 | **0.752** |
| Mean IoU | 0.584 | **0.618** |
| Dice averaged equally over specimens | 0.711 | **0.739** |
| Mean absolute foreground area error | 2.11 pp | **1.80 pp** |
| Raw count MAE, regions per image | 139.11 | **100.14** |
| Screened count MAE, regions per image | 71.94 | **67.44** |

Global Otsu scored 0.408 mean Dice. Subtracting a Gaussian background before Otsu scored 0.438 and was the stronger baseline on validation. The current U-Net beat this local baseline on 34 of 36 test frames and improved over V1 on 30 of 36 frames. Mean Dice rose on all six specimens. The uncertainty sort uses mean `4p(1-p)` over pixels as a review heuristic.

### Counting and localization

Label 8-connected regions where the averaged probability reaches 0.20. Keep regions with at least 24 pixels and a peak probability of at least 0.75. A yellow marker is placed at the region pixel nearest its centroid. The same settings are saved in the checkpoint for the browser and CLI.

A good count alone can hide false detections that cancel out missed regions. To measure location, a predicted region matches an annotated one only if their mask IoU is strictly greater than 0.5. For disjoint regions this is one-to-one. Per-image region F1 is twice the number of matches divided by the sum of both counts, or 1 for two empty maps. Screening raised mean region F1 from **0.589 to 0.686** on the current model.

The [validation grid](benchmarks/calibration.csv) scores minimum areas, foreground thresholds and peak confidence thresholds. Among rules within 5% of the lowest validation count MAE, the selection favors higher region F1. On validation the best count-only rule had MAE 67.12 and F1 0.687. The chosen rule had MAE 70.09 and F1 0.695.

Absolute count error improved over V1 on 23 of 36 test images. By specimen, count MAE improved on four of six and worsened on specimens 16 and 27. For A_micrograph517, 161 regions matched, 54 predictions had no match and 288 reference regions had no match. The net error was −234. Use the overlays to inspect touching, fragmented or very small regions before interpreting the count.

[Per-frame results](benchmarks/test.csv) · [Previous results](benchmarks/v1/test.csv) · [Training history](benchmarks/history.csv) · [Full metrics](benchmarks/summary.json)

## Tile registration

`micro.mosaic.stitch(tiles, origins, max_shift=8)` accepts grayscale arrays in [0, 1] with nominal top-left coordinates in (row, column) pixels. It estimates pairwise translations from overlap, solves a weighted position system, and feathers the result. Low-confidence matches are rejected. Inspect the diagnostic fields for disconnected components and nominal fallbacks.

The [registration check](benchmarks/registration.csv) took nine overlapping crops from each of 36 real images, perturbed nominal positions by up to three pixels per axis and added intensity offsets and noise. The first tile was fixed. The mean error across the remaining tile origins fell from 2.61 pixels to zero in this controlled integer-translation simulation. Rotation, drift, lens distortion and independently acquired scans were not tested.

## Data and attribution

- WUT-AI-AI4Mat, [Microscopy image segmentation datasets with mask annotations](https://doi.org/10.5281/zenodo.24402746), UHCS archive, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This project changes the split, maps the masks to a binary target and generates evaluation overlays.
- Hecht, DeCost, Francis, Holm, Picard and Webler, [Ultrahigh Carbon Steel Micrographs](https://hdl.handle.net/11256/940). The specimen mapping comes from [the UHCS segmentation repository](https://github.com/bdecost/uhcs-segment/tree/7aea6f37f5246bb2570e0300f224db7f186a5fc3/data). See the [original metallography study](https://doi.org/10.1017/S1431927618015635).
- The [loader](micro/dataset.py) pins both data sources by SHA-256. This repository includes derived metrics and code. The original micrographs and masks are fetched separately.
