# ct-lung-involvement-graphcut

Measuring how much of each lung is infected by COVID-19 on chest CT, using classical segmentation (Otsu thresholding + graph cut). 

## Goal

Radiologists judge COVID-19 severity on CT by how much of the lung is affected, usually by eye. This project computes that number automatically, **% of each lung infected**.

## Dataset

**COVID-19 CT Lung and Infection Segmentation Dataset** (Ma et al., 2020): 20 CT scans with left lung, right lung and infection labeled by radiologists.
https://zenodo.org/records/3757476

Download the scans, `Lung_Mask.zip` and `Infection_Mask.zip`, and unzip into `data/`:

```
data/
  COVID-19-CT-Seg_20cases/
  Lung_Mask/
  Infection_Mask/
```

The data is not included in this repo.

**Note:** the 10 `coronacases` scans are in Hounsfield units (about -1000 and up). The 10 `radiopaedia` scans were already converted to 0-255 images, so their original HU values are lost. Every threshold in this project is computed from each scan's own histogram, so the same method works on both. Results are reported separately for the two sources.

## How it works

1. **Lung mask** (`src/lung.py`): Otsu threshold to find air-like pixels, remove air outside the body, keep the two largest regions, fill small holes left by vessels.
2. **Smoothing** (`src/infection.py`): average each lung pixel with its neighbors, using only lung pixels (so the chest wall doesn't leak in).
3. **Baseline**: Otsu threshold on the smoothed lung pixels. Brighter than the threshold = infected.
4. **Graph cut**: the same Otsu threshold as the data term, plus a smoothness term that penalizes neighboring pixels with different labels. Solved exactly with max-flow / min-cut (PyMaxflow). This removes thin bright structures like small vessels and keeps patches of infection.
5. **% involvement**: infected pixels / lung pixels x 100, for each lung.

The infection step uses the radiologist lung masks, so it is tested on its own. The automatic lung mask cuts out dense infection near the lung wall (see results).

## Tuning and testing

- **Tuning scans (5):** coronacases_001, coronacases_004, radiopaedia_10_85902_1, radiopaedia_14_85914_0, radiopaedia_29_86491_1
- **Test scans (15):** all others
- Settings were chosen on the tuning scans only, then fixed.
- **Rule for the smoothness weight (lambda):** highest Dice among values whose % error is no worse than plain Otsu. Chosen: **lambda = 8**, blur sigma = 2 pixels.

## How to run

```bash
conda env create -f environment.yml
conda activate lungct
```

Run the notebooks in order with the "Python (lungct)" kernel:

| Notebook | What it does |
|---|---|
| `01_data_check.ipynb` | Value range, size and spacing of every scan |
| `02_lung_mask.ipynb` | Automatic lung mask vs radiologist lung mask |
| `03_infection_baseline.ipynb` | Otsu baseline, with and without smoothing |
| `04_graph_cut.ipynb` | Tuning and final results for the graph cut |

Outputs are saved in `results/`.

## Results

**Lung mask (all 20 scans)**

| Source | Mean Dice |
|---|---|
| Coronacases | 0.954 |
| Radiopaedia | 0.952 |

On the two worst scans, most of the missed lung was dense infection (83% and 62% of missed pixels), so this mask would undercount the sickest scans.

**Infection (15 test scans)**

| Method | Source | Mean Dice | Mean error in % involvement |
|---|---|---|---|
| Otsu, sigma = 2 | Coronacases | 0.533 | 4.3 points |
| Otsu, sigma = 2 | Radiopaedia | 0.612 | 5.8 points |
| **Otsu + graph cut** | Coronacases | **0.664** | **1.7 points** |
| **Otsu + graph cut** | Radiopaedia | **0.688** | **2.9 points** |

The one test scan with no infection (radiopaedia_29_86490_1) is left out of the Dice averages, since Dice has no meaning there, but included in the % error.

## Takeaways

- Smoothing the image before thresholding helped, and the graph cut helped more: better Dice on every test scan.
- **Small vessels** are removed by the graph cut. This fixed most of the overcounting on scans with little infection.
- **Large central vessels** near the heart are kept and counted as infection. On the scan with no infection, the method still reports 12%.
- **Dense infection** is found well. **Faint ground-glass** infection is underestimated, because it is barely brighter than healthy lung.
- Next steps (still classical): a vessel filter to remove large vessels, and texture features for faint infection.

## How the method got here

1. **Attempt 1:** data term based on distance from the healthy lung peak, squared. Too narrow a scale; smoothness had almost no effect.
2. **Attempt 2:** capped data term and plain smoothness. Smoothness worked, but one fixed rule for all scans did not carry over from the tuning scans and overcounted.
3. **Attempt 3 (final):** Otsu threshold as the data term, plus graph-cut smoothness. Only lambda tuned.

Each change was based on the tuning scans, not the test scans. Full tuning tables are in `results/`.

## Folder layout

```
data/        dataset (not in repo)
src/         lung.py, infection.py
notebooks/   01 to 04, in order
results/     tables and figures
```

## References

- J. Ma et al., COVID-19 CT Lung and Infection Segmentation Dataset, Zenodo, 2020.
- N. Otsu, A threshold selection method from gray-level histograms, IEEE Trans. SMC, 1979.
- Y. Boykov and M.-P. Jolly, Interactive graph cuts for optimal boundary and region segmentation, ICCV, 2001.
- Y. Boykov and V. Kolmogorov, An experimental comparison of min-cut/max-flow algorithms, IEEE TPAMI, 2004.