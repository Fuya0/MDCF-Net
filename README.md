# MDCF-Net

[中文说明](README_CN.md)

MDCF-Net estimates soil heavy metal concentrations at sampling locations or across a raster grid. It combines a neural network trained on environmental covariates with a spatial estimate from nearby measurements. Each run fits one nonnegative target, such as Cd, Pb or As. Predictions use the units of the training observations.

## Model

![MDCF-Net combines raster patch and tabular features, then fuses the environmental prediction with an SSNI estimate to predict soil Cd concentration.](assets/mdcf-net-architecture.png)

*MDCF-Net architecture for soil Cd prediction, from [Ye et al. (2027), Fig. 2](https://doi.org/10.1016/j.jhazmat.2026.144602).*

The environmental network uses two inputs at each location.

| Input | Default encoder |
| --- | --- |
| A 7 × 7 patch from each continuous raster | A convolutional stem followed by two multiscale residual blocks, each with CBAM attention. Coordinate attention precedes average and max pooling. |
| Center pixel values and optional point attributes | A feature tokenizer and a two-layer FT-Transformer with four attention heads. Categorical center values use one-hot encoding. |

The network concatenates the two representations and passes them through a linear projection, layer normalization and two residual gated blocks. The regression head predicts standardized `log1p` concentration. Each fold uses its own feature and target statistics.

Soil spatial-neighbor information (SSNI) provides a second estimate. It averages `log1p` concentrations over the nearest training samples, with weights proportional to inverse distance raised to the configured power. The defaults are five neighbors, a power of two and a distance floor of one meter.

Both estimates return to the original concentration scale before fusion. The model learns the environmental weight `w` from out-of-fold (OOF) predictions by constrained least squares.

```text
prediction = w × environment + (1 − w) × ssni      0 ≤ w ≤ 1
```

## Installation

Use Python 3.11 or 3.12. Run the following commands from the directory containing [main.py](main.py).

```bash
python -m pip install -r requirements.txt
python main.py check
```

The check uses synthetic inputs to test the network, SSNI and fusion. It runs without field data.

## Quick start

The example below trains a small model and generates two point predictions and a 16 × 16 map. The synthetic observations illustrate the file formats and workflow. They have no field interpretation.

### 1. Create the example data

Run this Python snippet once from the project directory. It creates a new `data/synthetic/` directory and stops if that directory already exists.

```python
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_origin

folder = Path("data/synthetic")
folder.mkdir(parents=True, exist_ok=False)
(folder / "rasters").mkdir()
row, col = np.indices((16, 16))
elevation = 80 + 0.25 * col - 0.4 * row + np.sin(row / 3)
grid = from_origin(555000, 3300000, 30, 30)
with rasterio.open(
    folder / "rasters" / "DEM.tif", "w", driver="GTiff", count=1,
    height=16, width=16, dtype="float32", crs="EPSG:32650", transform=grid
) as dst:
    dst.write(elevation.astype("float32"), 1)

r, c = np.mgrid[1:16:3, 1:16:3].reshape(2, -1)
pd.DataFrame({
    "East": 555015 + 30 * c, "North": 3299985 - 30 * r,
    "Pb_mgkg": 20 + 0.1 * r + 0.25 * c + np.cos(r / 5)
}).to_csv(folder / "samples.csv", index=False)
pd.DataFrame({
    "East": [555075, 555255], "North": [3299925, 3299835]
}).to_csv(folder / "query.csv", index=False)
```

### 2. Configure the run

Copy [config.toml](config.toml) to `demo.local.toml` in the same directory. Replace its `[paths]` and `[fields]` sections with the following settings. Keep the other sections and set `epochs = 1` under `[training]` for this example. The training default is 66 epochs.

```toml
[paths]
samples = "data/synthetic/samples.csv"
rasters = "data/synthetic/rasters"
queries = "data/synthetic/query.csv"
model = ""
predictions = ""

[fields]
target = "Pb_mgkg"
id = ""
x = "East"
y = "North"
csv_crs = "EPSG:32650"
extra = []
```

### 3. Train and predict

```bash
python main.py preflight --config demo.local.toml
python main.py train --config demo.local.toml
python main.py predict --config demo.local.toml
python main.py map --config demo.local.toml
```

`preflight` checks data coverage, fold sizes and the number of network fits. The default training plan fits one model per fold and one more on all observations. Prediction and mapping both load the saved model. Existing outputs are protected unless the command includes `--overwrite`.

| Default file under `outputs/` | Contents |
| --- | --- |
| `mdcfnet.pt` | Network parameters, preprocessing statistics, SSNI donors and fusion weight |
| `mdcfnet_metrics.csv` | Per-fold and overall R², RMSE, MAE and bias |
| `mdcfnet_oof.csv` | Observations, fold assignments, both component estimates and fused predictions by repeat |
| `predictions.csv` | Query coordinates and point estimates |
| `prediction.tif` and `prediction.png` | Float32 concentration raster and optional preview |

**Data privacy.** The checkpoint contains training coordinates and measured concentrations. Point-level CSV files may also contain sensitive observations. Keep these files private unless the data can be shared. Load checkpoints only from trusted sources.

## Using field data

Start with a separate copy of the template, for example `study.local.toml`. Relative paths resolve from the configuration file. Use distinct output paths for separate experiments.

- **Training points.** Supply a UTF-8 CSV with coordinates and a numeric target, or a point Shapefile, GeoJSON or single-layer GeoPackage with a defined CRS. Concentrations must be finite, nonnegative and nonconstant. For CSV, specify `x`, `y` and `csv_crs`. Use longitude as `x` for geographic coordinates.
- **Environmental data.** Supply at least one continuous, georeferenced, single-band GeoTIFF. By default, all TIFFs in the selected directory are read in filename order. Use `features.files` to set an explicit list. Keep masks, target rasters and predictors derived from held-out measurements outside that list.
- **Grid and distances.** The first continuous raster defines the grid unless `features.reference` is set. Continuous rasters use bilinear resampling and categorical rasters use nearest-neighbor resampling. A 7 × 7 patch spans 210 m on a 30 m grid and 1,750 m on a 250 m grid. SSNI uses a metric projection. Set `distance_crs` if the automatic local UTM choice is unsuitable.
- **Query points.** The target column is optional. If present, the program scores finite, nonnegative observations at locations distinct from the training points. A configured `id` must be unique within each point file. Every attribute in `fields.extra` must be available at prediction time.
- **Mapping.** The map uses the training grid and feature order. Supply one raster per extra point attribute in `mapping.extra_rasters` in the same order. An optional `mask` restricts prediction to positive, valid pixels. Invalid cells receive NoData (−9999). The `unit` setting labels the preview without converting values.

## Validation and interpretation

**Use nested validation to evaluate the fused predictor.** The default run estimates one global weight from all OOF predictions. Its `weight fit` score measures the fit of that weight on the same observations. With `--nested`, each outer fold estimates its weight using inner predictions from the outer training set. Only the held-out outer samples contribute to that fold’s `nested OOF` score.

```bash
python main.py preflight --config study.local.toml --nested
python main.py train --config study.local.toml --nested
```

The default five folds and five neighbors require at least seven distinct locations for ordinary training and thirteen with two inner folds. These are computational minima. Identical coordinates stay in the same fold. For spatial validation set `block_size_m` to a positive block width in meters and use `preflight` to check the available training locations.

Read `fold=all` for the pooled metrics. With multiple repeats, `repeat=mean` evaluates the mean prediction for each sample across repeats. Bias is the mean prediction minus the mean observation. A positive bias indicates overprediction. A random split alone cannot establish accuracy in another region.

### Repeated validation and ensembles

The following example replaces the corresponding keys in `[training]`. It fits 60 models during validation and three more on the full training set.

```toml
folds = 5
repeats = 3
cv_seed = 42
nested = true
inner_folds = 2
model_seeds = [42, 44]
inner_model_seeds = [42]
final_strategy = "full"
final_model_seeds = [42, 44, 46]
```

- `final_strategy = "full"` refits one model per final seed. `"folds"` keeps the outer models from all repeats and skips refitting. The example would retain 30 outer models with `"folds"`.
- Inference averages the environmental predictions in concentration units and combines this mean with one SSNI estimate from the full donor set. The deployment weight uses each sample’s mean OOF estimates across repeats.
- Use `neighbor_grid` and `power_grid` to search SSNI parameters. Multiple candidate pairs require nested validation. Each outer fold selects the pair with the lowest inner RMSE.
- [config.toml](config.toml) documents the optional learning rate schedule, input noise, moving averages, loss functions and encoder settings. Changes to training options take effect on retraining.

## Source files

| File | Role |
| --- | --- |
| [main.py](main.py) | Command line, training, cross-validation and inference |
| [data.py](data.py) | Point input, raster alignment, patch extraction and tiled mapping |
| [common/soil_regression_net.py](common/soil_regression_net.py) | Spatial and tabular encoders and feature fusion |
| [common/ssni.py](common/ssni.py) | Distance-weighted spatial estimation |
| [common/mdcf_fusion.py](common/mdcf_fusion.py) | Estimation and application of the fusion weight |

This implementation covers concentration regression. Regulatory risk classification and study-specific experimental protocols are outside its scope.

## Citation

If you use MDCF-Net in your research, please cite the following paper. Machine-readable metadata is available in [CITATION.cff](CITATION.cff).

> Ye, B., Lu, R., Chen, Z., Lou, Z., Zhou, L., Chen, S., & Shi, Z. (2027). [Regional mapping of soil Cd and associated risk assessment using multidimensional spatial context fusion network](https://www.sciencedirect.com/science/article/pii/S0304389426035831). *Journal of Hazardous Materials, 521*, 144602. [https://doi.org/10.1016/j.jhazmat.2026.144602](https://doi.org/10.1016/j.jhazmat.2026.144602)

## License

The software is distributed under the [MIT License](LICENSE). Copyright (c) 2026 Bohan Ye.
