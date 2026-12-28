# MDCF-Net · 土壤重金属浓度预测

[English](README.md)

MDCF-Net 根据环境栅格和邻近样点的实测浓度，预测指定位置的土壤重金属浓度，或生成整个研究区的浓度分布图。每次训练拟合一种非负连续变量，例如 Cd、Pb 或 As 浓度。预测值与实测值采用相同的单位。

## 模型结构

![MDCF-Net 融合栅格邻域与表格特征，再将环境网络预测与 SSNI 空间近邻估计加权组合，得到土壤镉浓度。](assets/mdcf-net-architecture.png)

*MDCF-Net 土壤镉浓度预测网络结构，原图见 [Ye 等（2027）图 2](https://doi.org/10.1016/j.jhazmat.2026.144602)。*

环境神经网络从每个位置提取两类特征。

| 输入 | 默认编码方式 |
| --- | --- |
| 每张连续栅格上以样点为中心的 7 × 7 像元邻域 | 卷积层后依次连接两个多尺度残差块，每个残差块后接一个 CBAM 注意力模块。再经过坐标注意力、平均池化和最大池化。 |
| 中心像元值和可选的样点属性 | 分类栅格的中心值先进行独热编码。各特征经嵌入后输入两层 FT-Transformer，每层使用四个注意力头。 |

两路特征拼接后，依次经过线性投影、层归一化和两个残差门控模块。回归头预测标准化后的 `log1p` 浓度。各折的特征和目标变量均使用该折训练集计算的统计量进行标准化。

空间近邻估计（SSNI）独立计算第二个预测值。模型选取距离最近的训练样点，对其 `log1p` 浓度按距离的负幂加权求均值。默认选取 5 个邻点，距离衰减指数为 2，计算权重时小于 1 m 的距离按 1 m 处理。

两项预测均还原至原始浓度单位，再通过加权平均得到最终浓度。模型使用折外预测（OOF）和约束最小二乘法估计环境网络权重 `w`。

```text
prediction = w × environment + (1 − w) × ssni      0 ≤ w ≤ 1
```

## 安装与自检

建议使用 Python 3.11 或 3.12。在 [main.py](main.py) 所在目录运行以下命令。

```bash
python -m pip install -r requirements.txt
python main.py check
```

自检使用模拟输入验证神经网络、SSNI 和预测融合，无需准备实测数据。

## 快速运行

以下示例用模拟数据训练模型，生成两个位置的点预测和一幅 16 × 16 像元的浓度图。模拟数据仅用于演示文件格式和运行步骤。

### 1. 生成示例数据

在项目目录中运行一次以下 Python 代码。程序会新建 `data/synthetic/` 目录。如果该目录已存在，程序会停止，以免覆盖已有数据。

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

### 2. 设置参数

将 [config.toml](config.toml) 复制为同目录下的 `demo.local.toml`。用下方内容替换其中的 `[paths]` 和 `[fields]` 两节，保留其他各节。为缩短演示时间，将 `[training]` 中的 `epochs` 从默认的 66 改为 1。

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

### 3. 训练、点预测与制图

```bash
python main.py preflight --config demo.local.toml
python main.py train --config demo.local.toml
python main.py predict --config demo.local.toml
python main.py map --config demo.local.toml
```

`preflight` 检查栅格覆盖范围、各折样本量和网络拟合次数。按默认配置，程序每折训练一个模型，再使用全部样点重训一个模型。点预测和制图均读取已保存的模型。已有结果默认受保护，添加 `--overwrite` 可覆盖相应文件。

| `outputs/` 下的默认文件 | 内容 |
| --- | --- |
| `mdcfnet.pt` | 网络参数、预处理统计量、SSNI 所需的样点及融合权重 |
| `mdcfnet_metrics.csv` | 各折及总体的 R²、RMSE、MAE 和 Bias |
| `mdcfnet_oof.csv` | 每轮的实测值、折号、两项折外估计和融合预测 |
| `predictions.csv` | 查询点坐标及预测值 |
| `prediction.tif` 和 `prediction.png` | Float32 浓度栅格及可选的预览图 |

**数据隐私**　模型文件含有训练样点坐标和实测浓度。逐点 CSV 也可能包含敏感观测数据。共享前请确认数据可以公开，仅加载来源可信的模型文件。

## 使用实测数据

为每项研究单独复制一份配置文件，例如 `study.local.toml`。相对路径以配置文件所在目录为基准。不同实验应分别指定输出路径。

- **训练样点**　可使用含坐标和目标浓度列的 UTF-8 CSV，或带坐标系的点 Shapefile、GeoJSON、单图层 GeoPackage。实测浓度须为有限的非负数，且不能全部相同。CSV 需设置 `x`、`y` 和 `csv_crs`。经纬度坐标的 `x` 为经度。
- **环境协变量**　至少提供一张有坐标系的连续单波段 GeoTIFF。默认按文件名顺序读取指定目录下的所有 TIFF，也可通过 `features.files` 列出需要的栅格。排除掩膜、预测目标栅格以及由验证样点实测值生成的图层。
- **空间尺度**　默认使用首张连续栅格的网格，也可设置 `features.reference`。连续变量采用双线性插值，分类变量采用最近邻重采样。7 × 7 邻域在 30 m 和 250 m 网格上的边长分别为 210 m 和 1,750 m。SSNI 使用米制投影。自动估计的当地 UTM 投影不适用时，可通过 `distance_crs` 指定投影。
- **查询点**　可选填实测浓度列。仅当实测值有限、非负且点位与训练样点不重合时，该点才参与精度评价。若设置 `id`，两份点文件中的编号需各自唯一。预测点需具备 `fields.extra` 所列的全部附加属性。
- **制图**　沿用训练时的网格和特征顺序。若使用附加点属性，需在 `mapping.extra_rasters` 中按相同顺序提供对应栅格。可通过 `mask` 限定预测区域，仅对掩膜值有效且大于零的像元预测。无效像元写为 NoData（−9999）。`unit` 仅设置预览图色标单位，不执行数值换算。

## 模型验证与结果解读

**评价融合模型的预测精度时，建议使用嵌套交叉验证。** 默认训练使用所有折外预测拟合一个全局权重。`weight fit` 指标反映该权重在参与拟合的样点上的表现。启用 `--nested` 后，每个外折仅用其训练集的内层折外预测估计融合权重，再在该外折留出的样点上计算 `nested OOF` 指标。

```bash
python main.py preflight --config study.local.toml --nested
python main.py train --config study.local.toml --nested
```

默认 5 折、5 邻居时，普通训练至少需要 7 个不同位置，采用两折内层验证时至少需要 13 个。这些数量仅代表程序可运行的下限。相同坐标的样点始终分在同一折。若需要空间分块验证，可将 `block_size_m` 设为以米为单位的正方形边长，再用 `preflight` 核对各折训练位置数。

`fold=all` 对应所有样点的总体指标。多轮验证时，`repeat=mean` 先对同一样点的多轮预测取平均，再计算指标。Bias 等于预测均值减去实测均值，正值表示整体高估。在其他地区的预测能力需要单独验证。

### 重复验证与模型集成

用下列设置替换 `[training]` 中对应的参数。该示例在验证阶段拟合 60 个网络，随后用全样本重训 3 个网络。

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

- `final_strategy = "full"` 按最终种子列表逐个重训。设为 `"folds"` 时，直接保留所有轮次的外折模型，跳过全样本重训。上例使用 `"folds"` 时会保留 30 个外折模型。
- 预测时，先在原始浓度尺度上求各环境网络预测值的均值，再与使用全部训练样点得到的 SSNI 估计融合。最终融合权重根据各样点的多轮折外预测均值拟合。
- `neighbor_grid` 和 `power_grid` 用于搜索 SSNI 参数。候选组合多于一组时需开启嵌套验证。每个外折选择内层 RMSE 最小的组合。
- 学习率调度、输入噪声、参数滑动平均、损失函数及网络模块的可选设置见 [config.toml](config.toml)。修改训练参数后需重新训练才能生效。

## 源码说明

| 文件 | 功能 |
| --- | --- |
| [main.py](main.py) | 命令行入口、模型训练、交叉验证和预测 |
| [data.py](data.py) | 样点读取、栅格对齐、邻域提取和分块制图 |
| [common/soil_regression_net.py](common/soil_regression_net.py) | 空间与表格编码器、特征融合 |
| [common/ssni.py](common/ssni.py) | 基于距离加权的空间近邻估计 |
| [common/mdcf_fusion.py](common/mdcf_fusion.py) | 融合权重的估计与应用 |

本项目提供通用的浓度回归方法，不包含特定研究的风险分级和完整实验流程。

## 论文引用

在研究中使用 MDCF-Net 时，建议引用以下论文。机器可读的引用信息见 [CITATION.cff](CITATION.cff)。

> Ye, B., Lu, R., Chen, Z., Lou, Z., Zhou, L., Chen, S., & Shi, Z. (2027). [Regional mapping of soil Cd and associated risk assessment using multidimensional spatial context fusion network](https://www.sciencedirect.com/science/article/pii/S0304389426035831). *Journal of Hazardous Materials, 521*, 144602. [https://doi.org/10.1016/j.jhazmat.2026.144602](https://doi.org/10.1016/j.jhazmat.2026.144602)

## 许可证

本软件采用 [MIT 许可证](LICENSE)。Copyright (c) 2026 Bohan Ye.
