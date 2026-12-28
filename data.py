"""Read point observations, align rasters, extract patches and write predictions."""
from contextlib import ExitStack
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from pyproj import CRS, Transformer
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.windows import Window


def numeric(frame, name):
    if not name or name not in frame:
        raise ValueError(f"Missing numeric field {name!r}. Available: {list(frame.columns)}")
    a = pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=np.float64)
    if not np.isfinite(a).all():
        raise ValueError(f"Field {name!r} contains missing or nonnumeric values.")
    return a


def points(path, fields, training):
    if not path.is_file():
        raise ValueError(f"Point file not found: {path}")
    if path.suffix.lower() == ".csv":
        if not fields["csv_crs"] or not fields["x"] or not fields["y"] or fields["x"] == fields["y"]:
            raise ValueError("CSV needs distinct x and y field names and a known csv_crs.")
        frame = pd.read_csv(path, encoding="utf-8-sig", dtype=str, keep_default_na=False)
        xy = gpd.points_from_xy(numeric(frame, fields["x"]), numeric(frame, fields["y"]))
        frame = gpd.GeoDataFrame(frame, geometry=xy, crs=fields["csv_crs"])
    else:
        frame = gpd.read_file(path)
    if frame.empty or frame.crs is None or not frame.geom_type.eq("Point").all() or frame.is_empty.any():
        raise ValueError("Use nonempty point geometries with a defined CRS.")
    key = fields["id"]
    if key and (key not in frame or frame[key].isna().any() or frame[key].duplicated().any()
                or frame[key].astype(str).str.strip().eq("").any()):
        raise ValueError(f"Field {key!r} must be present, nonempty and unique.")
    ids = frame[key].astype(str).to_numpy() if key else np.arange(1, len(frame) + 1)
    target = fields["target"]
    if not target or target in fields["extra"] or target in (key, fields["x"], fields["y"]):
        raise ValueError("Set fields.target to a concentration column separate from ID, coordinates and predictors.")
    y = numeric(frame, target) if training else None
    if training and (np.any(y < 0) or np.ptp(y) == 0):
        raise ValueError("Training concentrations must be nonnegative and not all equal.")
    return frame, ids, y


def distances(frame, requested):
    crs = CRS.from_user_input(requested or frame.crs)
    def metres(c):
        return c.is_projected and all(abs(axis.unit_conversion_factor - 1) < 1e-8 for axis in c.axis_info[:2])
    if not requested and not metres(crs):
        crs = CRS.from_user_input(frame.estimate_utm_crs())
    if not metres(crs):
        raise ValueError("For distance_crs choose a projected CRS in metres.")
    geom = frame.to_crs(crs).geometry
    xy = np.column_stack((geom.x, geom.y))
    if not np.isfinite(xy).all():
        raise ValueError("Cannot convert sample coordinates. Check the input CRS.")
    return xy, crs.to_wkt()


def inventory(folder, opt):
    if not folder.is_dir():
        raise ValueError(f"Raster directory not found: {folder}")
    available = {p.name for p in folder.iterdir() if p.is_file() and p.suffix.lower() in {".tif", ".tiff"}}
    names = opt["files"] or sorted(available, key=str.casefold)
    cats = opt["categorical"]
    if not isinstance(names, list) or not isinstance(cats, list) or not names:
        raise ValueError("Supply at least one single-band GeoTIFF and use lists for files/categorical.")
    if len(set(names)) != len(names) or len(set(cats)) != len(cats):
        raise ValueError("Duplicate raster names.")
    if set(names) - available or set(cats) - set(names):
        raise ValueError(f"Missing rasters: {set(names)-available}. Unselected categories: {set(cats)-set(names)}")
    continuous = [n for n in names if n not in cats]
    if not continuous:
        raise ValueError("At least one continuous raster is needed for the patch branch.")
    ref = opt["reference"] or continuous[0]
    if ref not in names:
        raise ValueError(f"Reference raster {ref} is not in the selected files.")
    size = opt["patch_size"]
    if not isinstance(size, int) or size < 3 or size % 2 == 0:
        raise ValueError("patch_size must be an odd integer >= 3.")
    return continuous, list(cats), ref


def layout(folder, features, extras):
    layers, cats, ref = inventory(folder, features)
    side = features["patch_size"]
    with rasterio.open(folder / ref) as grid:
        if not grid.crs:
            raise ValueError(f"Missing CRS: {ref}")
        width, height = grid.width, grid.height
        transform, crs = grid.transform, grid.crs
    signature = dict(layers=layers, categorical=cats, extra=extras, reference=ref, patch_size=side,
                     grid=[crs.to_string(), list(transform)[:6], width, height])
    return signature, crs, transform


def aligned(stack, path, grid, discrete=False):
    """Align a raster to the reference grid with nearest or bilinear resampling."""
    crs, transform, width, height = grid
    src = stack.enter_context(rasterio.open(path))
    if not src.crs or src.count != 1:
        raise ValueError(f"{path.name} must have a CRS and one band.")
    if (src.crs, src.transform, src.width, src.height) != grid:
        src = stack.enter_context(WarpedVRT(
            src, crs=crs, transform=transform, width=width, height=height,
            dtype="float64" if discrete else "float32", nodata=np.nan,
            resampling=Resampling.nearest if discrete else Resampling.bilinear))
    return src


def extract(frame, folder, features, extras):
    """Extract continuous patches, central pixel values and categorical labels."""
    signature, crs, transform = layout(folder, features, extras)
    layers, cats, ref = signature["layers"], signature["categorical"], signature["reference"]
    side = signature["patch_size"]
    radius = side // 2
    width, height = signature["grid"][2:]
    geom = frame.to_crs(crs).geometry
    rows, cols = rasterio.transform.rowcol(transform, geom.x.to_numpy(), geom.y.to_numpy())
    rows, cols = np.asarray(rows), np.asarray(cols)
    inside = (rows >= 0) & (cols >= 0) & (rows < height) & (cols < width)
    if not inside.all():
        raise ValueError(f"{(~inside).sum()} point(s) outside the reference raster {ref}. Check CRS and extent.")
    patches = np.full((len(frame), len(layers), side, side), np.nan, dtype="float32")
    labels = np.empty((len(frame), len(cats)), dtype="float64")
    for j, name in enumerate(layers + cats):
        category = j >= len(layers)
        with ExitStack() as stack:
            src = aligned(stack, folder / name, (crs, transform, width, height), category)
            if category:
                coords = (transform * (int(c)+.5, int(r)+.5) for r,c in zip(rows, cols))
                vals = [np.nan if np.ma.is_masked(v[0]) else float(v[0]) for v in src.sample(coords, masked=True)]
                if not np.isfinite(vals).all():
                    raise ValueError(f"Missing category at a point: {name}")
                labels[:, j-len(layers)] = vals
                continue
            for i, (r,c) in enumerate(zip(rows, cols)):
                top, left = int(r)-radius, int(c)-radius
                r0, c0 = max(top, 0), max(left, 0)
                h, w = min(top+side, height)-r0, min(left+side, width)-c0
                tile = src.read(1, window=Window(c0,r0,w,h), masked=True, out_dtype="float32")
                patches[i,j,r0-top:r0-top+h,c0-left:c0-left+w] = tile.filled(np.nan)
    patches[~np.isfinite(patches)] = np.nan
    center = patches[:, :, radius, radius]
    missing = ~np.isfinite(center).any(axis=1)
    if missing.any():
        raise ValueError(f"{missing.sum()} point(s) have no continuous values at the centre. Check coverage.")
    if not isinstance(extras, list) or len(set(extras)) != len(extras):
        raise ValueError("fields.extra must list distinct numeric point attributes.")
    tab = np.column_stack([center] + [numeric(frame, field) for field in extras])
    return patches, tab, labels, signature


def _read(src, window, dtype="float32"):
    array = src.read(1, window=window, masked=True, out_dtype=dtype).filled(np.nan)
    array[~np.isfinite(array)] = np.nan
    return array


def map_raster(output, folder, features, signature, distance_crs, mask, extra_paths,
               tile_size, batch, predict, target):
    """Predict pixel centers in tiles with a margin for neighboring cells."""
    sig, crs, transform = layout(folder, features, signature["extra"])
    if sig != signature:
        raise ValueError("Map layers, patch size or reference grid differ from training.")
    if len(extra_paths) != len(sig["extra"]):
        raise ValueError(f"Provide mapping.extra_rasters in this order: {sig['extra']}.")
    if not isinstance(tile_size, int) or not 1 <= tile_size <= 1024:
        raise ValueError("mapping.tile_size must be an integer from 1 to 1024.")
    if not isinstance(batch, int) or batch < 1:
        raise ValueError("batch_size must be positive.")
    width, height = sig["grid"][2:]
    grid = (crs, transform, width, height)
    project = Transformer.from_crs(crs, distance_crs, always_xy=True)
    side = sig["patch_size"]
    pad = side // 2
    nodata = -9999.0
    written = 0
    with ExitStack() as stack:
        layers = [aligned(stack, folder / name, grid) for name in sig["layers"]]
        cats = [aligned(stack, folder / name, grid, True) for name in sig["categorical"]]
        extras = [aligned(stack, path, grid) for path in extra_paths]
        zone = aligned(stack, mask, grid, True) if mask else None
        dst = stack.enter_context(rasterio.open(
            output, "w", driver="GTiff", count=1, dtype="float32", nodata=nodata,
            crs=crs, transform=transform, height=height, width=width,
            tiled=True, compress="deflate", predictor=3, BIGTIFF="IF_SAFER"))
        dst.set_band_description(1, f"{target} prediction")
        dst.update_tags(target=target, prediction="MDCF-Net")
        for row in range(0, height, tile_size):
            h = min(tile_size, height - row)
            for col in range(0, width, tile_size):
                w = min(tile_size, width - col)
                win = Window(col, row, w, h)
                result = np.full((h, w), nodata, dtype="float32")
                valid = _read(zone, win) > 0 if zone else np.ones((h, w), dtype=bool)
                if not valid.any():
                    dst.write(result, 1, window=win)
                    continue
                # Include cells from adjacent tiles so patches span internal boundaries.
                top, left = max(0, row-pad), max(0, col-pad)
                nh = min(height, row+h+pad) - top
                nw = min(width, col+w+pad) - left
                halo = Window(left, top, nw, nh)
                block = np.full((len(layers), h+2*pad, w+2*pad), np.nan, dtype="float32")
                i, j = top-row+pad, left-col+pad
                for k, src in enumerate(layers):
                    block[k, i:i+nh, j:j+nw] = _read(src, halo)
                center = block[:, pad:pad+h, pad:pad+w]
                valid &= np.isfinite(center).any(axis=0)
                values = [_read(src, win, "float64") for src in cats + extras]
                for a in values:
                    valid &= np.isfinite(a)
                rr, cc = np.nonzero(valid)
                windows = np.lib.stride_tricks.sliding_window_view(block, (side, side), axis=(1, 2))
                for start in range(0, len(rr), batch):
                    r, c = rr[start:start+batch], cc[start:start+batch]
                    patches = np.ascontiguousarray(windows[:, r, c].transpose(1, 0, 2, 3))
                    tab = np.column_stack([center[:, r, c].T] + [a[r, c] for a in values[len(cats):]])
                    labels = (np.column_stack([a[r, c] for a in values[:len(cats)]])
                              if cats else np.empty((len(r), 0)))
                    x, y = transform * (c+col+.5, r+row+.5)
                    xy = np.column_stack(project.transform(x, y, errcheck=True))
                    pred = predict(xy, patches, tab, labels)
                    if not np.isfinite(pred).all() or np.max(pred) > np.finfo(np.float32).max:
                        raise ValueError("Map prediction outside Float32 range.")
                    result[r, c] = pred
                written += len(rr)
                dst.write(result, 1, window=win)
            print(f"Mapping rows {row+h}/{height}, {written:,} valid pixels", flush=True)
    if not written:
        raise ValueError("No valid map pixels. Check mask, raster overlap, CRS and NoData.")


def map_preview(raster, png, target, unit, cache):
    """Render a preview from the full-resolution GeoTIFF."""
    import os
    os.environ.setdefault("MPLCONFIGDIR", str(cache))
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.transforms import Affine2D
    from matplotlib.ticker import MaxNLocator
    with rasterio.open(raster) as src:
        factor = min(1., 1800 / max(src.width, src.height))
        h = max(1, round(src.height * factor))
        w = max(1, round(src.width * factor))
        img = src.read(1, out_shape=(h, w), masked=True, resampling=Resampling.average)
        tr = src.transform * rasterio.Affine.scale(src.width / w, src.height / h)
        bounds, crs = src.bounds, src.crs
    if img.count() == 0:
        raise ValueError("No valid pixels in the preview.")
    fig = Figure(figsize=(8.4, 6.4), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.set_facecolor("#f1f4f6")
    # Affine transform also handles rotated and south-up reference rasters.
    affine = Affine2D.from_values(tr.a, tr.d, tr.b, tr.e, tr.c, tr.f)
    image = ax.imshow(img, origin="upper", extent=(0, w, h, 0), cmap="viridis",
                      interpolation="nearest", transform=affine + ax.transData)
    ax.set_xlim(*sorted([bounds.left, bounds.right]))
    ax.set_ylim(*sorted([bounds.bottom, bounds.top]))
    if crs.is_geographic:
        lat = (bounds.bottom + bounds.top) / 2
        ax.set_aspect(1 / max(.01, np.cos(np.deg2rad(lat))))
        ax.set(xlabel="Longitude (°)", ylabel="Latitude (°)")
    else:
        ax.set(xlabel=f"X ({crs.linear_units})", ylabel=f"Y ({crs.linear_units})")
    ax.ticklabel_format(style="plain", useOffset=False)
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MaxNLocator(5))
    ax.tick_params(labelsize=9)
    fonts = ["DejaVu Sans"]
    if any(ord(c) > 255 for c in target + unit):
        from matplotlib import font_manager
        available = {f.name for f in font_manager.fontManager.ttflist}
        fonts += [f for f in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if f in available]
    ax.set_title(f"Predicted {target}", loc="left", pad=14, fontsize=16, fontfamily=fonts)
    bar = fig.colorbar(image, ax=ax, pad=.04, shrink=.85)
    bar.set_label(f"Concentration ({unit})" if unit else "Concentration", fontfamily=fonts)
    fig.savefig(png, dpi=220, facecolor="white")
