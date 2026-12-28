"""Train MDCF-Net, predict concentrations at points and generate raster maps."""
import argparse
import random
import sys
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory
from shutil import copyfile

import numpy as np
import pandas as pd
import torch
from scipy.spatial import cKDTree
from torch.nn.functional import huber_loss

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "common"))
from soil_regression_net import SoilRegressionNet
from ssni import ssni_context, ssni_to_cd
from mdcf_fusion import fit_two_expert_weight, apply_fusion
from data import points, distances, extract, map_raster, map_preview


# Use these defaults when a checkpoint omits network settings.
NETWORK = dict(patch_hidden=96, tab_hidden=96, fusion_hidden=192, dropout=.38, spatial_aug=True,
               use_multiscale_context=True, use_cbam=True, use_coord_att=True,
               use_ft_transformer_tab=True, use_swiglu_fusion=True)


def network(channels, features, side, settings=None):
    return SoilRegressionNet(n_patch_channels=channels, n_tabular_features=features,
                             patch_size=side, **(settings or NETWORK))


def validate_settings(raw, nested_override=None):
    """Resolve seed defaults and validate the training configuration."""
    seed = raw.get("seed", 42)
    opts = dict(folds=5, repeats=1, nested=False, inner_folds=2, cv_seed=seed,
                model_seeds=[seed], inner_model_seeds=[], final_model_seeds=[seed],
                final_strategy="full", block_size_m=0., neighbors=5, power=2.,
                neighbor_grid=[], power_grid=[], epochs=66, batch_size=128, threads=4,
                device="auto", lr=.0005, weight_decay=.0015, grad_clip_norm=.8,
                loss="huber", huber_delta=.32, raw_loss_weight=.15, raw_clip=0.,
                raw_tail_weights=[], scheduler="constant", warmup_epochs=0, min_lr=1e-6,
                patch_noise_std=0., tabular_noise_std=0., ema_decay=0., **NETWORK)
    unknown = set(raw) - opts.keys() - {"seed"}
    if unknown:
        raise ValueError(f"Unknown training options: {sorted(unknown)}")
    opts.update(raw)
    if nested_override is not None:
        opts["nested"] = nested_override
    for key in ("nested", "spatial_aug", "use_multiscale_context", "use_cbam",
                "use_coord_att", "use_ft_transformer_tab", "use_swiglu_fusion"):
        if type(opts[key]) is not bool:
            raise ValueError(f"Set {key} to true or false.")
    for key in ("folds", "inner_folds", "repeats", "epochs", "neighbors", "batch_size",
                "threads", "patch_hidden", "tab_hidden", "fusion_hidden", "cv_seed", "warmup_epochs"):
        low = 0 if key in ("cv_seed", "warmup_epochs") else 2 if key in ("folds", "inner_folds") else 1
        if type(opts[key]) is not int or opts[key] < low:
            raise ValueError(f"{key} must be an integer >= {low}.")
    if opts["use_ft_transformer_tab"] and opts["tab_hidden"] % 4:
        raise ValueError("tab_hidden must be divisible by 4 for FT-Transformer.")
    for key, choices in (("final_strategy", ("full", "folds")), ("scheduler", ("constant", "cosine")),
                         ("loss", ("huber", "mse", "dual_domain"))):
        if opts[key] not in choices:
            raise ValueError(f"{key} must be one of {choices}.")
    for key in ("model_seeds", "inner_model_seeds", "final_model_seeds"):
        values = opts[key]
        if (not isinstance(values, list) or (not values and key != "inner_model_seeds")
                or any(type(s) is not int or not 0 <= s < 2**63 for s in values)
                or len(set(values)) != len(values)):
            raise ValueError(f"{key} needs distinct nonnegative integer seeds.")
    if not opts["inner_model_seeds"]:
        opts["inner_model_seeds"] = opts["model_seeds"]
    def number(v):
        return type(v) in (float, int) and np.isfinite(v)
    for key in ("block_size_m", "lr", "weight_decay", "power", "grad_clip_norm", "huber_delta",
                "dropout", "patch_noise_std", "tabular_noise_std", "raw_loss_weight", "raw_clip",
                "ema_decay", "min_lr"):
        value = opts[key]
        if not number(value) or value < 0:
            raise ValueError(f"{key} must be finite and nonnegative.")
        if key in ("lr", "power", "huber_delta", "grad_clip_norm") and not value:
            raise ValueError(f"{key} must be positive.")
    if opts["dropout"] >= 1 or opts["ema_decay"] >= 1 or opts["raw_loss_weight"] > 1:
        raise ValueError("dropout and ema_decay must be < 1, raw_loss_weight <= 1.")
    if opts["scheduler"] == "cosine" and (opts["min_lr"] > opts["lr"]
                                          or opts["warmup_epochs"] >= opts["epochs"]):
        raise ValueError("Cosine schedule needs min_lr <= lr and warmup_epochs < epochs.")
    tails = opts["raw_tail_weights"]
    if not isinstance(tails, list) or any(
        not isinstance(t, list) or len(t) != 3 or not all(number(v) for v in t)
        or t[0] < 0 or t[1] <= 0 or t[2] < 0 for t in tails
    ):
        raise ValueError("raw_tail_weights must contain [threshold, positive width, extra weight] rows.")
    for key in ("neighbor_grid", "power_grid"):
        values = opts[key]
        if (not isinstance(values, list) or any(not number(x) or x <= 0 or
                (key == "neighbor_grid" and type(x) is not int) for x in values)
                or len(set(values)) != len(values)):
            raise ValueError(f"Invalid {key}. Use distinct positive values, integer neighbor counts.")
    opts["grid"] = [(k, p) for k in opts["neighbor_grid"] or [opts["neighbors"]]
                    for p in opts["power_grid"] or [opts["power"]]]
    if len(opts["grid"]) > 1 and not opts["nested"]:
        raise ValueError("Set nested = true for SSNI grid search to protect held-out labels.")
    return opts


def plan_size(opts):
    folds = opts["folds"] * opts["repeats"]
    outer = folds * len(opts["model_seeds"])
    inner = folds * opts["inner_folds"] * len(opts["inner_model_seeds"]) if opts["nested"] else 0
    final = len(opts["final_model_seeds"]) if opts["final_strategy"] == "full" else 0
    return f"{outer} outer + {inner} inner + {final} full = {outer+inner+final} fits, models for prediction = {final or outer}"


def spatial(query, xy, y, k, power, tree=None):
    context, _ = ssni_context(query, xy, y, k=k, power=power, minimum_distance=1., donor_tree=tree)
    return ssni_to_cd(context[:, 1], "log1p")


def make_splits(xy, count, seed, block_m, max_neighbors):
    """Keep identical coordinates or whole projected square blocks together."""
    units = np.floor(xy / block_m) if block_m else xy
    unique, groups, sizes = np.unique(units, axis=0, return_inverse=True, return_counts=True)
    n = len(unique)
    if count > n:
        raise ValueError(f"Need {count} folds but only {n} distinct locations or spatial blocks.")
    rng = np.random.default_rng(seed)
    if block_m:
        # Assign large groups first, randomizing ties. No block crosses a fold boundary.
        order = np.lexsort((rng.random(n), -sizes))
        load = np.zeros(count, dtype=int)
        assign = np.empty(n, dtype=int)
        for group in order:
            fold = load.argmin()
            assign[group] = fold
            load[fold] += sizes[group]
    else:
        assign = rng.permutation(n) % count
    ids = assign[groups.reshape(-1)]
    splits = [(np.flatnonzero(ids != i), np.flatnonzero(ids == i)) for i in range(count)]
    available = min(len(np.unique(xy[tr], axis=0)) for tr, _ in splits)
    if available < max(2, max_neighbors):
        raise ValueError(f"Smallest training fold has {available} distinct locations. "
                         f"Need at least {max(2, max_neighbors)}. Check folds, block size and neighbors.")
    return splits


def partitions(xy, opts, repeat):
    seed = opts["cv_seed"] + repeat
    max_k = max(k for k, _ in opts["grid"])
    def split(points, count):
        return make_splits(points, count, seed, opts["block_size_m"], max_k)
    for tr, te in split(xy, opts["folds"]):
        inner = split(xy[tr], opts["inner_folds"]) if opts["nested"] else []
        yield tr, te, inner


def scaling(values, axes):
    if not np.all(np.isfinite(values).any(axis=axes)):
        raise ValueError("A training fold has a feature without valid values. Check NoData and sample coverage.")
    mean = np.nanmean(values, axis=axes, keepdims=True, dtype=np.float64)
    std = np.nanstd(values, axis=axes, keepdims=True, dtype=np.float64)
    return (torch.tensor(mean, dtype=torch.float32),
            torch.tensor(np.where(std < 1e-7, 1., std), dtype=torch.float32))


def fit_transforms(patch, tab, categories, target):
    return dict(patch=scaling(patch, (0,2,3)), tab=scaling(tab, 0),
                levels=[np.unique(c).tolist() for c in categories.T],
                target_mean=float(target.mean()), target_std=max(float(target.std()), 1e-6))


def transform(patch, tab, categories, stats):
    def normalize(x, limits):
        mean, sd = limits
        z = (torch.as_tensor(x, dtype=torch.float32) - mean) / sd
        return torch.nan_to_num(z, nan=0., posinf=0., neginf=0.)
    branch = [normalize(tab, stats["tab"])]
    for c, levels in zip(categories.T, stats["levels"]):
        branch.append(torch.tensor(c[:, None] == np.asarray(levels), dtype=torch.float32))
    return normalize(patch, stats["patch"]), torch.cat(branch, dim=1)


def training_loss(pred, target, raw, scale, stats, opts):
    if opts["loss"] == "mse":
        return torch.nn.functional.mse_loss(pred, target)
    loss = huber_loss(pred, target, delta=opts["huber_delta"])
    if opts["loss"] == "dual_domain":
        log_pred = pred * stats["target_std"] + stats["target_mean"]
        if opts["raw_clip"]:
            log_pred = log_pred.clamp(max=float(np.log1p(opts["raw_clip"])))
        error = (torch.expm1(log_pred).clamp_min(0.) - raw) / scale
        weights = torch.ones_like(raw)
        for start, width, extra in opts["raw_tail_weights"]:
            weights += extra * torch.sigmoid((raw - start) / width)
        coef = opts["raw_loss_weight"]
        loss = (1-coef) * loss + coef * (weights * error.square()).sum() / weights.sum()
    return loss


def epoch_lr(epoch, opts):
    if opts["scheduler"] == "constant":
        return opts["lr"]
    warm = opts["warmup_epochs"]
    if epoch < warm:
        return opts["lr"] * (.1 + .9 * epoch / warm)
    phase = (epoch - warm) / (opts["epochs"] - warm)
    return opts["min_lr"] + (opts["lr"]-opts["min_lr"]) * (1 + np.cos(np.pi * phase)) / 2


def fit(patch, tab, categories, y, opts, device, seed):
    random.seed(seed)
    torch.manual_seed(seed)
    target = np.log1p(y)
    stats = fit_transforms(patch, tab, categories, target)
    x, t = transform(patch, tab, categories, stats)
    z = torch.tensor((target-stats["target_mean"])/stats["target_std"], dtype=torch.float32)
    dims = [x.shape[1], t.shape[1], x.shape[-1]]
    model = network(*dims, settings={k: opts[k] for k in NETWORK}).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=opts["lr"], weight_decay=opts["weight_decay"])
    decay = opts["ema_decay"]
    ema = {k: v.clone() for k, v in model.state_dict().items()} if decay else None
    raw = torch.as_tensor(y, dtype=torch.float32)
    scale = max(float(np.std(y)), 1e-3)
    model.train()
    for epoch in range(opts["epochs"]):
        optimizer.param_groups[0]["lr"] = epoch_lr(epoch, opts)
        for idx in torch.randperm(len(y)).split(opts["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            patch_batch, tab_batch = x[idx].to(device), t[idx].to(device)
            if opts["patch_noise_std"]:
                patch_batch += torch.randn_like(patch_batch) * opts["patch_noise_std"]
            if opts["tabular_noise_std"]:
                tab_batch += torch.randn_like(tab_batch) * opts["tabular_noise_std"]
            pred = model(patch_batch, tab_batch)
            observed = raw[idx].to(device) if opts["loss"] == "dual_domain" else None
            loss = training_loss(pred, z[idx].to(device), observed, scale, stats, opts)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training loss. Check feature scales.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), opts["grad_clip_norm"])
            optimizer.step()
            if ema is not None:
                for key, value in model.state_dict().items():
                    if value.is_floating_point():
                        ema[key].mul_(decay).add_(value, alpha=1-decay)
                    else:
                        ema[key].copy_(value)
    if ema is not None:
        model.load_state_dict(ema)
    return model, stats, dims


@torch.inference_mode()
def environmental(model, stats, patch, tab, categories, device, batch):
    model.eval()
    x, t = transform(patch, tab, categories, stats)
    raw = torch.cat([model(px.to(device), tx.to(device)).cpu()
                     for px,tx in zip(x.split(batch), t.split(batch))]).numpy().astype(float)
    y = np.expm1(raw * stats["target_std"] + stats["target_mean"])
    if not np.isfinite(y).all():
        raise ValueError("Non-finite predictions. Check units and raster values.")
    return np.maximum(y, 0.)


def scores(y, pred):
    error = pred - y
    sst = np.sum((y - y.mean())**2)
    return dict(n=len(y), R2=1 - np.sum(error**2)/sst if sst > 0 and np.ptp(y) > 0 else np.nan,
                RMSE=np.sqrt(np.mean(error**2)), MAE=np.mean(np.abs(error)), Bias=error.mean())


def report(y, predictions, mode, fold=None):
    rows = []
    print(f"\n{mode}   (Bias = predicted - observed)")
    for name, pred in predictions.items():
        result = scores(y, pred)
        print(f"{name:14} n={len(y)}  R2={result['R2']:.5f}  RMSE={result['RMSE']:.5f}  "
              f"MAE={result['MAE']:.5f}  Bias={result['Bias']:+.5f}", flush=True)
        if fold is not None:
            for i in np.unique(fold):
                idx = fold == i
                rows.append(dict(mode=mode, model=name, fold=str(i), **scores(y[idx], pred[idx])))
        rows.append(dict(mode=mode, model=name, fold="all", **result))
    return rows


def ssni_candidates(query, donors, values, grid):
    tree = cKDTree(donors)
    return np.column_stack([spatial(query, donors, values, k, p, tree) for k, p in grid])


def select_neighbor(y, candidates):
    return int(np.argmin(np.mean((candidates - y[:, None])**2, axis=0)))


def train(xy, y, patch, tab, cat, opts, device):
    """Fit the two predictors across folds and retain the selected inference models."""
    grid, repeats = opts["grid"], opts["repeats"]
    keep_outer = opts["final_strategy"] == "folds"
    members, runs = [], []
    env_sum = np.zeros(len(y))
    grid_sum = np.zeros((len(y), len(grid)))

    def ensemble(tr, te, seeds, keep=False):
        total = np.zeros(len(te))
        for seed in seeds:
            model, stats, dims = fit(patch[tr], tab[tr], cat[tr], y[tr], opts, device, seed)
            if len(te):
                total += environmental(model, stats, patch[te], tab[te], cat[te],
                                       device, opts["batch_size"])
            if keep:
                members.append(dict(state=model.cpu().state_dict(), stats=stats, dims=dims, seed=seed))
            del model
        return total / len(seeds)

    for rep in range(repeats):
        fold = np.zeros(len(y), dtype=int)
        keys = np.zeros(len(y), dtype=int)
        env, weights = np.empty((2, len(y)))
        candidates = np.empty_like(grid_sum)
        for i, (tr, te, inner) in enumerate(partitions(xy, opts, rep), 1):
            print(f"Repeat {rep+1}/{repeats}, fold {i}/{opts['folds']}", flush=True)
            fold[te] = i
            if inner:
                # Select SSNI parameters and fit the fusion weight on inner predictions.
                e = np.empty(len(tr))
                pool = np.empty((len(tr), len(grid)))
                for a, b in inner:
                    e[b] = ensemble(tr[a], tr[b], opts["inner_model_seeds"])
                    pool[b] = ssni_candidates(xy[tr[b]], xy[tr[a]], y[tr[a]], grid)
                key = select_neighbor(y[tr], pool)
                keys[te] = key
                weights[te] = fit_two_expert_weight(y[tr], e, pool[:, key])
            env[te] = ensemble(tr, te, opts["model_seeds"], keep_outer)
            candidates[te] = ssni_candidates(xy[te], xy[tr], y[tr], grid)
        env_sum += env
        grid_sum += candidates
        runs.append((fold, env, candidates[np.arange(len(y)), keys], keys, weights))

    # Average each sample's out-of-fold estimates across repeats for deployment.
    global_env, global_grid = env_sum / repeats, grid_sum / repeats
    chosen = select_neighbor(y, global_grid)
    k, power = grid[chosen]
    weight = fit_two_expert_weight(y, global_env, global_grid[:, chosen])
    mode = "nested OOF" if opts["nested"] else "weight fit (not independent CV)"
    details, metrics = [], []
    for rep, (fold, env, near, keys, weights) in enumerate(runs, 1):
        if not opts["nested"]:
            weights.fill(weight)
        fused = weights * env + (1. - weights) * near
        result = pd.DataFrame(dict(fold=fold, observed=y, environment=env, ssni=near, prediction=fused,
                                   weight_environment=weights, fusion_mode=mode, repeat=rep,
                                   cv_seed=opts["cv_seed"]+rep-1, neighbors=[grid[j][0] for j in keys],
                                   power=[grid[j][1] for j in keys]))
        details.append(result)
        print(f"Repeat {rep} scores")
        rows = report(y, dict(environment=env, ssni=near), "OOF", fold)
        rows += report(y, dict(prediction=fused), mode, fold)
        metrics.extend(dict(row, repeat=rep) for row in rows)
    if repeats > 1:
        print("Scores after averaging held-out predictions per site")
        mean = {key: np.mean([r[key].to_numpy() for r in details], axis=0)
                for key in ("environment", "ssni", "prediction")}
        rows = report(y, dict(environment=mean["environment"], ssni=mean["ssni"]), "OOF")
        rows += report(y, dict(prediction=mean["prediction"]), mode)
        metrics.extend(dict(row, repeat="mean") for row in rows)
    if not opts["nested"]:
        print("Use train --nested to evaluate fusion with outer-fold labels held out.")
    print(f"Deployment: environment weight {weight:.6f}, SSNI k={k}, power={power}.", flush=True)
    if not keep_outer:
        print(f"Refitting on all {len(y)} samples with seeds {opts['final_model_seeds']}.", flush=True)
        ensemble(np.arange(len(y)), [], opts["final_model_seeds"], True)
    print(f"Saving {len(members)} environmental model(s).")
    package = dict(**members[0], additional_models=members[1:], weight=weight,
                   neighbors=k, power=power, donor_xy=torch.tensor(xy), donor_y=torch.tensor(y),
                   network_options={key: opts[key] for key in NETWORK}, training_options=opts)
    return package, pd.DataFrame(metrics), pd.concat(details, ignore_index=True)


def predictor(package, device, batch):
    """Restore each ensemble member with its own feature and target transforms."""
    models = []
    for member in [package, *package.get("additional_models", [])]:
        model = network(*member["dims"], settings=package.get("network_options")).to(device)
        model.load_state_dict(member["state"])
        models.append((model.eval(), member["stats"]))
    donors, donor_y = package["donor_xy"].numpy(), package["donor_y"].numpy()
    tree = cKDTree(donors)
    print(f"Prediction uses {len(models)} environmental model(s) and one SSNI estimate.")

    def predict(xy, patch, tab, cat):
        env = np.zeros(len(xy))
        for model, stats in models:
            env += environmental(model, stats, patch, tab, cat, device, batch)
        env /= len(models)
        near = spatial(xy, donors, donor_y, package["neighbors"], package["power"], tree)
        return dict(environment=env, ssni=near, prediction=apply_fusion(env, near, package["weight"]))
    return predict


def write_map(config, mapping, folder, features, package, predict, batch, protect):
    def resolve(value):
        return (config.parent / Path(value).expanduser()).resolve()
    dest = resolve(mapping.get("output", "").strip() or "outputs/prediction.tif")
    png = dest.with_suffix(".png") if mapping.get("png", True) else None
    mask = resolve(mapping["mask"]) if mapping.get("mask") else None
    extra = mapping.get("extra_rasters", [])
    if not isinstance(extra, list) or any(not isinstance(v, str) or not v.strip() for v in extra):
        raise ValueError("mapping.extra_rasters must be a list of raster paths.")
    extra = [resolve(p) for p in extra]
    if dest.suffix.lower() not in {".tif", ".tiff"} or dest.parent == folder:
        raise ValueError("Save the output GeoTIFF outside the input raster folder.")
    products = [dest, png] if png else [dest]
    if any(p in [mask, *extra] for p in products):
        raise ValueError("Map output cannot replace a mask or an extra raster.")
    protect(products)
    scratch = config.parent / ".cache"
    scratch.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=scratch) as tmp:
        tif = Path(tmp)/"map.tif"
        map_raster(tif, folder, features, package["signature"], package["distance_crs"],
                   mask, extra, mapping.get("tile_size", 128), batch,
                   lambda *args: predict(*args)["prediction"], package["target"])
        if png:
            try:
                map_preview(tif, Path(tmp)/"map.png", package["target"],
                            mapping.get("unit", ""), scratch/"mpl")
            except ImportError as exc:
                raise ValueError("Install matplotlib or set mapping.png = false.") from exc
        dest.parent.mkdir(parents=True, exist_ok=True)
        copyfile(tif, dest)
        print("Saved", dest)
        if png:
            copyfile(Path(tmp)/"map.png", png)
            print("Saved", png)


def smoke():
    torch.manual_seed(42)
    with torch.no_grad():
        out = network(1,1,7).eval()(torch.ones(3,1,7,7), torch.ones(3,1))
    if out.shape != (3,) or not torch.isfinite(out).all():
        raise RuntimeError("Network smoke check failed.")
    xy = np.arange(16.).reshape(8,2)
    values = np.linspace(.1,.7,5)
    near = spatial(xy[5:], xy[:5], values, 5, 2.)
    left = np.array([.1,.3,.6])
    expected = .35*left + .65*near
    np.testing.assert_allclose(apply_fusion(left, near, fit_two_expert_weight(expected,left,near)), expected)
    print("OK: two branches, SSNI and convex fusion on synthetic inputs.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["check","preflight","train","predict","map"], nargs="?", default="check")
    parser.add_argument("--config", type=Path, default=HERE/"config.toml")
    parser.add_argument("--nested", action=argparse.BooleanOptionalAction, default=None,
                        help="Override training.nested for preflight or training.")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing outputs of the selected step.")
    args = parser.parse_args()
    if args.nested is not None and args.step not in {"train", "preflight"}:
        parser.error("--nested is for preflight or train.")
    if args.step == "check":
        torch.set_num_threads(2)
        smoke()
        return
    config = args.config.expanduser().resolve()
    cfg = tomllib.loads(config.read_text(encoding="utf-8-sig"))
    paths, fields, features, opts = (cfg[k] for k in ("paths","fields","features","training"))
    train_mode = args.step in {"train", "preflight"}
    if not train_mode:
        # Inference reuses checkpoint options, including SSNI choices made with --nested.
        opts = {key: opts[key] for key in ("threads", "device", "batch_size") if key in opts}
    opts = validate_settings(opts, args.nested)

    def path(key, default=""):
        value = paths[key].strip() or default
        if not value:
            raise ValueError(f"Please set [paths].{key} in {config.name}.")
        return (config.parent / Path(value).expanduser()).resolve()
    device = opts["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device.startswith("cuda") and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Choose cpu or auto.")
    torch.set_num_threads(opts["threads"])
    folder = path("rasters")
    checkpoint = path("model", "outputs/mdcfnet.pt")
    output = path("predictions", "outputs/predictions.csv")
    metric_file = checkpoint.with_name(checkpoint.stem + "_metrics.csv")
    oof_file = checkpoint.with_name(checkpoint.stem + "_oof.csv")
    if checkpoint.suffix.lower() != ".pt" or output.suffix.lower() != ".csv":
        raise ValueError("Use .pt for model and .csv for predictions.")

    def protect(files):
        inputs = {path(k) for k in ("samples", "queries") if paths.get(k, "").strip()}
        if inputs.intersection(files) or output in (metric_file, oof_file):
            raise ValueError("Keep input, prediction and evaluation files separate.")
        for file in files:
            if file.exists() and not args.overwrite:
                raise ValueError(f"{file} already exists. Choose a new path or use --overwrite.")

    if not train_mode:
        package = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if package["target"] != fields["target"] or package["signature"]["extra"] != fields["extra"]:
            raise ValueError("Target or extra fields differ from the trained model.")
        predict = predictor(package, device, opts["batch_size"])
        if args.step == "map":
            write_map(config, cfg.get("mapping", {}), folder, features, package,
                      predict, opts["batch_size"], protect)
            return
        protect([output])
    elif args.step == "train":
        protect([checkpoint, metric_file, oof_file])

    pointfile = path("samples" if train_mode else "queries")
    frame, ids, y = points(pointfile, fields, train_mode)
    if train_mode:
        xy, crs = distances(frame, features["distance_crs"])
        print("Training plan:", plan_size(opts), flush=True)
    else:
        xy, crs = distances(frame, package["distance_crs"])
    patch, tab, cat, sig = extract(frame, folder, features, fields["extra"])
    print(f"{len(frame)} points, patch {patch.shape[1:]}, {tab.shape[1]} numeric + {cat.shape[1]} categorical fields.")
    print("Reference:", sig["reference"], " Continuous:", sig["layers"], " Categorical:", sig["categorical"])
    if train_mode:
        for rep in range(opts["repeats"]):
            for tr, _, inner in partitions(xy, opts, rep):
                for subset in [tr] + [tr[a] for a, _ in inner]:
                    if not np.isfinite(tab[subset]).any(axis=0).all():
                        raise ValueError("A feature has no finite centres in one training fold.")
        if args.step == "preflight":
            print(f"OK: {opts['folds']} folds, SSNI candidates {opts['grid']}. Model path: {checkpoint}")
            return
        package, metrics, oof = train(xy, y, patch, tab, cat, opts, device)
        package.update(signature=sig, distance_crs=crs, target=fields["target"])
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        oof.insert(0, "id", np.tile(ids, opts["repeats"]))
        torch.save(package, checkpoint)
        metrics.to_csv(metric_file, index=False, encoding="utf-8-sig")
        oof.to_csv(oof_file, index=False, encoding="utf-8-sig")
        for file in (checkpoint, metric_file, oof_file):
            print("Saved", file)
    else:
        if sig != package["signature"]:
            raise ValueError("Prediction grid, features or patch size differ from training. Restore the original configuration.")
        results = predict(xy, patch, tab, cat)
        donors = package["donor_xy"].numpy()
        overlap = cKDTree(donors).query(xy)[0] < 1e-6
        if overlap.any():
            print(f"Warning: {overlap.sum()} query points overlap training donors. Excluded from scoring.")
        table = pd.DataFrame(dict(id=ids, x=frame.geometry.x.values, y=frame.geometry.y.values, **results))
        if fields["target"] in frame:
            obs = pd.to_numeric(frame[fields["target"]], errors="coerce").to_numpy(dtype=float)
            valid = ~overlap & np.isfinite(obs) & (obs >= 0)
            table["observed"] = obs
            if valid.any():
                report(obs[valid], {k: v[valid] for k, v in results.items()}, "Labeled query points")
            else:
                print("No non-overlapping queries with valid labels. No metrics computed.")
        output.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(output, index=False, encoding="utf-8-sig")
        print("Saved", output)


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError, TypeError, RuntimeError) as exc:
        raise SystemExit(f"Error: {exc}") from exc
