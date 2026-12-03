"""Reproduce the training-set Spearman and porosity-controlled rank analyses."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from modules.dataset_loader import _manifest_split_indices

CONTROL = "porosity"
TARGET = "log10_permeability_k"
FEATURE_MAP = {
    "Dp_mean": "pore_inscribed_mean_um",
    "Dp_50": "pore_inscribed_p50_um",
    "Dp_90": "pore_inscribed_p90_um",
    "Dt_mean": "throat_width_mean_um",
    "Dt_50": "throat_width_p50_um",
    "Dt_90": "throat_width_p90_um",
    "I_total": "interface_density_total",
    "I_x": "interface_density_x",
    "I_y": "interface_density_y",
    "tau_LR": "left_right_tortuosity_guarded",
    "tau_TB": "top_bottom_tortuosity_guarded",
    "phi_LR": "connected_porosity_lr",
}
FEATURES = list(FEATURE_MAP)
MAIN_FEATURES = FEATURES
SOURCE_LABELS = FEATURE_MAP

METHODS = ["circle", "curved_voronoi", "voronoi"]


SCOPES = ["pooled", *METHODS]


NEAR_THRESHOLD = 0.9999


RESIDUAL_REL_TOL = 1e-10


def rank_residuals(frame: pd.DataFrame, features: list[str], *, generator_control=False):
    values = frame[[*features, TARGET, CONTROL]].to_numpy(float)
    ranks = stats.rankdata(values, axis=0, method="average")
    design = np.column_stack([np.ones(len(frame)), ranks[:, -1]])
    if generator_control:
        design = np.column_stack([design, frame.method.eq("voronoi"), frame.method.eq("curved_voronoi")])
    residuals = ranks[:, :-1] - design @ np.linalg.lstsq(design, ranks[:, :-1], rcond=None)[0]
    # Remove tiny numerical intercept errors before normalization.
    residuals -= residuals.mean(axis=0)
    reference_norms = np.linalg.norm(ranks[:, :-1] - ranks[:, :-1].mean(axis=0), axis=0)
    residual_norms = np.linalg.norm(residuals, axis=0)
    valid = (reference_norms > 0) & (residual_norms > RESIDUAL_REL_TOL * reference_norms)
    denominator = residual_norms[:-1] * residual_norms[-1]
    rho = np.divide(residuals[:, :-1].T @ residuals[:, -1], denominator,
                    out=np.full(len(features), np.nan), where=(denominator > 0) & valid[:-1] & valid[-1])
    return np.clip(rho, -1, 1), ranks, residuals, valid


def subset(frame: pd.DataFrame, scope: str) -> pd.DataFrame:
    return frame if scope == "pooled" else frame.loc[frame.method.eq(scope)]


def interface_density_residuals(frame: pd.DataFrame) -> pd.DataFrame:
    """Return the porosity-adjusted rank residuals for the interface-density panel."""
    panels = []
    for method in METHODS:
        group = subset(frame, method)
        rho, _, residuals, valid = rank_residuals(group, ["I_x"])
        standardized = np.divide(
            residuals, residuals.std(axis=0), out=np.full_like(residuals, np.nan), where=valid
        )
        panels.append(pd.DataFrame({
            "sample_id": group.sample_id,
            "method": method,
            "I_x_rank_residual_z": standardized[:, 0],
            "target_rank_residual_z": standardized[:, 1],
            "partial_spearman_rho": rho[0],
        }))
    return pd.concat(panels, ignore_index=True)


def bh(p: np.ndarray) -> np.ndarray:
    result = np.full(len(p), np.nan)
    indices = np.flatnonzero(np.isfinite(p))
    order = indices[np.argsort(p[indices])]
    if len(order):
        values = p[order] * len(order) / np.arange(1, len(order) + 1)
        result[order] = np.minimum(1, np.minimum.accumulate(values[::-1])[::-1])
    return result


def point_estimates(frame: pd.DataFrame) -> pd.DataFrame:
    records = []
    for scope in SCOPES:
        group = subset(frame, scope)
        rho, ranks, _, valid = rank_residuals(group, FEATURES)
        for i, feature in enumerate(FEATURES):
            control_rho = float(np.corrcoef(ranks[:, i], ranks[:, -1])[0, 1]) if np.ptp(ranks[:, i]) > 0 else np.nan
            if group[feature].nunique() == 1:
                reason = "constant_feature"
            elif not valid[i]:
                reason = "feature_rank_collinear_with_controls"
            else:
                reason = ""
            near = bool(np.isfinite(rho[i]) and np.isfinite(control_rho) and abs(control_rho) >= NEAR_THRESHOLD)
            estimate = float(rho[i])
            p = np.nan
            if np.isfinite(estimate) and not near:
                dof = len(group) - 3
                t = estimate * np.sqrt(dof / max(1e-15, 1 - estimate**2))
                p = float(2 * stats.t.sf(abs(t), dof))
            records.append({"feature": feature, "feature_label": SOURCE_LABELS[feature], "scope": scope,
                            "n": len(group), "partial_spearman_rho": estimate,
                            "display_status": "NE" if reason else "estimated",
                            "undefined_reason": reason, "control_spearman_rho": control_rho,
                            "near_control_collinearity": near, "p_approx_two_sided": p,
                            "p_withheld_reason": "near_control_collinearity" if near else reason,
                            "displayed_in_main": feature in MAIN_FEATURES})
    table = pd.DataFrame(records)
    for scope in SCOPES:
        ix = table.index[table.scope.eq(scope)]
        table.loc[ix, "q_bh_within_scope"] = bh(table.loc[ix, "p_approx_two_sided"].to_numpy(float))
    return table


def bootstrap_correlations(group: pd.DataFrame, scope: str, repeats: int, seed: int) -> np.ndarray:
    """Sample observations, then re-rank all variables and re-fit the control.

    Batched residuals avoid subtracting nearly equal correlation products, which
    is particularly useful for connected porosity in Voronoi samples.
    """
    raw = group[[*FEATURES, TARGET, CONTROL]].to_numpy(float)
    groups = group.method.to_numpy()
    strata = [np.flatnonzero(groups == m) for m in METHODS]
    rng = np.random.default_rng(np.random.SeedSequence([seed, SCOPES.index(scope)]))
    result = np.full((repeats, len(FEATURES)), np.nan)
    for start in range(0, repeats, 64):
        batch = min(64, repeats - start)
        if scope == "pooled":
            indices = np.concatenate([rng.choice(s, size=(batch, len(s)), replace=True) for s in strata], axis=1)
        else:
            indices = rng.integers(0, len(group), size=(batch, len(group)))
        ranks = stats.rankdata(raw[indices], axis=1, method="average")
        centered = ranks - ranks.mean(axis=1, keepdims=True)
        z = centered[:, :, -1:]
        x = centered[:, :, :-1]
        z_ss = np.sum(z**2, axis=1, keepdims=True)
        beta = np.divide(np.sum(x * z, axis=1, keepdims=True), z_ss,
                         out=np.zeros((batch, 1, x.shape[-1])), where=z_ss > 0)
        residual = x - z * beta
        norms = np.linalg.norm(residual, axis=1)
        references = np.linalg.norm(x, axis=1)
        valid = (references > 0) & (norms > RESIDUAL_REL_TOL * references)
        numerator = np.einsum("bnf,bn->bf", residual[:, :, :-1], residual[:, :, -1])
        denominator = norms[:, :-1] * norms[:, -1:]
        result[start:start + batch] = np.divide(
            numerator, denominator, out=np.full_like(numerator, np.nan),
            where=(denominator > 0) & valid[:, :-1] & valid[:, -1:])
    return np.clip(result, -1, 1)


def add_bootstrap(table: pd.DataFrame, frame: pd.DataFrame, repeats: int, seed: int, data: Path) -> pd.DataFrame:
    draws = []
    for scope in SCOPES:
        print(f"Bootstrap {scope}: {repeats} resamples", flush=True)
        values = bootstrap_correlations(subset(frame, scope), scope, repeats, seed)
        draws.append(pd.DataFrame({"scope": scope, "replicate": np.arange(1, repeats + 1),
                                   **{feature: values[:, j] for j, feature in enumerate(FEATURES)}}))
        for j, feature in enumerate(FEATURES):
            ix = table.index[table.scope.eq(scope) & table.feature.eq(feature)][0]
            finite = values[:, j][np.isfinite(values[:, j])]
            table.loc[ix, "bootstrap_valid"] = len(finite)
            table.loc[ix, "bootstrap_total"] = repeats
            if len(finite) >= max(20, int(np.ceil(0.8 * repeats))) and table.loc[ix, "display_status"] == "estimated":
                low, high = np.quantile(finite, [0.025, 0.975])
                table.loc[ix, ["ci_low", "ci_high"]] = [low, high]
                table.loc[ix, "ci_status"] = "percentile_95"
            else:
                table.loc[ix, ["ci_low", "ci_high"]] = [np.nan, np.nan]
                table.loc[ix, "ci_status"] = "insufficient_estimable_resamples"
    pd.concat(draws).to_csv(data / "bootstrap_partial_spearman_draws.csv", index=False, float_format="%.15g")
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    data = Path(__file__).resolve().parents[2] / "data/synthetic"
    parser.add_argument("--labels-csv", type=Path, default=data / "labels.csv")
    parser.add_argument("--descriptors-csv", type=Path, default=data / "descriptors.csv")
    parser.add_argument("--split-manifest", type=Path, default=data / "split_manifest.csv")
    parser.add_argument("--bootstrap-repeats", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261009)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.bootstrap_repeats < 0:
        parser.error("--bootstrap-repeats must be nonnegative")
    labels = pd.read_csv(args.labels_csv, float_precision="round_trip")
    train, _, _ = _manifest_split_indices(labels, args.split_manifest, 0.8, 0.1, 0.1)
    descriptors = pd.read_csv(args.descriptors_csv, float_precision="round_trip")
    frame = labels.iloc[train].merge(descriptors, on="sample_id", how="left", validate="one_to_one")
    frame = frame.rename(columns={column: key for key, column in FEATURE_MAP.items()})
    frame[TARGET] = frame[TARGET].astype(np.float32).astype(float)
    if not np.isfinite(frame[[TARGET, CONTROL, *FEATURES]].to_numpy()).all():
        raise ValueError("The fixed training samples require finite descriptor and label values.")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    partial = point_estimates(frame)
    if args.bootstrap_repeats:
        partial = add_bootstrap(partial, frame, args.bootstrap_repeats, args.seed, args.output_dir)
    partial.to_csv(args.output_dir / "partial_spearman.csv", index=False)
    interface_density_residuals(frame).to_csv(args.output_dir / "interface_density_rank_residuals.csv", index=False)
    ordinary = [
        {"scope": scope, "feature": feature, "n": len(group),
         "spearman_rho": stats.spearmanr(group[feature], group[TARGET]).statistic
         if group[feature].nunique() > 1 and group[TARGET].nunique() > 1 else np.nan}
        for scope in SCOPES for group in [subset(frame, scope)]
        for feature in [CONTROL, *FEATURES]
    ]
    pd.DataFrame(ordinary).to_csv(args.output_dir / "spearman.csv", index=False)


if __name__ == "__main__":
    main()
