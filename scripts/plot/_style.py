"""Shared English labels and Matplotlib exports for the result plots."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
MODELS = {
    "image_only_cnn": ("Image-only CNN", "#4C4C7A", "o"),
    "physics_feature_cnn": ("Structure-informed CNN", "#7084B6", "s"),
    "pinn": ("PRF-CNN", "#C77C96", "D"),
}
GEOMETRIES = {
    "circle": ("Circle", "#4776A5", "o"),
    "voronoi": ("Voronoi", "#CF853C", "s"),
    "curved_voronoi": ("Curved Voronoi", "#5C9769", "^"),
}


def parser_for(description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--formats", nargs="+", choices=("pdf", "svg", "png"), default=("pdf", "png"))
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "font.size": 8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })
    return parser


def save(fig, args, stem: str) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for suffix in args.formats:
        fig.savefig(args.output_dir / f"{stem}.{suffix}", dpi=300, facecolor="white")
    plt.close(fig)
