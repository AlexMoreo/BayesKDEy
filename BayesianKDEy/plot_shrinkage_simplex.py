import argparse
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
from sklearn.neighbors import KernelDensity

if __package__ in {None, ""}:
    sys.path.append(str(Path(__file__).resolve().parent.parent))


SIMPLEX_YMAX = np.sqrt(3) / 2
SIMPLEX_BOUNDS = (-0.2, 1.2, -0.2, SIMPLEX_YMAX + 0.2)
SIMPLEX_TRIANGLE = np.array([[0, 0], [1, 0], [0.5, SIMPLEX_YMAX], [0, 0]])
DEFAULT_SAVE_PATH = Path("BayesianKDEy/plots/shrinkage/aitchison_shrinkage_panels.png")


def cartesian(p):
    p = np.atleast_2d(p)
    x = p[:, 1] + 0.5 * p[:, 2]
    y = SIMPLEX_YMAX * p[:, 2]
    return x, y


def barycentric_from_xy(x, y):
    p3 = 2.0 * y / np.sqrt(3)
    p2 = x - 0.5 * p3
    p1 = 1.0 - p2 - p3
    return np.stack([p1, p2, p3], axis=-1)


def simplex_mesh(resolution):
    x_min, x_max, y_min, y_max = SIMPLEX_BOUNDS
    xs = np.linspace(x_min, x_max, resolution)
    ys = np.linspace(y_min, y_max, resolution)
    grid_x, grid_y = np.meshgrid(xs, ys)
    pts_bary = barycentric_from_xy(grid_x, grid_y)
    return xs, ys, grid_x, grid_y, pts_bary


def clr_transform(X, epsilon=1e-6):
    X = np.asarray(X, dtype=float)
    X = (X + epsilon) / (1.0 + epsilon * X.shape[-1])
    geometric_mean = np.exp(np.mean(np.log(X), axis=-1, keepdims=True))
    return np.log(X / geometric_mean)


def shrink_point(p, shrinkage):
    p = np.asarray(p, dtype=float)
    n_classes = p.shape[-1]
    uniform = np.full(n_classes, 1.0 / n_classes, dtype=float)
    return (1.0 - shrinkage) * p + shrinkage * uniform


def shrink_triangle(shrinkage):
    vertices = np.eye(3, dtype=float)
    shrunk = np.array([shrink_point(v, shrinkage) for v in vertices])
    xy = np.column_stack(cartesian(shrunk))
    return np.vstack([xy, xy[0]])


def make_aitchison_density(center, bandwidth, shrinkage):
    center = np.asarray(center, dtype=float).reshape(1, -1)
    shrunk_center = shrink_point(center, shrinkage)
    clr_center = clr_transform(shrunk_center)
    effective_bandwidth = (1.0 - shrinkage) * bandwidth
    kde = KernelDensity(bandwidth=effective_bandwidth).fit(clr_center)

    def density_fn(points):
        points = np.asarray(points, dtype=float).reshape(-1, 3)
        density = np.zeros(points.shape[0], dtype=float)
        mask = np.all(points >= 0, axis=1)
        if np.any(mask):
            shrunk_points = shrink_point(points[mask], shrinkage)
            clr_points = clr_transform(shrunk_points)
            density[mask] = np.exp(kde.score_samples(clr_points))
        return density

    return density_fn


def compute_density_grid(density_fn, resolution):
    xs, ys, _, _, pts_bary = simplex_mesh(resolution)
    flat_pts = pts_bary.reshape(-1, 3)
    density_vals = density_fn(flat_pts).reshape(len(ys), len(xs))
    simplex_mask = np.all(pts_bary >= 0, axis=-1)
    density_vals[~simplex_mask] = np.nan
    return xs, ys, density_vals


def compute_transformed_density_grid(center, bandwidth, shrinkage, resolution):
    shifted_center = shrink_point(center, shrinkage).reshape(1, -1)
    effective_bandwidth = (1.0 - shrinkage) * bandwidth
    kde = KernelDensity(bandwidth=effective_bandwidth).fit(clr_transform(shifted_center))

    xs, ys, _, _, pts_bary = simplex_mesh(resolution)
    flat_pts = pts_bary.reshape(-1, 3)
    simplex_mask = np.all(flat_pts >= 0, axis=1)
    inner_mask = np.all(flat_pts >= shrinkage / 3.0, axis=1)
    density = np.full(flat_pts.shape[0], np.nan, dtype=float)
    valid_mask = simplex_mask & inner_mask
    if np.any(valid_mask):
        density[valid_mask] = np.exp(kde.score_samples(clr_transform(flat_pts[valid_mask])))
    return xs, ys, density.reshape(len(ys), len(xs))


def normalize_density(density):
    density = density.copy()
    vmax = np.nanmax(density)
    if vmax > 0:
        density /= vmax
    return density


def zoom_limits(triangle_xy, padding_ratio=0.18):
    x_span = np.max(triangle_xy[:, 0]) - np.min(triangle_xy[:, 0])
    y_span = np.max(triangle_xy[:, 1]) - np.min(triangle_xy[:, 1])
    x_pad = padding_ratio * x_span
    y_pad = padding_ratio * y_span
    x_min = np.min(triangle_xy[:, 0]) - x_pad
    x_max = np.max(triangle_xy[:, 0]) + x_pad
    y_min = np.min(triangle_xy[:, 1]) - y_pad
    y_max = np.max(triangle_xy[:, 1]) + y_pad
    return x_min, x_max, y_min, y_max


def draw_panel(
    ax,
    xs,
    ys,
    density,
    shrinkage,
    bandwidth,
    center_xy,
    shrunk_xy,
    uniform_xy,
    zoom=False,
    draw_outer_triangle=True,
):
    masked_density = np.ma.masked_invalid(density)
    levels = np.linspace(0.3, 0.9, 2)
    contour_colors = plt.cm.Blues(np.linspace(0.35, 0.95, len(levels)))
    contour_widths = np.linspace(1.0, 2.2, len(levels))
    ax.contour(
        xs,
        ys,
        masked_density,
        levels=levels,
        colors=contour_colors,
        linewidths=contour_widths,
    )
    if draw_outer_triangle:
        ax.plot(SIMPLEX_TRIANGLE[:, 0], SIMPLEX_TRIANGLE[:, 1], color="black", lw=1.6)

    inner_triangle = shrink_triangle(shrinkage)
    ax.plot(
        inner_triangle[:, 0],
        inner_triangle[:, 1],
        color="#d95f02",
        lw=1.4,
        ls="--",
    )

    ax.scatter(*center_xy, color="#b2182b", s=55, marker="x", linewidths=1.8, zorder=5, alpha=0.8)
    ax.scatter(*shrunk_xy, color="#1b7837", s=35, edgecolors="white", linewidths=0.8, zorder=6)
    ax.scatter(*uniform_xy, color="black", s=16, zorder=6)
    ax.plot([center_xy[0], shrunk_xy[0]], [center_xy[1], shrunk_xy[1]], color="gray", lw=1.0, alpha=0.8)

    if zoom:
        x_min, x_max, y_min, y_max = zoom_limits(inner_triangle)
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
    else:
        effective_bandwidth = (1.0 - shrinkage) * bandwidth
        ax.set_title(rf"$\lambda={shrinkage:.2f}$" + "\n" + rf"$h_{{\mathrm{{eff}}}}={effective_bandwidth:.2f}$")
        ax.text(-0.04, -0.04, "Y=1", ha="right", va="top", fontsize=10)
        ax.text(1.04, -0.04, "Y=2", ha="left", va="top", fontsize=10)
        ax.text(0.5, SIMPLEX_YMAX + 0.04, "Y=3", ha="center", va="bottom", fontsize=10)

    ax.set_aspect("equal")
    ax.axis("off")
    return levels, contour_colors


def plot_shrinkage_panels(
    center=np.array([1 / 3, 1 / 3, 1 / 3]),
    bandwidth=0.5,
    shrinkages=(0.0, 0.25, 0.5, 0.75, 0.9),
    resolution=1000,
    save_path=DEFAULT_SAVE_PATH,
):
    center = np.asarray(center, dtype=float)
    shifted_centers = [shrink_point(center, s) for s in shrinkages]
    densities = [
        (xs, ys, normalize_density(density))
        for xs, ys, density in [compute_transformed_density_grid(center, bandwidth, s, resolution) for s in shrinkages]
    ]

    ncols = len(shrinkages)
    fig, axes = plt.subplots(
        2,
        ncols,
        figsize=(4.0 * ncols, 8.0),
        constrained_layout=True,
        gridspec_kw={"height_ratios": [1.0, 0.9]},
    )
    if ncols == 1:
        axes = np.asarray(axes).reshape(2, 1)

    original_xy = np.column_stack(cartesian(center))[0]
    uniform_xy = np.column_stack(cartesian(np.array([1 / 3, 1 / 3, 1 / 3])))[0]

    top_axes = axes[0]
    bottom_axes = axes[1]
    for ax_top, ax_bottom, shrinkage, shrunk_center, (xs, ys, density) in zip(
        top_axes, bottom_axes, shrinkages, shifted_centers, densities
    ):
        shrunk_xy = np.column_stack(cartesian(shrunk_center))[0]
        contour_legend = draw_panel(
            ax_top, xs, ys, density, shrinkage, bandwidth, original_xy, shrunk_xy, uniform_xy, zoom=False
        )
        draw_panel(
            ax_bottom,
            xs,
            ys,
            density,
            shrinkage,
            bandwidth,
            original_xy,
            shrunk_xy,
            uniform_xy,
            zoom=True,
            draw_outer_triangle=False,
        )

    levels, contour_colors = contour_legend
    contour_handles = [
        plt.Line2D([], [], color=color, lw=width, label=f"{level:.2f}")
        for color, width, level in zip(contour_colors, np.linspace(1.0, 2.2, len(levels)), levels)
    ]

    legend_handles = [
        plt.Line2D([], [], color="#b2182b", marker="x", linestyle="None", markersize=8, markeredgewidth=1.8,
                   label="original center"),
        plt.Line2D([], [], color="#1b7837", marker="o", linestyle="None", markersize=7,
                   markeredgecolor="white", label="shrunk center"),
        plt.Line2D([], [], color="#d95f02", linestyle="--", lw=1.4, label="shrunk simplex"),
        plt.Line2D([], [], color="black", marker="o", linestyle="None", markersize=4, label="uniform center"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.legend(
        handles=contour_handles,
        loc="center right",
        title="normalized\nisodensity",
        frameon=False,
        bbox_to_anchor=(1.02, 0.5),
    )

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot the effect of shrinkage on a 3-class Aitchison kernel."
    )
    parser.add_argument(
        "--bandwidth",
        type=float,
        default=0.75,
        help="Base bandwidth before shrinkage rescaling.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Full output path for the generated figure.",
    )
    parser.add_argument(
        "--filename",
        type=str,
        default=None,
        help="Output filename to use inside the default output directory.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    save_path = args.output
    if save_path is None:
        save_path = DEFAULT_SAVE_PATH if args.filename is None else DEFAULT_SAVE_PATH.with_name(args.filename)
    #lot_shrinkage_panels(center=[1/3,1/3,1/3], bandwidth=args.bandwidth, save_path=save_path)
    plot_shrinkage_panels(center=[0.1,0.1,0.8], bandwidth=args.bandwidth, save_path=save_path)
