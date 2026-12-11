"""
Descriptors as computed before the public release, for classifiers trained then.

:func:`compute_legacy_descriptors` reproduces the pre-release formulas so that
logistic-regression bundles saved by that code (``{"model", "scaler",
"features", "threshold", ...}``) can still be applied with
:func:`tomographia.classification.classify_defects_logistic`.  Several columns
share a name with :func:`~tomographia.components.compute_descriptors` but not
its definition, so the two tables must not be mixed: the legacy table carries
``descriptor_set == "legacy"`` and the classifier checks it.

Definitions (``λ0 ≥ λ1 ≥ λ2`` are the eigenvalues of skimage's
``inertia_tensor_eigvals``, in voxel units; ``V = voxels × voxel volume``):

=============  =====================================================
sphericity     π^(1/3) (6V)^(2/3) / A, A = ``surface_area``
surface_area   marching cubes on the component's bounding box **without
               padding**: the mesh is open where the component touches its
               box, so A is under-estimated and sphericity can exceed 1.
               This is a pre-release bug, reproduced on purpose because the
               classifiers of that time were trained on these values.
elongation     λ0 / λ1
flatness       λ1 / λ2
anisotropy     1 − λ2 / λ0
r1, r2         λ1 / λ0, λ2 / λ0
ar_zx …        bounding-box extent ratios in voxels (``ext_z / ext_x`` …)
fill_frac      voxels / bounding-box voxels
int_std_rel    int_std / int_mean
log_voxels     ln(V), V in mm³
log_volume     log10(V + 1e-12)
=============  =====================================================

Deprecated: :func:`compute_legacy_descriptors` and the pre-release classifiers
raise :class:`tomographia.LegacyModelWarning`; the support will be removed in a
future version.  ``anisotropy``, ``r1``, ``r2`` and ``log_voxels`` were dropped
from the current descriptors because they are functions of others (the five
eigenvalue descriptors hold only two independent ratios; ``log_voxels`` is
``log_volume`` up to a constant factor).  README, "Models from before the
public release (deprecated)", compares the two sets.

For new work use :func:`~tomographia.components.compute_descriptors`
and :func:`~tomographia.classification.fit_classifier`.
"""
from __future__ import annotations

import multiprocessing as _mp
from multiprocessing.pool import ThreadPool as _ThreadPool
from typing import Callable, Optional, Sequence, Union

import numpy as np
import pandas as pd
from skimage.measure import regionprops_table

from skimage.measure import marching_cubes, mesh_surface_area

from .pipeline2 import LENGTH_UNITS, _IntensityWorker

#: Value of the ``descriptor_set`` column of :func:`compute_legacy_descriptors`.
LEGACY_DESCRIPTOR_SET = "legacy"

#: Features of the pre-release logistic classifiers.
LEGACY_FEATURES = [
    "sphericity", "anisotropy", "flatness", "elongation", "fill_frac", "r1", "r2",
    "ar_zx", "ar_zy", "ar_yx", "int_std_rel", "log_voxels",
]

class _OpenMeshAreaWorker:
    """Pre-release surface area: marching cubes on the unpadded bounding box (open mesh)."""

    def __init__(self, cc: np.ndarray, voxel_size: tuple) -> None:
        self.cc = cc
        self.voxel_size = voxel_size

    def __call__(self, args: tuple) -> float:
        label_id, z0, z1, y0, y1, x0, x1 = args
        sub = (self.cc[z0:z1, y0:y1, x0:x1] == label_id).astype(np.uint8)
        if sub.sum() == 0:
            return float("nan")
        try:
            verts, faces, _, _ = marching_cubes(sub, level=0.5, spacing=self.voxel_size)
        except (RuntimeError, ValueError):     # e.g. a box one voxel thick
            return float("nan")
        return float(mesh_surface_area(verts, faces))


_COLUMNS = [
    "label_id", "voxels", "volume", "cz", "cy", "cx",
    "zmin", "ymin", "xmin", "zmax", "ymax", "xmax", "ext_z", "ext_y", "ext_x",
    "touches_border", "eig0", "eig1", "eig2", "surface_area",
    "sphericity", "elongation", "flatness", "anisotropy", "r1", "r2",
    "ar_zx", "ar_zy", "ar_yx", "fill_frac", "log_volume", "log_voxels",
    "int_mean", "int_median", "int_std", "int_std_rel", "descriptor_set",
]


def compute_legacy_descriptors(
    cc: np.ndarray,
    voxel_size: Union[float, Sequence[float]],
    *,
    unit: str,
    grayscale_volume: Optional[np.ndarray] = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> pd.DataFrame:
    """
    Pre-release descriptors of every connected component (see the module docstring).

    Parameters are those of :func:`~tomographia.components.compute_descriptors`.
    Lengths are converted to mm, as the pre-release classifiers were trained
    with voxel sizes in mm (``log_voxels`` depends on it).  Pass
    *grayscale_volume* (the raw CT stack) when the classifier uses
    ``int_std_rel``; without it that feature is NaN, which the pre-release
    classifiers turn into 0.

    Returns
    -------
    One row per component, with ``descriptor_set == "legacy"``.
    """
    from .._legacy import warn_legacy
    warn_legacy("compute_legacy_descriptors",
                "use compute_descriptors and a classifier trained with fit_classifier")
    if unit not in LENGTH_UNITS:
        raise ValueError(f"unit must be one of {sorted(LENGTH_UNITS)}, got {unit!r}")
    vs = np.broadcast_to(np.asarray(voxel_size, dtype=float), (3,)) * LENGTH_UNITS[unit]
    if np.any(vs <= 0):
        raise ValueError("voxel_size must be positive")
    sz, sy, sx = (float(v) for v in vs)
    cc = np.asarray(cc)
    if grayscale_volume is not None and grayscale_volume.shape != cc.shape:
        raise ValueError(f"grayscale_volume shape {grayscale_volume.shape} != cc shape {cc.shape}")

    props = regionprops_table(
        cc, properties=("label", "area", "bbox", "centroid", "inertia_tensor_eigvals"))
    if len(props["label"]) == 0:
        return pd.DataFrame({c: pd.Series(dtype=float) for c in _COLUMNS})

    df = pd.DataFrame({
        "label_id": props["label"], "voxels": props["area"].astype(np.int64),
        "cz": props["centroid-0"], "cy": props["centroid-1"], "cx": props["centroid-2"],
        "zmin": props["bbox-0"], "ymin": props["bbox-1"], "xmin": props["bbox-2"],
        "zmax": props["bbox-3"], "ymax": props["bbox-4"], "xmax": props["bbox-5"],
        "eig0": props["inertia_tensor_eigvals-0"], "eig1": props["inertia_tensor_eigvals-1"],
        "eig2": props["inertia_tensor_eigvals-2"],
    })
    Z, Y, X = cc.shape
    df["touches_border"] = ((df["zmin"] == 0) | (df["ymin"] == 0) | (df["xmin"] == 0)
                            | (df["zmax"] == Z) | (df["ymax"] == Y) | (df["xmax"] == X))
    ez = (df["zmax"] - df["zmin"]).to_numpy(float)
    ey = (df["ymax"] - df["ymin"]).to_numpy(float)
    ex = (df["xmax"] - df["xmin"]).to_numpy(float)
    df["ext_z"], df["ext_y"], df["ext_x"] = ez.astype(np.int64), ey.astype(np.int64), ex.astype(np.int64)
    voxel_vol = sz * sy * sx
    df["volume"] = df["voxels"] * voxel_vol

    if progress_cb:
        progress_cb(0, len(df))
    bbox_args = [tuple(int(v) for v in r) for r in
                 df[["label_id", "zmin", "zmax", "ymin", "ymax", "xmin", "xmax"]].to_numpy()]
    n_workers = min(len(df), max(1, _mp.cpu_count()), 32)
    chunksize = max(1, len(df) // (n_workers * 4))
    area = np.full(len(df), np.nan)
    with _ThreadPool(n_workers) as pool:
        for i, res in enumerate(pool.imap(_OpenMeshAreaWorker(cc, (sz, sy, sx)), bbox_args,
                                          chunksize=chunksize)):
            area[i] = res
            if progress_cb:
                progress_cb(i + 1, len(df))
    vol = df["volume"].to_numpy(float)
    df["surface_area"] = area

    with np.errstate(invalid="ignore", divide="ignore"):
        df["sphericity"] = np.where(np.isfinite(area) & (area > 0),
                                    np.pi ** (1 / 3) * (6 * vol) ** (2 / 3) / area, np.nan)
        lam = np.sort(df[["eig0", "eig1", "eig2"]].to_numpy(float))[:, ::-1]
        e0, e1, e2 = lam[:, 0], lam[:, 1], lam[:, 2]
        df["elongation"] = np.where(e1 > 0, e0 / e1, np.nan)
        df["flatness"] = np.where(e2 > 0, e1 / e2, np.nan)
        df["anisotropy"] = np.where(e0 > 0, 1.0 - e2 / e0, np.nan)
        df["r1"] = np.where(e0 > 0, e1 / e0, np.nan)
        df["r2"] = np.where(e0 > 0, e2 / e0, np.nan)
        df["ar_zx"] = np.where(ex > 0, ez / ex, np.nan)
        df["ar_zy"] = np.where(ey > 0, ez / ey, np.nan)
        df["ar_yx"] = np.where(ex > 0, ey / ex, np.nan)
        bbox_vox = ez * ey * ex
        df["fill_frac"] = np.where(bbox_vox > 0, df["voxels"].to_numpy(float) / bbox_vox, np.nan)
        df["log_volume"] = np.log10(vol + 1e-12)
        df["log_voxels"] = np.log(df["voxels"].to_numpy(float)) + np.log(voxel_vol)

        if grayscale_volume is not None:
            res = [None] * len(df)
            with _ThreadPool(n_workers) as pool:
                for i, r in enumerate(pool.imap(_IntensityWorker(cc, grayscale_volume), bbox_args,
                                                chunksize=chunksize)):
                    res[i] = r
            df["int_mean"] = [r[0] for r in res]
            df["int_median"] = [r[1] for r in res]
            df["int_std"] = [r[2] for r in res]
            df["int_std_rel"] = df["int_std"].to_numpy(float) / df["int_mean"].to_numpy(float)
        else:
            for c in ("int_mean", "int_median", "int_std", "int_std_rel"):
                df[c] = np.nan

    df["descriptor_set"] = LEGACY_DESCRIPTOR_SET
    return df[_COLUMNS]
