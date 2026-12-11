"""Model files from before the public release: old segmentation checkpoints load, old classifiers
run on the pre-release descriptors."""
import re

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

# Every pre-release format raises LegacyModelWarning; checked explicitly below.
pytestmark = pytest.mark.filterwarnings("ignore::tomographia.LegacyModelWarning")

from tomographia.classification import classify_defects_logistic  # noqa: E402
from tomographia.components import (  # noqa: E402
    LEGACY_FEATURES, compute_descriptors, compute_legacy_descriptors)
from tomographia import LegacyModelWarning  # noqa: E402
from tomographia.models import select_model  # noqa: E402
from tomographia.segmentation.inference import load_segmentation_checkpoint  # noqa: E402


def _to_legacy_name(k: str) -> str:
    """Current Unet3D layer name -> the name used by pre-release checkpoints."""
    k = re.sub(r"^enc(\d+)\.conv\.", r"encoder_block_\1.conv3d_block.", k)
    k = re.sub(r"^dec(\d+)\.conv\.", r"decoder_block_\1.conv3d_block.", k)
    k = re.sub(r"^dec(\d+)\.up\.", r"decoder_block_\1.deconv3d_block.", k)
    k = re.sub(r"\.conv3d_block\.([ab])\.", r".conv3d_block.conv3d_module_\1.", k)
    k = re.sub(r"^bridge\.([ab])\.", r"bridge.conv3d_module_\1.", k)
    return re.sub(r"^segmenter\.", "segmenter.0.", k)


def _model():
    torch.manual_seed(0)
    return select_model(name="unet3d", num_channels=1, num_classes=1).eval()


def test_legacy_names_cover_every_layer():
    names = list(_model().state_dict())
    legacy = [_to_legacy_name(k) for k in names]
    assert all(k.startswith(("encoder_block_", "decoder_block_", "bridge.conv3d_module_",
                             "segmenter.0.")) for k in legacy)


@pytest.mark.parametrize("wrap", ["bare", "state_dict", "dataparallel"])
def test_pre_release_checkpoint_loads_with_same_output(tmp_path, wrap):
    src = _model()
    legacy = {_to_legacy_name(k): v for k, v in src.state_dict().items()}
    if wrap == "dataparallel":
        legacy = {"module." + k: v for k, v in legacy.items()}
    obj = {"state_dict": legacy} if wrap == "state_dict" else legacy
    path = tmp_path / "old.bin"
    torch.save(obj, path)

    torch.manual_seed(1)
    dst = select_model(name="unet3d", num_channels=1, num_classes=1).eval()
    load_segmentation_checkpoint(dst, path)          # strict: raises on any unmatched key

    x = torch.rand(1, 1, 16, 16, 16)
    with torch.no_grad():
        assert torch.equal(src(x), dst(x))


def test_current_checkpoint_unchanged(tmp_path):
    src = _model()
    path = tmp_path / "new.bin"
    torch.save({"state_dict": src.state_dict(), "threshold": 0.7}, path)
    dst = select_model(name="unet3d", num_channels=1, num_classes=1)
    assert load_segmentation_checkpoint(dst, path) == {"threshold": 0.7}


def test_wrong_architecture_still_raises(tmp_path):
    state = {_to_legacy_name(k): v for k, v in _model().state_dict().items()}
    state.pop(next(iter(state)))
    path = tmp_path / "broken.bin"
    torch.save(state, path)
    with pytest.raises(RuntimeError):
        load_segmentation_checkpoint(select_model(name="unet3d", num_channels=1, num_classes=1), path)


# ---------------------------------------------------------------------------
# Pre-release descriptors and classifiers
# ---------------------------------------------------------------------------

def _blobs():
    """Two components: a 3x3x3 cube missing one corner and a 1x2x8 plate (one voxel thick).
    (A full cube fills its bounding box, so the pre-release open mesh has no surface at all.)"""
    cc = np.zeros((12, 12, 12), np.int32)
    cc[2:5, 2:5, 2:5] = 1
    cc[2, 2, 2] = 0
    cc[8:9, 2:4, 2:10] = 2
    gs = np.full(cc.shape, 1000, np.uint16)
    gs[cc == 1] = np.resize(np.array([100, 300], np.uint16), int((cc == 1).sum()))
    return cc, gs


def test_legacy_descriptors_follow_the_pre_release_formulas():
    from skimage.measure import regionprops_table
    cc, gs = _blobs()
    df = compute_legacy_descriptors(cc, 14, unit="um", grayscale_volume=gs).set_index("label_id")
    assert (df["descriptor_set"] == "legacy").all()
    eig = regionprops_table(cc, properties=("label", "inertia_tensor_eigvals"))
    lam = np.sort(np.stack([eig[f"inertia_tensor_eigvals-{i}"] for i in range(3)], 1))[:, ::-1]
    for row, (e0, e1, e2) in zip(eig["label"], lam):
        r = df.loc[row]
        assert r.r1 == pytest.approx(e1 / e0) and r.r2 == pytest.approx(e2 / e0)
        assert r.anisotropy == pytest.approx(1 - e2 / e0)
        assert r.elongation == pytest.approx(e0 / e1)
        assert r.log_voxels == pytest.approx(np.log(r.voxels * 0.014 ** 3))
    plate = df.loc[2]
    assert plate.ar_yx == pytest.approx(2 / 8) and plate.fill_frac == 1.0
    assert np.isnan(plate.surface_area) and np.isnan(plate.sphericity)   # box one voxel thick
    cube = df.loc[1]
    assert cube.int_std_rel == pytest.approx(gs[cc == 1].std() / gs[cc == 1].mean())
    # open mesh (no padding), as before the release: smaller than the closed cube's area
    closed = compute_descriptors(cc, 14, unit="um").set_index("label_id").loc[1, "surface_area"]
    assert 0 < cube.surface_area < closed


def _legacy_bundle():
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, len(LEGACY_FEATURES)))
    y = (X[:, 1] > 0).astype(int)
    scaler = StandardScaler().fit(X)
    model = LogisticRegression().fit(scaler.transform(X), y)
    return {"model": model, "scaler": scaler, "features": list(LEGACY_FEATURES),
            "threshold": 0.5}


def test_pre_release_classifier_applied_as_before():
    b = _legacy_bundle()
    cc, gs = _blobs()
    df = compute_legacy_descriptors(cc, 14, unit="um", grayscale_volume=gs)
    out = classify_defects_logistic(df, b)
    X = np.nan_to_num(df[LEGACY_FEATURES].to_numpy(float), nan=0.0, posinf=0.0, neginf=0.0)
    expected = b["model"].predict_proba(b["scaler"].transform(X))[:, 1]
    np.testing.assert_allclose(out["cls_proba"], expected)
    assert set(out["cls_label"]) <= {"pore", "crack"}


def test_pre_release_classifier_refuses_current_descriptors():
    cc, gs = _blobs()
    df = compute_descriptors(cc, 14, unit="um", grayscale_volume=gs)
    for c in ("anisotropy", "r1", "r2", "log_voxels"):
        df[c] = 0.0                       # even with the missing columns added by hand
    with pytest.raises(ValueError, match="compute_legacy_descriptors"):
        classify_defects_logistic(df, _legacy_bundle())


def test_unknown_bundle_is_refused():
    with pytest.raises(ValueError, match="Unrecognised"):
        classify_defects_logistic(pd.DataFrame({"sphericity": [0.5]}),
                                  {"model": object(), "features": ["sphericity"], "threshold": 0.5})


def test_every_legacy_path_warns_but_runs(tmp_path):
    state = {_to_legacy_name(k): v for k, v in _model().state_dict().items()}
    torch.save(state, tmp_path / "old.bin")
    with pytest.warns(LegacyModelWarning, match="deprecated.*Inference is allowed"):
        load_segmentation_checkpoint(select_model(name="unet3d", num_channels=1, num_classes=1),
                                     tmp_path / "old.bin")
    cc, gs = _blobs()
    with pytest.warns(LegacyModelWarning, match="compute_descriptors"):
        df = compute_legacy_descriptors(cc, 14, unit="um", grayscale_volume=gs)
    with pytest.warns(LegacyModelWarning, match="fit_classifier"):
        out = classify_defects_logistic(df, _legacy_bundle())
    assert len(out) == 2


def test_current_formats_do_not_warn(tmp_path):
    import warnings
    torch.save({"state_dict": _model().state_dict()}, tmp_path / "new.bin")
    cc, gs = _blobs()
    with warnings.catch_warnings():
        warnings.simplefilter("error", LegacyModelWarning)
        load_segmentation_checkpoint(select_model(name="unet3d", num_channels=1, num_classes=1),
                                     tmp_path / "new.bin")
        compute_descriptors(cc, 14, unit="um", grayscale_volume=gs)
