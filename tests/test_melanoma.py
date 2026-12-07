"""CPU-only tests on synthetic data. No dataset, no downloads, no real checkpoint."""
import numpy as np
import pandas as pd
import pytest
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models

import Augmentation
import Inference
import Load_Image
import Training_Model


def tiny_resnet():
    m = models.resnet18(weights=None)
    m.fc = nn.Linear(m.fc.in_features, 2)
    return m.eval()


def make_images(root, ids):
    root.mkdir(parents=True, exist_ok=True)
    for i, image_id in enumerate(ids):
        arr = np.random.RandomState(i).randint(0, 255, (40, 50, 3), dtype=np.uint8)
        Image.fromarray(arr).save(root / f"{image_id}.jpg")


def test_transforms_output_shape_and_dtype():
    img = Image.new("RGB", (100, 80), (120, 60, 30))
    for t in (Augmentation.train_transforms, Augmentation.val_transforms):
        out = t(img)
        assert out.shape == (3, 224, 224) and out.dtype == torch.float32


@pytest.mark.parametrize("mod", [Load_Image, Training_Model])
def test_find_image_searches_subfolders(tmp_path, mod):
    make_images(tmp_path / "HAM10000_images_part_2", ["ISIC_1"])
    if mod is Load_Image:
        ds = Load_Image.SkinDataset(_csv(tmp_path, [("ISIC_1", "mel")]), str(tmp_path))
        assert ds._find_image("ISIC_1").endswith("ISIC_1.jpg")
        with pytest.raises(FileNotFoundError):
            ds._find_image("missing")
    else:
        assert Training_Model.find_image(str(tmp_path), "ISIC_1").endswith("ISIC_1.jpg")
        assert Training_Model.find_image(str(tmp_path), "missing") is None


def _csv(tmp_path, rows):
    p = tmp_path / "meta.csv"
    pd.DataFrame(rows, columns=["image_id", "dx"]).to_csv(p, index=False)
    return str(p)


def test_dataset_labels_melanoma_vs_other(tmp_path):
    make_images(tmp_path, ["a", "b"])
    ds = Load_Image.SkinDataset(_csv(tmp_path, [("a", "mel"), ("b", "nv")]), str(tmp_path),
                                transform=Augmentation.val_transforms)
    assert len(ds) == 2
    (xa, ya), (xb, yb) = ds[0], ds[1]
    assert (ya, yb) == (1, 0) and xa.shape == (3, 224, 224)


def test_training_dataset_labels(tmp_path):
    make_images(tmp_path, ["a", "b"])
    df = pd.DataFrame({"image_id": ["a", "b"], "dx": ["bkl", "mel"]})
    ds = Training_Model.SkinDataset(df, [str(tmp_path / "a.jpg"), str(tmp_path / "b.jpg")],
                                    Training_Model.val_transforms)
    assert [ds[0][1], ds[1][1]] == [0, 1]


def test_bounding_box_finds_hot_region_and_none_when_cold():
    cam = np.zeros((224, 224), dtype=np.float32)
    cam[50:100, 60:120] = 1.0
    assert Inference.get_bounding_box(cam) == (60, 50, 120, 100)
    assert Inference.get_bounding_box(np.zeros((224, 224), dtype=np.float32)) is None


def test_gradcam_heatmap_range_and_shape():
    cam = Inference.GradCAM(tiny_resnet()).generate(torch.randn(1, 3, 224, 224), 1)
    assert cam.shape == (224, 224) and cam.dtype == np.float32
    assert 0.0 <= cam.min() and cam.max() <= 1.0


def test_run_inference_writes_report_with_random_weights(tmp_path):
    ckpt = tmp_path / "w.pth"
    torch.save(tiny_resnet().state_dict(), ckpt)
    make_images(tmp_path, ["lesion"])
    out = tmp_path / "report.png"
    Inference.run_inference(str(tmp_path / "lesion.jpg"), str(ckpt), str(out))
    assert out.exists() and out.stat().st_size > 0


def _synthetic_meta(n_lesions=100, seed=0):
    """~250 rows over 100 lesions (1-4 images each), ~15% melanoma, label-pure per lesion."""
    rng = np.random.RandomState(seed)
    rows = []
    for lesion in range(n_lesions):
        dx = "mel" if rng.rand() < 0.15 else "nv"
        for k in range(rng.randint(1, 5)):
            rows.append({"lesion_id": f"L{lesion}", "image_id": f"I{lesion}_{k}", "dx": dx})
    return pd.DataFrame(rows)


def test_grouped_split_has_no_lesion_on_both_sides():
    df = _synthetic_meta()
    tr, va = Training_Model.make_split(df, mode="grouped")
    assert set(df.iloc[tr].lesion_id).isdisjoint(set(df.iloc[va].lesion_id))
    assert len(tr) + len(va) == len(df) and not set(tr) & set(va)


def test_grouped_split_is_about_80_20():
    df = _synthetic_meta()
    _, va = Training_Model.make_split(df, mode="grouped")
    assert 0.15 <= len(va) / len(df) <= 0.25


def test_grouped_split_is_default():
    df = _synthetic_meta()
    assert Training_Model.make_split(df) == Training_Model.make_split(df, mode="grouped")


def test_image_split_still_selectable_and_matches_train_test_split():
    from sklearn.model_selection import train_test_split
    df = _synthetic_meta()
    labels = [1 if d == "mel" else 0 for d in df.dx]
    expected = train_test_split(list(range(len(df))), test_size=0.2,
                                stratify=labels, random_state=42)
    assert Training_Model.make_split(df, mode="image") == expected


def test_unknown_split_mode_raises():
    with pytest.raises(ValueError):
        Training_Model.make_split(_synthetic_meta(), mode="bogus")


def _synthetic_meta_large(n_lesions=800, seed=1):
    """Enough lesions for 20 folds; ~12% melanoma, label-pure per lesion."""
    rng = np.random.RandomState(seed)
    rows = []
    for lesion in range(n_lesions):
        dx = "mel" if rng.rand() < 0.12 else rng.choice(["nv", "bkl", "bcc"])
        for k in range(rng.randint(1, 4)):
            rows.append({"lesion_id": f"L{lesion}", "image_id": f"I{lesion}_{k}", "dx": dx})
    return pd.DataFrame(rows)


def test_tvt_split_is_disjoint_by_image_and_lesion():
    df = _synthetic_meta_large()
    tr, va, te = Training_Model.make_split_tvt(df)
    assert not (set(tr) & set(va)) and not (set(tr) & set(te)) and not (set(va) & set(te))
    assert len(tr) + len(va) + len(te) == len(df)
    lt, lv, le = (set(df.iloc[i].lesion_id) for i in (tr, va, te))
    assert lt.isdisjoint(lv) and lt.isdisjoint(le) and lv.isdisjoint(le)


def test_tvt_split_fractions_and_melanoma_in_every_split():
    df = _synthetic_meta_large()
    tr, va, te = Training_Model.make_split_tvt(df)
    for idx in (tr, va, te):
        assert (df.iloc[idx].dx == "mel").any()
    for idx in (va, te):
        assert 0.10 <= len(idx) / len(df) <= 0.20
    assert 0.6 <= len(tr) / len(df) <= 0.8


def test_tvt_split_is_deterministic_for_fixed_seed():
    df = _synthetic_meta_large()
    assert Training_Model.make_split_tvt(df, seed=42) == Training_Model.make_split_tvt(df, seed=42)


def test_tvt_split_rejects_lesion_with_two_dx():
    df = _synthetic_meta_large()
    df.loc[df.index[0], "dx"] = "mel" if df.loc[df.index[0], "dx"] != "mel" else "nv"
    df.loc[df.index[0], "lesion_id"] = df.loc[df.index[-1], "lesion_id"]
    with pytest.raises(ValueError):
        Training_Model.make_split_tvt(df)


def test_threshold_is_highest_meeting_sensitivity_on_val():
    from scripts import evaluate
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    p = np.array([0.9, 0.7, 0.4, 0.2, 0.6, 0.3, 0.1, 0.05])
    # sensitivity >= 0.65 needs 3 of 4 positives -> highest such threshold is 0.4
    assert evaluate.threshold_for_sensitivity(y, p, 0.65) == pytest.approx(0.4)
    assert evaluate.threshold_for_sensitivity(y, p, 1.01) is None


def test_metrics_confusion_counts():
    from scripts import evaluate
    y = np.array([1, 1, 0, 0])
    p = np.array([0.9, 0.2, 0.8, 0.1])
    m = evaluate.metrics(y, p, 0.5)
    assert m["confusion_matrix"]["rows_true_cols_pred"] == [[1, 1], [1, 1]]
    assert m["accuracy"] == pytest.approx(0.5)
    assert m["melanoma_sensitivity"] == pytest.approx(0.5)


def test_bootstrap_ci_is_ordered_and_brackets_point_estimate():
    from scripts import evaluate
    df = _synthetic_meta_large()
    rng = np.random.RandomState(0)
    y = np.array([1 if d == "mel" else 0 for d in df.dx])
    p = np.clip(y * 0.6 + rng.rand(len(y)) * 0.4, 0, 1)
    ci = evaluate.bootstrap_ci(y, p, df.lesion_id.values, 0.5, B=200, seed=42)
    lo, hi = ci["accuracy"]["ci95"]
    point = evaluate.metrics(y, p, 0.5)["accuracy"]
    assert lo <= point <= hi and ci["_resampling_unit"] == "lesion_id"


def test_focal_loss_with_gamma_zero_equals_cross_entropy():
    logits = torch.randn(8, 2)
    y = torch.randint(0, 2, (8,))
    assert torch.allclose(Training_Model.FocalLoss(gamma=0.0)(logits, y),
                          nn.CrossEntropyLoss()(logits, y), atol=1e-6)


def test_focal_loss_downweights_easy_examples():
    logits = torch.tensor([[5.0, -5.0]])  # confident and correct for class 0
    y = torch.tensor([0])
    assert Training_Model.FocalLoss(gamma=2.0)(logits, y) < nn.CrossEntropyLoss()(logits, y)


def test_strong_augmentation_output_shape_and_dtype():
    img = Image.new("RGB", (100, 80), (120, 60, 30))
    out = Training_Model.strong_train_transforms(img)
    assert out.shape == (3, 224, 224) and out.dtype == torch.float32


@pytest.mark.parametrize("arch", Training_Model.ARCHS)
def test_build_model_has_two_class_head(arch):
    m = Training_Model.build_model(arch, pretrained=False)
    out = m(torch.randn(1, 3, 224, 224))
    assert out.shape == (1, 2)
