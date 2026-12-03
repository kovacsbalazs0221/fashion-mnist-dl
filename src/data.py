"""Adatbetöltés, adatminőség-vizsgálat, tisztítás és train/val/test felosztás."""
import gzip
import hashlib
import json
import os

import numpy as np
from sklearn.model_selection import train_test_split

RAW_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
CLASS_NAMES = ["Póló/felső", "Nadrág", "Pulóver", "Ruha", "Kabát",
               "Szandál", "Ing", "Sportcipő", "Táska", "Bokacsizma"]
SEED = 42


def _read_images(path):
    with gzip.open(path, "rb") as f:
        return np.frombuffer(f.read(), np.uint8, offset=16).reshape(-1, 28, 28)


def _read_labels(path):
    with gzip.open(path, "rb") as f:
        return np.frombuffer(f.read(), np.uint8, offset=8)


def load_raw():
    """Az eredeti Fashion-MNIST fájlok betöltése (60 000 train + 10 000 test)."""
    x_tr = _read_images(os.path.join(RAW_DIR, "train-images-idx3-ubyte.gz"))
    y_tr = _read_labels(os.path.join(RAW_DIR, "train-labels-idx1-ubyte.gz"))
    x_te = _read_images(os.path.join(RAW_DIR, "t10k-images-idx3-ubyte.gz"))
    y_te = _read_labels(os.path.join(RAW_DIR, "t10k-labels-idx1-ubyte.gz"))
    return x_tr, y_tr, x_te, y_te


def _hashes(x):
    return np.array([hashlib.md5(img.tobytes()).hexdigest() for img in x])


def quality_report_and_clean(x_tr, y_tr, x_te, y_te):
    """Adatminőség-vizsgálat és tisztítás.

    - hiányzó / hibás értékek (méret, értéktartomány)
    - pontos duplikátumok a train halmazon belül (ellentmondó címkével is)
    - train–test átfedés: ez adatszivárgás, ezért ezeket a train képeket töröljük
    - üres / szinte üres képek (outlier)
    """
    rep = {}
    rep["train_shape"], rep["test_shape"] = list(x_tr.shape), list(x_te.shape)
    rep["pixel_min"], rep["pixel_max"] = int(x_tr.min()), int(x_tr.max())
    rep["train_class_counts"] = np.bincount(y_tr, minlength=10).tolist()
    rep["test_class_counts"] = np.bincount(y_te, minlength=10).tolist()

    h_tr, h_te = _hashes(x_tr), _hashes(x_te)

    # 1) Duplikátumok a train halmazon belül
    _, first_idx, inv, counts = np.unique(h_tr, return_index=True,
                                          return_inverse=True, return_counts=True)
    dup_mask = np.ones(len(x_tr), bool)
    dup_mask[first_idx] = False            # minden csoportból az első marad
    rep["train_internal_duplicates_removed"] = int(dup_mask.sum())
    conflicting = 0
    for g in np.where(counts > 1)[0]:
        if len(set(y_tr[inv == g])) > 1:
            conflicting += 1
    rep["duplicate_groups_with_conflicting_labels"] = conflicting

    # 2) Train–test átfedés (data leakage)
    test_set = set(h_te)
    leak_mask = np.array([h in test_set for h in h_tr])
    rep["train_images_also_in_test_removed"] = int(leak_mask.sum())

    # 3) Üres / szinte üres képek
    nonzero = (x_tr > 0).sum(axis=(1, 2))
    empty_mask = nonzero < 20
    rep["near_empty_images_removed"] = int(empty_mask.sum())

    keep = ~(dup_mask | leak_mask | empty_mask)
    rep["train_after_cleaning"] = int(keep.sum())
    return x_tr[keep], y_tr[keep], rep


def get_splits(save_report=True):
    """Visszaadja a (x_train, y_train), (x_val, y_val), (x_test, y_test) halmazokat.

    - test: a hivatalos 10 000 képes test halmaz, csak a legvégén használjuk
    - validation: a tisztított train 10%-a, rétegzett (stratified) felosztással
    - normalizálás: [0, 1] tartományba (255-tel osztás), ez nem tanul az adatból,
      így nincs szivárgás a val/test felé
    """
    x_tr, y_tr, x_te, y_te = load_raw()
    x_tr, y_tr, rep = quality_report_and_clean(x_tr, y_tr, x_te, y_te)
    x_train, x_val, y_train, y_val = train_test_split(
        x_tr, y_tr, test_size=0.10, stratify=y_tr, random_state=SEED)
    rep["split_sizes"] = {"train": len(x_train), "val": len(x_val), "test": len(x_te)}
    if save_report:
        out = os.path.join(os.path.dirname(__file__), "..", "results", "data_report.json")
        with open(out, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=2, ensure_ascii=False)
    norm = lambda a: (a.astype("float32") / 255.0)[..., None]
    return (norm(x_train), y_train), (norm(x_val), y_val), (norm(x_te), y_te), rep
