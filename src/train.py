"""Az összes kísérlet tanítása. Modellválasztás KIZÁRÓLAG a validation halmaz alapján.

Futtatás:  python src/train.py
"""
import json
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np
import tensorflow as tf
from sklearn.linear_model import LogisticRegression
from tensorflow import keras
import joblib

from data import get_splits, SEED
from models import build_mlp, build_simple_cnn, build_improved_cnn

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES, MOD = os.path.join(ROOT, "results"), os.path.join(ROOT, "models")
BATCH = 128

keras.utils.set_random_seed(SEED)


def train_keras(name, model, optimizer, data, epochs, extra_callbacks=()):
    (x_tr, y_tr), (x_val, y_val) = data
    model.compile(optimizer=optimizer, loss="sparse_categorical_crossentropy",
                  metrics=["accuracy"])
    cbs = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=4,
                                         restore_best_weights=True), *extra_callbacks]
    t0 = time.time()
    h = model.fit(x_tr, y_tr, validation_data=(x_val, y_val), epochs=epochs,
                  batch_size=BATCH, callbacks=cbs, verbose=2)
    dt = time.time() - t0
    model.save(os.path.join(MOD, f"{name}.keras"))
    hist = {k: [float(v) for v in vs] for k, vs in h.history.items()}
    val_loss, val_acc = model.evaluate(x_val, y_val, verbose=0)
    print(f"==> {name}: val_acc={val_acc:.4f}  ({dt:.0f} s)", flush=True)
    return {"val_accuracy": float(val_acc), "val_loss": float(val_loss),
            "epochs_run": len(hist["loss"]), "train_seconds": round(dt, 1),
            "params": int(model.count_params()), "history": hist}


def main():
    (x_tr, y_tr), (x_val, y_val), _, rep = get_splits()
    print("Adatjelentés:", json.dumps(rep, ensure_ascii=False), flush=True)
    data = ((x_tr, y_tr), (x_val, y_val))
    results = {}

    # 0) Baseline: logisztikus regresszió a nyers pixeleken
    t0 = time.time()
    lr = LogisticRegression(max_iter=200, C=0.1)
    lr.fit(x_tr.reshape(len(x_tr), -1), y_tr)
    acc = lr.score(x_val.reshape(len(x_val), -1), y_val)
    joblib.dump(lr, os.path.join(MOD, "baseline_logreg.joblib"))
    results["Baseline_LogReg"] = {"val_accuracy": float(acc),
                                  "train_seconds": round(time.time() - t0, 1),
                                  "params": int(lr.coef_.size + lr.intercept_.size)}
    print(f"==> Baseline: val_acc={acc:.4f}", flush=True)

    # 1) MLP Adam vs. MLP SGD (optimizer-összehasonlítás, minden más azonos)
    results["MLP_Adam"] = train_keras("MLP_Adam", build_mlp(0.2),
                                      keras.optimizers.Adam(1e-3), data, 20)
    results["MLP_SGD"] = train_keras("MLP_SGD", build_mlp(0.2),
                                     keras.optimizers.SGD(1e-2), data, 20)

    # 2) Egyszerű CNN regularizáció nélkül
    results["EgyszeruCNN"] = train_keras("EgyszeruCNN", build_simple_cnn(),
                                         keras.optimizers.Adam(1e-3), data, 15)

    # 3) Javított CNN: BatchNorm + Dropout + augmentáció + LR scheduling
    sched = keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5,
                                              patience=2, min_lr=1e-5)
    results["JavitottCNN"] = train_keras("JavitottCNN", build_improved_cnn(),
                                         keras.optimizers.Adam(1e-3), data, 20, [sched])

    best = max(results, key=lambda k: results[k]["val_accuracy"])
    results["_best_by_validation"] = best
    with open(os.path.join(RES, "train_results.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("Legjobb modell (validation alapján):", best)


if __name__ == "__main__":
    main()
