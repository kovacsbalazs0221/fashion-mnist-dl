"""Végső kiértékelés a TEST halmazon + ábrák + hibaelemzés + saliency map.

A test halmazt csak itt, a tanítás és a modellválasztás UTÁN használjuk.
Futtatás:  python src/evaluate.py
"""
import json
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support, roc_auc_score)
from tensorflow import keras

from data import CLASS_NAMES, get_splits

ROOT = os.path.join(os.path.dirname(__file__), "..")
RES, MOD = os.path.join(ROOT, "results"), os.path.join(ROOT, "models")
FIG = os.path.join(RES, "figures")
plt.rcParams.update({"figure.dpi": 130, "font.size": 9})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name), bbox_inches="tight")
    plt.close(fig)


def main():
    (x_tr, y_tr), (x_val, y_val), (x_te, y_te), rep = get_splits(save_report=False)
    tr = json.load(open(os.path.join(RES, "train_results.json"), encoding="utf-8"))
    best = tr["_best_by_validation"]

    # --- 1. Adatfeltárás ábrák -------------------------------------------------
    fig, axes = plt.subplots(10, 8, figsize=(8, 10.5))
    for c in range(10):
        idx = np.where(y_tr == c)[0][:8]
        for j, i in enumerate(idx):
            axes[c, j].imshow(x_tr[i, ..., 0], cmap="gray_r")
            axes[c, j].axis("off")
        axes[c, 0].set_title(CLASS_NAMES[c], loc="left", fontsize=8)
    save(fig, "01_mintak_osztalyonkent.png")

    fig, ax = plt.subplots(figsize=(7, 3))
    cnt = [np.bincount(y, minlength=10) for y in (y_tr, y_val, y_te)]
    xs = np.arange(10)
    for k, (lab, c) in enumerate(zip(["train", "validation", "test"], cnt)):
        ax.bar(xs + (k - 1) * 0.27, c, 0.27, label=lab)
    ax.set_xticks(xs, CLASS_NAMES, rotation=35, ha="right")
    ax.set_ylabel("képek száma"); ax.legend(); ax.set_title("Osztályeloszlás (kiegyensúlyozott)")
    save(fig, "02_osztalyeloszlas.png")

    fig, axes = plt.subplots(1, 10, figsize=(11, 1.6))
    for c in range(10):
        axes[c].imshow(x_tr[y_tr == c, ..., 0].mean(0), cmap="magma")
        axes[c].set_title(CLASS_NAMES[c], fontsize=7); axes[c].axis("off")
    fig.suptitle("Osztályonkénti átlagkép", fontsize=9)
    save(fig, "03_atlagkepek.png")

    # --- 2. Learning curve-ok -----------------------------------------------------
    keras_models = [k for k in tr if not k.startswith("_") and "history" in tr[k]]
    fig, axes = plt.subplots(2, len(keras_models), figsize=(3.2 * len(keras_models), 5.2))
    for j, m in enumerate(keras_models):
        h = tr[m]["history"]
        axes[0, j].plot(h["loss"], label="train"); axes[0, j].plot(h["val_loss"], label="val")
        axes[0, j].set_title(m); axes[0, j].set_ylabel("loss"); axes[0, j].legend()
        axes[1, j].plot(h["accuracy"], label="train"); axes[1, j].plot(h["val_accuracy"], label="val")
        axes[1, j].set_ylabel("accuracy"); axes[1, j].set_xlabel("epoch")
    save(fig, "04_learning_curves.png")

    # --- 3. Test kiértékelés minden modellre ---------------------------------
    flat = lambda a: a.reshape(len(a), -1)
    summary, probs = {}, {}
    lr = joblib.load(os.path.join(MOD, "baseline_logreg.joblib"))
    probs["Baseline_LogReg"] = lr.predict_proba(flat(x_te))
    for m in keras_models:
        probs[m] = keras.models.load_model(os.path.join(MOD, f"{m}.keras")).predict(x_te, verbose=0)
    for m, p in probs.items():
        pred = p.argmax(1)
        P, R, F, _ = precision_recall_fscore_support(y_te, pred, average="macro")
        summary[m] = {"val_accuracy": round(tr[m]["val_accuracy"], 4),
                      "test_accuracy": round(accuracy_score(y_te, pred), 4),
                      "test_macro_precision": round(P, 4), "test_macro_recall": round(R, 4),
                      "test_macro_f1": round(F, 4),
                      "test_roc_auc_ovr": round(roc_auc_score(y_te, p, multi_class="ovr"), 4),
                      "params": tr[m]["params"], "train_seconds": tr[m]["train_seconds"],
                      "epochs_run": tr[m].get("epochs_run", "-")}
        if "history" in tr[m]:
            h = tr[m]["history"]
            summary[m]["train_minus_val_acc_gap"] = round(h["accuracy"][-1] - h["val_accuracy"][-1], 4)
    summary["_best_by_validation"] = best
    json.dump(summary, open(os.path.join(RES, "test_results.json"), "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)

    names = [m for m in summary if not m.startswith("_")]
    fig, ax = plt.subplots(figsize=(7, 3.2))
    xs = np.arange(len(names))
    ax.bar(xs - 0.2, [summary[m]["val_accuracy"] for m in names], 0.4, label="validation")
    ax.bar(xs + 0.2, [summary[m]["test_accuracy"] for m in names], 0.4, label="test")
    for i, m in enumerate(names):
        ax.text(i + 0.2, summary[m]["test_accuracy"] + 0.003, f'{summary[m]["test_accuracy"]:.3f}',
                ha="center", fontsize=8)
    ax.set_xticks(xs, names, rotation=15); ax.set_ylim(0.8, 0.96); ax.set_ylabel("accuracy")
    ax.legend(loc="upper left"); ax.set_title("Modellek összehasonlítása")
    save(fig, "05_modell_osszehasonlitas.png")

    # --- 4. A legjobb modell részletes elemzése -------------------------------
    p = probs[best]; pred = p.argmax(1)
    report = classification_report(y_te, pred, target_names=CLASS_NAMES, digits=3)
    open(os.path.join(RES, "classification_report_best.txt"), "w", encoding="utf-8").write(
        f"Legjobb modell (validation alapján választva): {best}\n\n{report}")
    print(report)

    cm = confusion_matrix(y_te, pred)
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=CLASS_NAMES,
                yticklabels=CLASS_NAMES, ax=ax, cbar=False)
    ax.set_xlabel("Becsült osztály"); ax.set_ylabel("Valódi osztály")
    ax.set_title(f"Tévesztési mátrix – {best} (test)")
    save(fig, "06_confusion_matrix.png")

    # leggyakoribb tévesztések
    off = cm.copy(); np.fill_diagonal(off, 0)
    pairs = sorted(((off[i, j], CLASS_NAMES[i], CLASS_NAMES[j]) for i in range(10)
                    for j in range(10) if off[i, j]), reverse=True)[:8]
    errors = {"top_confusions": [{"valodi": a, "becsult": b, "db": int(n)} for n, a, b in pairs],
              "total_errors": int((pred != y_te).sum())}

    # baseline vs legjobb: osztályonkénti F1
    f1_best = precision_recall_fscore_support(y_te, pred, average=None)[2]
    f1_base = precision_recall_fscore_support(y_te, probs["Baseline_LogReg"].argmax(1), average=None)[2]
    fig, ax = plt.subplots(figsize=(7, 3))
    xs = np.arange(10)
    ax.bar(xs - 0.2, f1_base, 0.4, label="Baseline LogReg")
    ax.bar(xs + 0.2, f1_best, 0.4, label=best)
    ax.set_xticks(xs, CLASS_NAMES, rotation=35, ha="right"); ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("F1"); ax.legend(); ax.set_title("Osztályonkénti F1 – a gyenge pont az Ing")
    save(fig, "07_f1_osztalyonkent.png")

    # tévesen osztályozott példák
    wrong = np.where(pred != y_te)[0]
    rng = np.random.default_rng(0)
    sample = rng.choice(wrong, 24, replace=False)
    fig, axes = plt.subplots(3, 8, figsize=(10, 4.3))
    for ax, i in zip(axes.flat, sample):
        ax.imshow(x_te[i, ..., 0], cmap="gray_r"); ax.axis("off")
        ax.set_title(f"V: {CLASS_NAMES[y_te[i]]}\nB: {CLASS_NAMES[pred[i]]}", fontsize=7)
    fig.suptitle("Véletlen hibás példák (V = valódi, B = becsült)", fontsize=9)
    save(fig, "08_hibas_peldak.png")

    # legmagabiztosabb hibák -> gyakran címkézési hiba vagy kétértelmű kép
    conf = p[wrong, pred[wrong]]
    top = wrong[np.argsort(-conf)[:16]]
    errors["most_confident_errors"] = [{"test_index": int(i), "valodi": CLASS_NAMES[y_te[i]],
                                        "becsult": CLASS_NAMES[pred[i]],
                                        "magabiztossag": round(float(p[i, pred[i]]), 3)} for i in top]
    fig, axes = plt.subplots(2, 8, figsize=(10, 3.2))
    for ax, i in zip(axes.flat, top):
        ax.imshow(x_te[i, ..., 0], cmap="gray_r"); ax.axis("off")
        ax.set_title(f"V: {CLASS_NAMES[y_te[i]]}\nB: {CLASS_NAMES[pred[i]]} {p[i, pred[i]]:.0%}", fontsize=6.5)
    fig.suptitle("A modell legmagabiztosabb hibái – több valószínűleg hibás címke", fontsize=9)
    save(fig, "09_legmagabiztosabb_hibak.png")

    # kalibráció / bizonytalanság: helyes vs hibás predikciók magabiztossága
    fig, ax = plt.subplots(figsize=(6, 2.8))
    ax.hist(p.max(1)[pred == y_te], bins=30, alpha=0.7, label="helyes", density=True)
    ax.hist(p.max(1)[pred != y_te], bins=30, alpha=0.7, label="hibás", density=True)
    ax.set_xlabel("a modell magabiztossága (max softmax)"); ax.legend()
    ax.set_title("Magabiztosság eloszlása")
    save(fig, "10_magabiztossag.png")
    errors["accuracy_when_confidence_above_0.9"] = round(float((pred == y_te)[p.max(1) > 0.9].mean()), 4)
    errors["share_of_test_with_confidence_above_0.9"] = round(float((p.max(1) > 0.9).mean()), 4)
    json.dump(errors, open(os.path.join(RES, "error_analysis.json"), "w", encoding="utf-8"),
              indent=2, ensure_ascii=False)

    # --- 5. Interpretálhatóság: saliency map (gradiens a bemenet szerint) ----
    if best != "Baseline_LogReg":
        model = keras.models.load_model(os.path.join(MOD, f"{best}.keras"))
        # A softmax előtti pontszámot (logit) használjuk, mert a softmax 100%-nál
        # telítődik és a gradiens eltűnik. SmoothGrad: 30 zajos másolat átlaga.
        penult = keras.Model(model.inputs, model.layers[-2].output)
        W, b = model.layers[-1].get_weights()
        picks = [np.where((y_te == c) & (pred == c))[0][0] for c in [0, 1, 6, 7, 8]]
        picks += list(top[:3])
        fig, axes = plt.subplots(2, len(picks), figsize=(1.5 * len(picks), 3.4))
        for j, i in enumerate(picks):
            c = int(pred[i])
            xb = np.repeat(x_te[i:i + 1], 30, axis=0)
            xb = xb + np.random.default_rng(j).normal(0, 0.1, xb.shape).astype("float32")
            x = tf.convert_to_tensor(xb)
            with tf.GradientTape() as tape:
                tape.watch(x)
                logit = tf.reduce_sum(penult(x, training=False) * W[:, c], axis=1) + b[c]
            g = tf.reduce_mean(tf.abs(tape.gradient(logit, x)), axis=0)[..., 0].numpy()
            axes[0, j].imshow(x_te[i, ..., 0], cmap="gray_r"); axes[0, j].axis("off")
            axes[0, j].set_title(f"V: {CLASS_NAMES[y_te[i]]}\nB: {CLASS_NAMES[pred[i]]}", fontsize=7)
            axes[1, j].imshow(x_te[i, ..., 0], cmap="gray")
            axes[1, j].imshow(g, cmap="jet", alpha=0.55); axes[1, j].axis("off")
        fig.suptitle("Saliency map (SmoothGrad): mely pixelek befolyásolják leginkább a döntést", fontsize=9)
        save(fig, "11_saliency.png")

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(errors, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
