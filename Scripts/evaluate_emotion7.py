"""Avaliação da expressão facial nas 7 classes comuns (sem Contempt).

O modelo tem 8 saídas (AffectNet), mas o BTFER só tem as 7 emoções básicas. Para a
comparação ser justa, as duas avaliações usam exatamente o mesmo protocolo:
  - o logit de Contempt é retirado ANTES do softmax/argmax (o modelo nunca pode
    prever uma classe que não existe no conjunto de teste);
  - as imagens com label Contempt são retiradas do AffectNet;
  - nenhum treino adicional (o BTFER é só teste, cross-dataset).

    python evaluate_emotion7.py --checkpoint ..\\checkpoints\\r18_ls01.pt
    python evaluate_emotion7.py --checkpoint ..\\checkpoints\\r18_ls01.pt --datasets btfer --btfer-root D:\\BTFER
    python evaluate_emotion7.py --checkpoint ..\\checkpoints\\r18_ls01.pt --datasets affectnet --crop aligned --zoom 0.9

BTFER: pasta com uma subpasta por emoção (angry, disgust, fear, happy, neutral, sad,
surprise; aceita sinónimos e subpastas intermédias, ex.: BTFER/test/angry/*.jpg).
As imagens já vêm recortadas (256x256), por isso por omissão usam-se tal como estão,
tal como o AffectNet no treino (--crop none).

Gera em results/eval/<tag>/emotion7/:
    <dataset>/metrics.json, per_class.csv, predictions.csv, confusion.png
    summary[_<recorte>].md / .tex accuracy, balanced accuracy, P/R/F1 macro (+ por classe)
    confusion_comparison.png      matrizes de confusão lado a lado
    f1_by_class.png               F1 por emoção nos vários conjuntos
"""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                             precision_recall_fscore_support)
from torch.utils.data import DataLoader, Dataset

from affectnet_data import get_transforms
from alignment import make_crop
from lab_common import IMAGE_EXTENSIONS, RESULTS, ROOT, read_image
from model import EMOTIONS, MultiTaskFaceAttributes

# 7 classes comuns, pela ordem do modelo; KEEP7 = índices das saídas do modelo a manter
COMMON7 = [e for e in EMOTIONS if e != "Contempt"]
KEEP7 = [EMOTIONS.index(e) for e in COMMON7]
TO7 = {orig: new for new, orig in enumerate(KEEP7)}

# Nomes de pastas aceites (minúsculas) -> emoção
SYNONYMS = {
    "anger": "Anger", "angry": "Anger",
    "disgust": "Disgust", "disgusted": "Disgust",
    "fear": "Fear", "fearful": "Fear", "scared": "Fear",
    "happy": "Happy", "happiness": "Happy", "joy": "Happy",
    "sad": "Sad", "sadness": "Sad",
    "surprise": "Surprise", "surprised": "Surprise",
    "neutral": "Neutral",
    "contempt": "Contempt",
}

DATASET_NAMES = {"affectnet": "AffectNet", "btfer": "BTFER"}


# --------------------------------------------------------------------------- modelo
def load_model(path, device):
    """Carrega um checkpoint do train_attributes.py com a cabeça de emoção treinada."""
    ckpt = torch.load(path, map_location=device)
    if not ckpt.get("trained_sentiment", False):
        raise SystemExit(f"{path} não tem a cabeça de emoção treinada.")
    model = MultiTaskFaceAttributes(ckpt.get("backbone", "resnet18"), pretrained=False).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


def restrict7(emo_logits):
    """Retira o logit de Contempt: (B, 8) -> (B, 7), pela ordem de COMMON7."""
    return emo_logits[:, KEEP7]


def utk_crop_config(ckpt):
    """Tamanho e zoom do recorte da idade/género (só ficam no nome da pasta de treino)."""
    m = re.search(r"aligned_s(\d+)_z([\d.]+)", str(ckpt.get("args", {}).get("data_dir", "")))
    return (int(m.group(1)), float(m.group(2))) if m else (128, 0.7)


class FaceCropper:
    """Re-deteta a cara numa imagem já recortada e refaz o recorte (alinhado ou bbox).

    As imagens dos datasets de expressão têm a cara a ocupar quase tudo, o que
    atrapalha o detetor; por isso acrescenta-se uma margem preta antes de detetar.
    """

    def __init__(self, mode="aligned", size=128, zoom=1.0, margin=0.25, det_size=640, conf=0.3, pad=0.3):
        from detectors import ScrfdDetector
        self.detector = ScrfdDetector(det_size=det_size, conf_threshold=conf)
        self.mode, self.size, self.zoom, self.margin, self.pad = mode, size, zoom, margin, pad

    def __call__(self, bgr):
        h, w = bgr.shape[:2]
        p = int(self.pad * max(h, w))
        padded = cv2.copyMakeBorder(bgr, p, p, p, p, cv2.BORDER_CONSTANT, value=0)
        boxes, _, lms = self.detector.detect(padded)
        if len(boxes) == 0:
            return None
        i = int(np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])))   # a maior cara
        return make_crop(padded, boxes[i], lms[i], mode=self.mode, size=self.size,
                         zoom=self.zoom, margin=self.margin)


# --------------------------------------------------------------------------- dados
def load_affectnet7(root, split):
    from affectnet_data import load_samples
    samples = load_samples(root, split)
    n_contempt = sum(1 for _, l in samples if EMOTIONS[l] == "Contempt")
    print(f"AffectNet {split}: {len(samples)} imagens, retiradas {n_contempt} de Contempt")
    return [(p, l) for p, l in samples if EMOTIONS[l] != "Contempt"]


def load_btfer(root):
    """Imagens em <root>/**/<emoção>/*.jpg; a emoção é a pasta mais próxima com nome conhecido."""
    root = Path(root)
    if not root.is_dir():
        raise SystemExit(f"Não encontrei o BTFER em {root}. Descarrega-o (Kaggle) e usa --btfer-root.")
    samples, unknown, dropped = [], Counter(), Counter()
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        label = next((SYNONYMS[part.lower()] for part in reversed(path.relative_to(root).parts[:-1])
                      if part.lower() in SYNONYMS), None)
        if label is None:
            unknown[str(path.parent.relative_to(root))] += 1
        elif label not in COMMON7:
            dropped[label] += 1
        else:
            samples.append((str(path), EMOTIONS.index(label)))
    for folder, n in unknown.items():
        print(f"AVISO: {n} imagens em '{folder}' ignoradas (pasta sem nome de emoção conhecido)")
    for label, n in dropped.items():
        print(f"BTFER: retiradas {n} imagens de {label} (fora das 7 classes comuns)")
    if not samples:
        raise SystemExit(f"Nenhuma imagem com emoção reconhecida em {root}")
    counts = Counter(EMOTIONS[l] for _, l in samples)
    print(f"BTFER: {len(samples)} imagens | " + ", ".join(f"{e}={counts.get(e, 0)}" for e in COMMON7))
    return samples


class EmotionImages(Dataset):
    """Devolve (imagem, label em 0..6, recorte_ok)."""

    def __init__(self, samples, transform, cropper=None):
        self.samples, self.transform, self.cropper = samples, transform, cropper

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, label = self.samples[idx]
        ok = True
        if self.cropper is None:
            img = Image.open(path).convert("RGB")
        else:
            bgr = read_image(path)
            crop = self.cropper(bgr)
            ok = crop is not None
            img = Image.fromarray(cv2.cvtColor(crop if ok else bgr, cv2.COLOR_BGR2RGB))   # sem cara: imagem inteira
        return self.transform(img), TO7[label], ok


# --------------------------------------------------------------------------- avaliação
@torch.no_grad()
def predict(model, loader, device):
    labels, probs, oks = [], [], []
    for x, y, ok in loader:
        _, _, emo = model(x.to(device, non_blocking=True))
        probs.append(restrict7(emo).softmax(1).cpu().numpy())
        labels.append(y.numpy())
        oks.append(ok.numpy())
    return np.concatenate(labels), np.concatenate(probs), np.concatenate(oks)


def ece(y, prob, n_bins=15):
    conf, hit = prob.max(1), prob.argmax(1) == y
    total = 0.0
    for lo, hi in zip(np.linspace(0, 1, n_bins + 1)[:-1], np.linspace(0, 1, n_bins + 1)[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(conf[m].mean() - hit[m].mean())
    return float(total)


def emotion_metrics(y, prob):
    pred = prob.argmax(1)
    labels = list(range(len(COMMON7)))
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=labels, average="macro", zero_division=0)
    pc, rc, fc, sc = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    ranks = np.argsort(-prob, axis=1)
    return {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        # = média dos recalls por classe (igual ao recall macro quando todas as classes têm amostras)
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision_macro": float(p),
        "recall_macro": float(r),
        "f1_macro": float(f),
        "f1_weighted": float(precision_recall_fscore_support(y, pred, labels=labels, average="weighted",
                                                             zero_division=0)[2]),
        "top2_acc": float(np.mean([t in row[:2] for t, row in zip(y, ranks)])),
        "top3_acc": float(np.mean([t in row[:3] for t, row in zip(y, ranks)])),
        "ece": ece(y, prob),
        "per_class": {e: {"precision": float(pc[i]), "recall": float(rc[i]), "f1": float(fc[i]),
                          "support": int(sc[i])} for i, e in enumerate(COMMON7)},
        "confusion": confusion_matrix(y, pred, labels=labels).tolist(),
    }


# --------------------------------------------------------------------------- figuras
def draw_confusion(ax, cm, title, show_ylabel=True):
    cm = np.asarray(cm)
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ticks = range(len(COMMON7))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(COMMON7, rotation=45, ha="right")
    ax.set_yticklabels(COMMON7)
    ax.set_xlabel("Emoção prevista")
    if show_ylabel:
        ax.set_ylabel("Emoção real")
    ax.set_title(title)
    # Só as contagens, em letra legível no relatório; a cor dá a proporção por classe real (recall)
    for i in ticks:
        for j in ticks:
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=11,
                    color="white" if norm[i, j] > 0.5 else "black")
    return im


def title_for(name, m):
    return (f"{name} (n={m['n']})\nAcc={m['accuracy'] * 100:.1f}% | Bal. acc={m['balanced_accuracy'] * 100:.1f}%"
            f" | F1={m['f1_macro']:.3f}")


def save_single(out_dir, name, m):
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = draw_confusion(ax, m["confusion"], title_for(name, m))
    fig.colorbar(im, ax=ax, fraction=0.046, label="Recall por classe")
    plt.tight_layout()
    plt.savefig(out_dir / "confusion.png", dpi=200)
    plt.close(fig)


def save_comparison(out_dir, results, suffix=""):
    fig, axes = plt.subplots(1, len(results), figsize=(6.8 * len(results) + 1, 6.5), squeeze=False,
                             layout="constrained")
    for k, (name, m) in enumerate(results):
        im = draw_confusion(axes[0, k], m["confusion"], title_for(name, m), show_ylabel=(k == 0))
    fig.colorbar(im, ax=axes[0, :].tolist(), shrink=0.8, label="Recall por classe")
    plt.savefig(out_dir / f"confusion_comparison{suffix}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    width = 0.8 / len(results)
    x = np.arange(len(COMMON7))
    for k, (name, m) in enumerate(results):
        vals = [m["per_class"][e]["f1"] for e in COMMON7]
        bars = ax.bar(x + (k - (len(results) - 1) / 2) * width, vals, width, label=name)
        ax.bar_label(bars, fmt="%.2f", fontsize=7, padding=2)
    ax.set_xticks(x)
    ax.set_xticklabels(COMMON7)
    ax.set_ylabel("F1")
    ax.set_ylim(0, 1)
    ax.set_title("F1 por emoção (7 classes comuns)")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / f"f1_by_class{suffix}.png", dpi=200)
    plt.close(fig)


def write_summary(out_dir, results, model_label, suffix=""):
    from compare_attributes import Table, pct, write_tables

    names = [n for n, _ in results]
    t1 = Table(f"Expressão facial, 7 classes comuns ({model_label}); valores em %",
               ["Conjunto", "n"], [("", ["Accuracy", "Balanced acc.", "Precisão (macro)",
                                         "Recall (macro)", "F1 (macro)", "Top-2", "ECE"])])
    t1.fmt[""] = pct
    for name, m in results:
        t1.add([name, m["n"], m["accuracy"], m["balanced_accuracy"], m["precision_macro"],
                m["recall_macro"], m["f1_macro"], m["top2_acc"], m["ece"]])

    t2 = Table(f"Precisão / recall / F1 por emoção ({model_label})", ["Emoção"],
               [(n, ["P", "R", "F1"]) for n in names])
    for n in names:
        t2.fmt[n] = lambda v: f"{v:.3f}"
    for e in COMMON7:
        row = [e]
        for _, m in results:
            c = m["per_class"][e]
            row += [c["precision"], c["recall"], c["f1"]]
        t2.add(row)

    tables = [t1, t2]
    if len(results) == 2:
        (a, ma), (b, mb) = results
        t3 = Table(f"Recall por emoção: {a} vs {b} (%; Δ em pontos percentuais)", ["Emoção"],
                   [("", [a, b, "Δ"])])
        t3.fmt[""] = pct
        for e in COMMON7 + ["Média (balanced acc.)"]:
            if e in COMMON7:
                ra, rb = ma["per_class"][e]["recall"], mb["per_class"][e]["recall"]
            else:
                ra, rb = ma["balanced_accuracy"], mb["balanced_accuracy"]
            t3.add([e, ra, rb, f"{(rb - ra) * 100:+.1f}"])
        tables.append(t3)
    write_tables(tables, out_dir, f"summary{suffix}")


# --------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description="Avaliação da expressão facial nas 7 classes comuns")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--datasets", nargs="+", choices=["affectnet", "btfer"], default=["affectnet", "btfer"])
    p.add_argument("--affectnet-root", default=str(ROOT / "AffectNetCustom"))
    p.add_argument("--affectnet-split", default="test", choices=["val", "test"])
    p.add_argument("--btfer-root", default=str(ROOT / "BTFER"))
    p.add_argument("--crop", choices=["none", "aligned", "bbox"], default="none",
                   help="none = imagem tal como está (por omissão, como no treino); aligned/bbox = re-detetar e "
                        "recortar como na webcam")
    p.add_argument("--zoom", type=float, default=1.0, help="zoom do recorte alinhado (--crop aligned)")
    p.add_argument("--margin", type=float, default=0.1, help="margem do recorte bbox (--crop bbox)")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=2, help="ignorado com --crop (o detetor corre no processo)")
    p.add_argument("--out-dir", default=None, help="por omissão results/eval/<tag>/emotion7")
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_model(args.checkpoint, device)
    tag = ckpt.get("tag") or Path(args.checkpoint).stem
    tf = get_transforms(ckpt.get("img_size", 224), train=False)

    cropper, suffix = None, ""
    if args.crop != "none":
        cropper = FaceCropper(args.crop, size=128, zoom=args.zoom, margin=args.margin)
        suffix = f"_aligned_z{args.zoom}" if args.crop == "aligned" else f"_bbox_m{args.margin}"

    out_root = Path(args.out_dir) if args.out_dir else RESULTS / "eval" / tag / "emotion7"
    results = []
    for ds in args.datasets:
        if ds == "affectnet":
            samples, split = load_affectnet7(args.affectnet_root, args.affectnet_split), args.affectnet_split
            name = f"AffectNet {split}"
        else:
            samples, split, name = load_btfer(args.btfer_root), "all", "BTFER"
        name += suffix.replace("_", " ")

        loader = DataLoader(EmotionImages(samples, tf, cropper), batch_size=args.batch_size, shuffle=False,
                            num_workers=0 if cropper else args.num_workers)
        y, prob, ok = predict(model, loader, device)
        m = emotion_metrics(y, prob)
        m.update({"dataset": ds, "split": split, "crop": args.crop + suffix, "checkpoint": str(args.checkpoint),
                  "tag": tag, "classes": COMMON7, "contempt_logit_removed": True,
                  "face_not_found": int((~ok.astype(bool)).sum())})

        out_dir = out_root / f"{ds}_{split}{suffix}"
        out_dir.mkdir(parents=True, exist_ok=True)
        pred_df = pd.DataFrame(prob, columns=[f"p_{e}" for e in COMMON7])
        pred_df.insert(0, "face_found", ok.astype(int))
        pred_df.insert(0, "pred", prob.argmax(1))
        pred_df.insert(0, "label", y)
        pred_df.insert(0, "path", [s for s, _ in samples])
        pred_df.to_csv(out_dir / "predictions.csv", index=False)
        pd.DataFrame(m["per_class"]).T.to_csv(out_dir / "per_class.csv")
        with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
            json.dump(m, f, indent=2, ensure_ascii=False)
        save_single(out_dir, name, m)

        print(f"\n=== {name} | {tag} | 7 classes (logit de Contempt retirado) ===")
        print(f"Accuracy:           {m['accuracy'] * 100:.2f}%")
        print(f"Balanced accuracy:  {m['balanced_accuracy'] * 100:.2f}%")
        print(f"Precisão macro:     {m['precision_macro'] * 100:.2f}%")
        print(f"Recall macro:       {m['recall_macro'] * 100:.2f}%")
        print(f"F1 macro:           {m['f1_macro']:.3f}")
        print(f"Top-2 / Top-3:      {m['top2_acc'] * 100:.1f}% / {m['top3_acc'] * 100:.1f}%  | ECE {m['ece'] * 100:.2f}%")
        if cropper:
            print(f"Sem cara detetada:  {m['face_not_found']} (usada a imagem inteira)")
        print(f"Guardado em: {out_dir}")
        results.append((name, m))

    out_root.mkdir(parents=True, exist_ok=True)
    print()
    write_summary(out_root, results, tag, suffix)
    save_comparison(out_root, results, suffix)
    print(f"Tabelas e figuras em: {out_root}")


if __name__ == "__main__":
    main()
