
import argparse
import json
import pickle
import time
from pathlib import Path

import numpy as np

from lab_common import DATA, RESULTS, ROOT, read_image




def parse_wider_annotations(ann_file):
    """Lê wider_face_val_bbx_gt.txt.

    Formato por imagem:  caminho / nº de caras / uma linha por cara:
        x y w h blur expression illumination invalid occlusion pose
    (se nº de caras == 0 existe, mesmo assim, uma linha de zeros).
    """
    gts = {}
    with open(ann_file, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
    i = 0
    while i < len(lines):
        rel_path = lines[i]
        n = int(lines[i + 1])
        rows = lines[i + 2: i + 2 + max(n, 1)]
        i += 2 + max(n, 1)
        if n == 0:
            gts[rel_path] = _make_gt(np.zeros((0, 10)))
            continue
        arr = np.array([[float(v) for v in row.split()[:10]] for row in rows])
        gts[rel_path] = _make_gt(arr)
    return gts


def _make_gt(arr):
    boxes = np.zeros((len(arr), 4), dtype=np.float64)
    if len(arr):
        boxes[:, 0:2] = arr[:, 0:2]
        boxes[:, 2:4] = arr[:, 0:2] + arr[:, 2:4]  # x,y,w,h -> x1,y1,x2,y2
    return {
        "boxes": boxes,
        "height": arr[:, 3] if len(arr) else np.zeros(0),
        "blur": arr[:, 4] if len(arr) else np.zeros(0),
        "expression": arr[:, 5] if len(arr) else np.zeros(0),
        "illumination": arr[:, 6] if len(arr) else np.zeros(0),
        "invalid": arr[:, 7] if len(arr) else np.zeros(0),
        "occlusion": arr[:, 8] if len(arr) else np.zeros(0),
        "pose": arr[:, 9] if len(arr) else np.zeros(0),
    }


def find_wider_paths(root):
    """Procura o ficheiro de anotações e a pasta de imagens dentro de `root`
    (aceita as estruturas aninhadas típicas dos downloads)."""
    root = Path(root)
    ann = next(iter(root.rglob("wider_face_val_bbx_gt.txt")), None)
    images = None
    for candidate in root.rglob("images"):
        if candidate.is_dir() and "val" in str(candidate).lower():
            images = candidate
            break
    return ann, images


# ----------------------------------------------------------------------------
# 2) Subconjuntos de avaliação
# ----------------------------------------------------------------------------


def build_subsets(min_height):
    """nome -> função(gt) que devolve a máscara das caras que CONTAM.
    As restantes são ignoradas (detetá-las não é acerto nem falso positivo)."""
    base = lambda g: (g["invalid"] == 0) & (g["height"] >= min_height)  # noqa: E731
    subsets = {"all": base}

    bins = {"size_tiny(<20px)": (0, 20), "size_small(20-50)": (20, 50),
            "size_medium(50-100)": (50, 100), "size_large(>=100)": (100, 1e9)}
    for name, (lo, hi) in bins.items():
        subsets[name] = lambda g, lo=lo, hi=hi: base(g) & (g["height"] >= lo) & (g["height"] < hi)

    flags = {
        "occlusion": {"none": 0, "partial": 1, "heavy": 2},
        "pose": {"typical": 0, "atypical": 1},
        "blur": {"clear": 0, "normal": 1, "heavy": 2},
        "illumination": {"normal": 0, "extreme": 1},
        "expression": {"typical": 0, "exaggerated": 1},
    }
    for flag, values in flags.items():
        for label, value in values.items():
            subsets[f"{flag}_{label}"] = lambda g, f=flag, v=value: base(g) & (g[f] == v)
    return subsets


# ----------------------------------------------------------------------------
# 3) Cálculo da AP
# ----------------------------------------------------------------------------


def iou_matrix(a, b):
    """IoU entre todas as caixas de a (m,4) e b (n,4), formato xyxy."""
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def precompute_matches(dets, gts, iou_thr):
    """Para cada deteção calcula (uma só vez) a melhor GT e o IoU respetivo.
    Independente do subconjunto, por isso poupa tempo nas 17 avaliações."""
    pre = {}
    for key, gt in gts.items():
        boxes, scores = dets[key]["boxes"], dets[key]["scores"]
        order = np.argsort(-scores)  # por score decrescente
        boxes, scores = boxes[order], scores[order]
        if len(boxes) and len(gt["boxes"]):
            ious = iou_matrix(boxes, gt["boxes"])
            best_j, best_iou = ious.argmax(axis=1), ious.max(axis=1)
        else:
            best_j = np.zeros(len(boxes), dtype=int)
            best_iou = np.zeros(len(boxes))
        pre[key] = (scores, best_j, best_iou >= iou_thr)
    return pre


def average_precision(pre, gts, count_fn):
    """AP de um subconjunto. Devolve (ap, recall, precision, scores, n_faces).
    ap é None se o subconjunto não tiver nenhuma cara."""
    all_scores, all_tp = [], []
    n_pos = 0
    for key, gt in gts.items():
        counted = count_fn(gt)
        n_pos += int(counted.sum())
        scores, best_j, matched_iou = pre[key]
        if len(scores) == 0:
            continue
        if len(counted) == 0:  # imagem sem caras: tudo falsos positivos
            all_scores.append(scores)
            all_tp.append(np.zeros(len(scores), dtype=bool))
            continue

        candidate = matched_iou                       # tem uma GT com IoU suficiente
        ignored = candidate & ~counted[best_j]        # a GT não conta -> ignora a deteção
        tp = np.zeros(len(scores), dtype=bool)
        idx = np.where(candidate & counted[best_j])[0]
        # cada GT só pode ser acertada uma vez: a 1.ª deteção (maior score) é TP,
        # as repetidas são falsos positivos
        _, first = np.unique(best_j[idx], return_index=True)
        tp[idx[first]] = True

        keep = ~ignored
        all_scores.append(scores[keep])
        all_tp.append(tp[keep])

    if n_pos == 0:
        return None, np.zeros(0), np.zeros(0), np.zeros(0), 0
    if not all_scores:  # há caras mas o detetor não devolveu nada
        return 0.0, np.zeros(0), np.zeros(0), np.zeros(0), n_pos

    scores = np.concatenate(all_scores)
    tp = np.concatenate(all_tp)
    order = np.argsort(-scores, kind="stable")
    scores, tp = scores[order], tp[order]
    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(~tp)
    recall = tp_cum / n_pos
    precision = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)

    # AP = área sob a curva precisão-recall (interpolação de todos os pontos)
    mrec = np.concatenate(([0.0], recall, [1.0]))
    mpre = np.concatenate(([0.0], precision, [0.0]))
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
    return ap, recall, precision, scores, n_pos


def operating_point(scores, recall, precision, threshold):
    """Precisão e recall quando só se aceitam deteções com score >= threshold."""
    if len(scores) == 0:
        return {"threshold": threshold, "precision": 0.0, "recall": 0.0}
    k = int((scores >= threshold).sum())
    if k == 0:
        return {"threshold": threshold, "precision": 0.0, "recall": 0.0}
    return {"threshold": threshold, "precision": float(precision[k - 1]), "recall": float(recall[k - 1])}


# ----------------------------------------------------------------------------
# 4) Execução do detetor + tempos
# ----------------------------------------------------------------------------


def run_detector(detector, keys, images_dir, warmup=5):
    dets, times, skipped = {}, [], 0
    for n, key in enumerate(keys):
        img = read_image(Path(images_dir) / key)
        if img is None:
            skipped += 1
            dets[key] = {"boxes": np.zeros((0, 4)), "scores": np.zeros(0)}
            continue
        start = time.perf_counter()
        boxes, scores, _ = detector.detect(img)
        elapsed = (time.perf_counter() - start) * 1000.0
        if n >= warmup:  # ignora as primeiras chamadas (inicialização)
            times.append(elapsed)
        dets[key] = {"boxes": np.asarray(boxes, dtype=np.float64), "scores": np.asarray(scores, dtype=np.float64)}
        if (n + 1) % 200 == 0:
            print(f"  {n + 1}/{len(keys)} imagens")
    if skipped:
        print(f"AVISO: {skipped} imagens não puderam ser lidas.")
    return dets, times


def timing_summary(times):
    if not times:
        return {}
    t = np.array(times)
    return {"mean_ms": float(t.mean()), "median_ms": float(np.median(t)),
            "p95_ms": float(np.percentile(t, 95)), "fps_mean": float(1000.0 / t.mean()), "n": len(t)}


def plot_pr_curves(curves, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.figure(figsize=(6, 4.5))
    for name, (rec, prec) in curves.items():
        if len(rec):
            plt.plot(rec, prec, label=name)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(title)
    plt.grid(alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    p = argparse.ArgumentParser(description="Avaliação de detetores no WIDER FACE (val)")
    p.add_argument("--detector", choices=["retinaface", "scrfd"], required=True)
    p.add_argument("--wider-root", default=str(DATA / "WIDER"), help="pasta com WIDER_val e wider_face_split")
    p.add_argument("--ann-file", default=None, help="wider_face_val_bbx_gt.txt (auto-detetado se omitido)")
    p.add_argument("--images-dir", default=None, help="pasta 'images' do WIDER_val (auto-detetada)")
    p.add_argument("--weights", default=None, help="pesos do RetinaFace (.pth)")
    p.add_argument("--network", default="mobilenetv2")
    p.add_argument("--retinaface-repo", default=str(ROOT / "retinaface-pytorch"))
    p.add_argument("--det-size", type=int, default=640, help="resolução de entrada do detetor")
    p.add_argument("--conf-threshold", type=float, default=0.02, help="limiar baixo para a curva PR")
    p.add_argument("--op-threshold", type=float, default=0.6, help="limiar de operação da aplicação")
    p.add_argument("--min-height", type=int, default=10, help="ignora caras com altura < N px")
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--max-images", type=int, default=0, help="0 = todas")
    p.add_argument("--use-cache", action="store_true", help="reutiliza deteções guardadas")
    args = p.parse_args()

    ann_file, images_dir = find_wider_paths(args.wider_root)
    ann_file = Path(args.ann_file) if args.ann_file else ann_file
    images_dir = Path(args.images_dir) if args.images_dir else images_dir
    if ann_file is None or images_dir is None:
        raise SystemExit(f"Não encontrei as anotações/imagens em {args.wider_root}. "
                         "Usa --ann-file e --images-dir (ver README).")
    print(f"Anotações: {ann_file}\nImagens:   {images_dir}")

    gts = parse_wider_annotations(ann_file)
    keys = sorted(gts.keys())
    if args.max_images:
        keys = keys[: args.max_images]
    gts = {k: gts[k] for k in keys}

    out_dir = RESULTS / "wider"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.detector}_{args.det_size}"
    cache_file = out_dir / f"{tag}_dets.pkl"

    if args.use_cache and cache_file.exists():
        with open(cache_file, "rb") as f:
            cached = pickle.load(f)
        dets, times = cached["dets"], cached["times"]
        missing = [k for k in keys if k not in dets]
        if missing:
            raise SystemExit("A cache não cobre todas as imagens pedidas; corre sem --use-cache.")
        print(f"Deteções carregadas da cache ({cache_file.name})")
    else:
        from detectors import build_detector

        detector = build_detector(args.detector, args.weights, args.network, args.retinaface_repo,
                                  conf_threshold=args.conf_threshold, det_size=args.det_size)
        print(f"A correr {args.detector} em {len(keys)} imagens...")
        dets, times = run_detector(detector, keys, images_dir)
        with open(cache_file, "wb") as f:
            pickle.dump({"dets": dets, "times": times}, f)

    pre = precompute_matches(dets, gts, args.iou)
    results, counts, curves, op_point = {}, {}, {}, None
    for name, fn in build_subsets(args.min_height).items():
        ap, rec, prec, scores, n_faces = average_precision(pre, gts, fn)
        results[name] = ap
        counts[name] = n_faces
        if name == "all":
            op_point = operating_point(scores, rec, prec, args.op_threshold)
        if name in ("all", "size_tiny(<20px)", "size_small(20-50)", "size_medium(50-100)", "size_large(>=100)"):
            curves[name] = (rec, prec)

    summary = {
        "detector": args.detector, "det_size": args.det_size, "n_images": len(keys),
        "iou_threshold": args.iou, "min_height": args.min_height,
        "ap": results, "n_faces": counts, "operating_point": op_point, "timing": timing_summary(times),
    }
    with open(out_dir / f"{tag}.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    plot_pr_curves(curves, out_dir / f"{tag}_pr.png", f"{args.detector} ({args.det_size}px) - WIDER val")

    print("\n=== AP (IoU>=%.2f) ===" % args.iou)
    for name, ap in results.items():
        shown = "n/a" if ap is None else f"{ap:.4f}"
        print(f"  {name:<24} {shown:>7}   (caras: {counts[name]})")
    print(f"\nPonto de operação (score>={op_point['threshold']}): "
          f"precisão {op_point['precision']:.3f} | recall {op_point['recall']:.3f}")
    if summary["timing"]:
        t = summary["timing"]
        print(f"Tempo: média {t['mean_ms']:.1f} ms | mediana {t['median_ms']:.1f} ms | "
              f"p95 {t['p95_ms']:.1f} ms | {t['fps_mean']:.1f} FPS")
    print(f"\nGuardado em {out_dir}")


if __name__ == "__main__":
    main()
