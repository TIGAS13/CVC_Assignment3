"""Testa o caminho da webcam com imagens ORIGINAIS do UTKFace (idade conhecida).

Para cada imagem: detetor -> make_crop -> Resize PIL -> normalizar -> modelo, exatamente como o
webcam_inference_attributes.py. Compara a idade prevista com a do nome do ficheiro e, se deres
--crops-dir, com a previsão feita sobre o recorte guardado no dataset (o do treino/teste).

    python test_webcam_pipeline.py \
        --attributes-checkpoint ../checkpoints/resnet18_aligned.pt \
        --utk-dir ../data/UTKFace --test-csv ../data/test.csv \
        --crops-dir ../data/UTKFace_crops/aligned_s128_z0.7 --n 200

Para o modelo bbox acrescenta --mode bbox (e --crops-dir da pasta bbox_s128_m0.25).
Usa imagens do test.csv (nunca vistas no treino). Corre com --detector scrfd e depois retinaface.
"""
import argparse
import csv
from pathlib import Path

import numpy as np

AGE_BANDS = [(0, 12), (13, 19), (20, 39), (40, 59), (60, 200)]


def band_of(age):
    for i, (lo, hi) in enumerate(AGE_BANDS):
        if lo <= age <= hi:
            return i
    return len(AGE_BANDS) - 1


def stratified_sample(items, n, seed):
    """items: lista de (nome, idade). Escolhe ~n/5 por faixa (ou o que houver)."""
    rng = np.random.default_rng(seed)
    per = max(1, n // len(AGE_BANDS))
    chosen = []
    for b in range(len(AGE_BANDS)):
        pool = [it for it in items if band_of(it[1]) == b]
        k = min(per, len(pool))
        idx = rng.permutation(len(pool))[:k]
        chosen += [pool[i] for i in idx]
    return chosen


def summarize(true, pred, label):
    true, pred = np.asarray(true, float), np.asarray(pred, float)
    err = pred - true
    print(f"\n{label}: n={len(true)} | MAE={np.mean(np.abs(err)):.2f} | RMSE={np.sqrt(np.mean(err**2)):.2f} "
          f"| viés={np.mean(err):+.2f} | <=5 anos={np.mean(np.abs(err) <= 5)*100:.1f}%")
    bands = np.array([band_of(a) for a in true])
    for b, (lo, hi) in enumerate(AGE_BANDS):
        m = bands == b
        if m.any():
            name = f"{lo}-{hi}" if hi < 200 else f"{lo}+"
            print(f"   faixa {name:>6}: n={int(m.sum()):>3} MAE={np.mean(np.abs(err[m])):.2f} "
                  f"viés={np.mean(err[m]):+.2f}")


def main():
    import cv2
    import torch
    from PIL import Image
    from torchvision import transforms as T

    from alignment import make_crop
    from detectors import build_detector
    from lab_common import list_images, read_image
    from webcam_inference_attributes import (IMAGENET_MEAN, IMAGENET_STD, load_attribute_model,
                                             resolve_retinaface_weights)

    ap = argparse.ArgumentParser()
    ap.add_argument("--attributes-checkpoint", required=True)
    ap.add_argument("--utk-dir", required=True, help="pasta com as imagens ORIGINAIS do UTKFace")
    ap.add_argument("--test-csv", required=True, help="data/test.csv (coluna filename, age)")
    ap.add_argument("--crops-dir", default=None, help="pasta dos recortes do dataset (opcional)")
    ap.add_argument("--detector", default="scrfd", choices=["scrfd", "retinaface"])
    ap.add_argument("--det-weights", default=None)
    ap.add_argument("--mode", default="aligned", choices=["aligned", "bbox"])
    ap.add_argument("--zoom", type=float, default=0.7)
    ap.add_argument("--crop-size", type=int, default=128)
    ap.add_argument("--conf-thresh", type=float, default=0.6)
    ap.add_argument("--min-face-px", type=int, default=60)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="../results/webcam_pipeline_test.csv")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.detector == "retinaface":
        detector = build_detector("retinaface", weights=resolve_retinaface_weights(args.det_weights),
                                  network="mobilenetv2", conf_threshold=args.conf_thresh)
    else:
        detector = build_detector("scrfd", conf_threshold=args.conf_thresh)
    model, backbone, img_size, ckpt_mode = load_attribute_model(args.attributes_checkpoint, None, device)
    model.eval()  # garante BatchNorm/Dropout em modo de inferência (com batch 1 faz diferença)
    print(f"Detetor: {args.detector} | {backbone} ({img_size}px, mode={args.mode}, zoom={args.zoom}) | {device}")
    if ckpt_mode and ckpt_mode != args.mode:
        print(f"AVISO: o checkpoint foi treinado com '{ckpt_mode}' mas --mode={args.mode}")

    resize = T.Resize((img_size, img_size))
    prep = T.Compose([T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

    def predict(face_bgr):
        pil = Image.fromarray(cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB))
        with torch.no_grad():
            age, _ = model(prep(resize(pil)).unsqueeze(0).to(device))
        return float(age.item())

    # imagens do test.csv e caminhos originais (procura por nome em --utk-dir)
    with open(args.test_csv, encoding="utf-8") as f:
        rows = [(r.get("filename") or r.get("name"), float(r["age"])) for r in csv.DictReader(f)]
    originals = {p.name: p for p in list_images(args.utk_dir)}
    rows = [r for r in rows if r[0] in originals]
    if not rows:
        raise SystemExit("Nenhuma imagem do test.csv encontrada em --utk-dir (confirma o caminho).")
    sample = stratified_sample(rows, args.n, args.seed)
    print(f"Imagens: {len(sample)} (do test.csv, estratificadas por faixa)")

    results, no_face, filtered, missing_crop = [], 0, 0, 0
    for name, age in sample:
        img = read_image(originals[name])
        if img is None:
            continue
        boxes, scores, lms = detector.detect(img)
        if len(boxes) == 0:
            no_face += 1
            continue
        w, h = boxes[:, 2] - boxes[:, 0], boxes[:, 3] - boxes[:, 1]
        keep = (scores >= args.conf_thresh) & (w >= args.min_face_px) & (h >= args.min_face_px)
        if not keep.any():
            filtered += 1
            continue
        boxes, lms, w, h = boxes[keep], lms[keep], w[keep], h[keep]
        i = int((w * h).argmax())  # maior cara (o UTKFace tem uma cara principal por imagem)
        crop = make_crop(img, boxes[i], lms[i], mode=args.mode, size=args.crop_size, zoom=args.zoom)
        if crop is None:
            filtered += 1
            continue
        row = {"name": name, "age_true": age, "age_webcam_path": predict(crop), "age_stored_crop": np.nan}
        if args.crops_dir:
            stored = read_image(Path(args.crops_dir) / name)
            if stored is not None:
                row["age_stored_crop"] = predict(stored)
            else:
                missing_crop += 1
        results.append(row)

    print(f"\nSem deteção: {no_face} | filtradas (confiança/tamanho/recorte): {filtered} | avaliadas: {len(results)}")
    if not results:
        raise SystemExit("Sem resultados.")
    if args.crops_dir and missing_crop:
        print(f"AVISO: {missing_crop} recortes não encontrados em --crops-dir (nome ou extensão diferentes?)")
    print("NOTA: a amostra é estratificada (mesmo nº por faixa), por isso o MAE global não é comparável "
          "com os 4,46 do teste. Compara faixa a faixa com a Tabela IV.")

    true = [r["age_true"] for r in results]
    summarize(true, [r["age_webcam_path"] for r in results], "Caminho da webcam (imagem original)")
    stored = np.array([r["age_stored_crop"] for r in results])
    ok = ~np.isnan(stored)
    if ok.any():
        summarize(np.array(true)[ok], stored[ok], "Recorte guardado do dataset")
        d = np.abs(np.array([r["age_webcam_path"] for r in results])[ok] - stored[ok])
        print(f"\nDiferença entre os dois caminhos na MESMA imagem: média {d.mean():.2f} anos, "
              f"mediana {np.median(d):.2f}, máx {d.max():.2f}")
        print("(perto de 0 = pipeline consistente com o treino; valores grandes = há uma diferença a investigar)")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        wr.writeheader()
        wr.writerows(results)
    print(f"\nGuardado em {out}")


if __name__ == "__main__":
    main()