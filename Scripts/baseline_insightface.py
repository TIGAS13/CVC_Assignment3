"""Baseline: modelo genderage pré-treinado do InsightFace no UTKFace.

Usa as caixas já detetadas no manifesto (prepare_utkface.py) e o mesmo split,
por isso é diretamente comparável com os modelos treinados. Grava no mesmo
formato que o evaluate_attributes.py (results/eval/<tag>/), para entrar no
compare_attributes.py.

    python baseline_insightface.py                # split test
    python baseline_insightface.py --utk-dir ..\\UTKFace
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from lab_common import ROOT, RESULTS, load_manifest, onnx_providers, read_image
from model import age_to_group_idx


def main():
    p = argparse.ArgumentParser(description="Baseline InsightFace genderage no UTKFace")
    p.add_argument("--utk-dir", default=str(ROOT / "UTKFace"), help="Pasta das imagens ORIGINAIS do UTKFace")
    p.add_argument("--split", choices=["train", "val", "test"], default="test")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--tag", default="insightface")
    args = p.parse_args()

    from insightface.app import FaceAnalysis
    from insightface.app.common import Face

    providers, ctx_id = onnx_providers()
    app = FaceAnalysis(name="buffalo_l", allowed_modules=["detection", "genderage"], providers=providers)
    app.prepare(ctx_id=ctx_id, det_size=(320, 320))
    genderage = app.models["genderage"]

    df = load_manifest()
    df = df[(df.det_ok == 1) & (df.split == args.split)]
    if args.limit:
        df = df.head(args.limit)

    rows, times = [], []
    for row in tqdm(df.itertuples(index=False), total=len(df), desc=f"genderage ({args.split})"):
        img = read_image(Path(args.utk_dir) / row.path)
        if img is None:
            continue
        face = Face(bbox=np.array([row.x1, row.y1, row.x2, row.y2], dtype=np.float32))
        t0 = time.perf_counter()
        gender, age = genderage.get(img, face)
        times.append((time.perf_counter() - t0) * 1000.0)
        rows.append({
            "name": row.name, "age": row.age, "gender": row.gender, "race": row.race,
            "age_pred": float(age),
            # InsightFace: 1 = masculino; UTKFace: 0 = masculino -> converter
            "gender_pred": 0 if int(gender) == 1 else 1,
            "gender_prob": np.nan,  # o genderage não devolve probabilidade
        })

    result = pd.DataFrame(rows)
    out_dir = RESULTS / "eval" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_dir / "utk_predictions.csv", index=False)

    err = result.age_pred - result.age
    true_g = result.age.map(age_to_group_idx)
    pred_g = result.age_pred.map(age_to_group_idx)
    summary = {
        "tag": args.tag,
        "backbone": "insightface_genderage",
        "utk_eval": f"manifesto, split '{args.split}'",
        "params_m": None,
        "latency_ms": float(np.mean(times[5:])) if len(times) > 5 else None,  # inclui o alinhamento interno
        "mae": float(err.abs().mean()),
        "rmse": float(np.sqrt((err ** 2).mean())),
        "within_5": float((err.abs() <= 5).mean()),
        "age_group_acc": float((true_g == pred_g).mean()),
        "gender_acc": float((result.gender == result.gender_pred).mean()),
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\nInsightFace genderage ({args.split}, n={len(result)}): MAE={summary['mae']:.2f} | "
          f"Acc faixa={summary['age_group_acc']*100:.1f}% | Acc género={summary['gender_acc']*100:.1f}%")
    print(f"Guardado em: {out_dir}")


if __name__ == "__main__":
    main()
