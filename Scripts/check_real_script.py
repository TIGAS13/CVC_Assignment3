"""O script REAL da webcam dá a mesma idade que a réplica offline (test_webcam_pipeline.py)?

O test_webcam_pipeline.py repete os passos da webcam à mão, por isso um erro que existisse só no
webcam_inference_attributes.py não apareceria lá. Este programa corre o script verdadeiro, com --source,
sobre algumas das mesmas imagens e compara a idade que ele imprime com a da réplica.

    python check_real_script.py --attributes-checkpoint ../checkpoints/resnet18_aligned.pt --utk-dir ../data/UTKFace --results ../results/webcam_pipeline_scrfd.csv --detector scrfd --n 10

--results tem de ser o CSV da corrida do test_webcam_pipeline.py com o MESMO detetor (e o mesmo checkpoint).
"""
import argparse
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from lab_common import list_images

PRED = re.compile(r"^PRED area=(\d+) age=(-?[\d.]+) gender_prob=([\d.]+)\s*$")


def parse_largest_face(stdout):
    """Idade da maior cara impressa pelo script (None se não houve cara)."""
    faces = []
    for line in stdout.splitlines():
        m = PRED.match(line.strip())
        if m:
            faces.append((int(m.group(1)), float(m.group(2))))
    return max(faces)[1] if faces else None


def main():
    p = argparse.ArgumentParser(description="Script real da webcam contra a réplica offline")
    p.add_argument("--attributes-checkpoint", required=True)
    p.add_argument("--utk-dir", required=True, help="pasta com as imagens ORIGINAIS do UTKFace")
    p.add_argument("--results", required=True, help="CSV do test_webcam_pipeline.py (colunas name, age_true, age_webcam_path)")
    p.add_argument("--detector", default="scrfd", choices=["scrfd", "retinaface"])
    p.add_argument("--mode", default="aligned", choices=["aligned", "bbox"])
    p.add_argument("--n", type=int, default=10, help="nº de imagens (espalhadas por idade)")
    p.add_argument("--script", default="webcam_inference_attributes.py")
    args = p.parse_args()

    ref = pd.read_csv(args.results).sort_values("age_true").reset_index(drop=True)
    pick = ref.iloc[np.linspace(0, len(ref) - 1, min(args.n, len(ref))).round().astype(int)]
    originals = {q.name: q for q in list_images(args.utk_dir)}
    script = Path(__file__).resolve().parent / args.script

    rows = []
    for r in pick.itertuples(index=False):
        if r.name not in originals:
            print(f"AVISO: {r.name} não está em --utk-dir")
            continue
        cmd = [sys.executable, str(script), "--attributes-checkpoint", args.attributes_checkpoint,
               "--source", str(originals[r.name]), "--detector", args.detector, "--mode", args.mode,
               "--max-frames", "1", "--no-display", "--print-preds"]
        out = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                             cwd=script.parent)
        age = parse_largest_face(out.stdout)
        if out.returncode != 0:
            print(f"ERRO ao correr o script em {r.name}:\n{out.stderr[-600:]}")
            continue
        rows.append((r.name, r.age_true, r.age_webcam_path, age))
        shown = "sem cara" if age is None else f"{age:7.3f}"
        print(f"{r.name[:34]:34s} real={r.age_true:5.0f} réplica={r.age_webcam_path:7.3f} script real={shown}")

    ok = [(a, b) for _, _, a, b in rows if b is not None]
    if not ok:
        raise SystemExit("Sem resultados comparáveis.")
    diff = np.abs(np.array([a - b for a, b in ok]))
    print(f"\nImagens comparadas: {len(ok)} de {len(rows)} | diferença máxima {diff.max():.4f} anos | média {diff.mean():.4f}")
    if len(ok) < len(rows):
        print("AVISO: em algumas imagens o script real não encontrou cara e a réplica sim.")
    if diff.max() < 0.05 and len(ok) == len(rows):
        print("VEREDITO: IDÊNTICO. O script real da webcam e a réplica dão a mesma idade.")
    else:
        print("VEREDITO: DIFERENTE. Há uma diferença entre o script real e a réplica: não ignorar.")


if __name__ == "__main__":
    main()
