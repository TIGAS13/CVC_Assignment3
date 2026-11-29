"""Prova que o pré-processamento da aplicação é IGUAL ao do treino (sem detetor pelo meio).

Usa as caixas e os landmarks GUARDADOS no manifesto (os mesmos com que se fizeram os recortes de
treino), volta a gerar o recorte com o make_crop sobre a imagem original e compara-o, pixel a pixel,
com o recorte guardado em disco. Como o prepare_utkface.py gravou os recortes em JPEG (qualidade 95),
o recorte novo também é passado por JPEG q95 antes de comparar.

    python check_crop_identity.py --utk-dir ../data/UTKFace --crops-dir ../data/UTKFace_crops/aligned_s128_z0.7 --n 200

Resultado esperado se o código está certo: diferença média ~0 níveis de cinzento.
Opcional: --attributes-checkpoint compara também as idades previstas nos dois recortes.
"""
import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from alignment import make_crop
from lab_common import read_image

KPS = [f"k{i}" for i in range(10)]


def jpeg_roundtrip(img, quality=95):
    """O mesmo que o write_image + read_image do prepare_utkface.py, mas em memória."""
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def main():
    p = argparse.ArgumentParser(description="O make_crop reproduz os recortes de treino?")
    p.add_argument("--utk-dir", required=True, help="pasta com as imagens ORIGINAIS do UTKFace")
    p.add_argument("--crops-dir", required=True, help="pasta dos recortes guardados (aligned_s128_z0.7 ou bbox_s128_m0.25)")
    p.add_argument("--manifest", default="../data/utkface_manifest.csv")
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--mode", default="aligned", choices=["aligned", "bbox"])
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--zoom", type=float, default=0.7)
    p.add_argument("--margin", type=float, default=0.25)
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--attributes-checkpoint", default=None, help="(opcional) compara também as idades previstas")
    args = p.parse_args()

    df = pd.read_csv(args.manifest)
    df = df[(df.det_ok == 1) & (df.split == args.split)]
    df = df.sample(n=min(args.n, len(df)), random_state=args.seed)

    model = prep = resize = None
    if args.attributes_checkpoint:
        import torch
        from PIL import Image
        from torchvision import transforms as T

        from webcam_inference_attributes import IMAGENET_MEAN, IMAGENET_STD, load_attribute_model

        device = torch.device("cpu")
        model, _, img_size, _ = load_attribute_model(args.attributes_checkpoint, None, device)
        resize = T.Resize((img_size, img_size))
        prep = T.Compose([T.ToTensor(), T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

        def predict(bgr):
            pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
            with torch.no_grad():
                return float(model(prep(resize(pil)).unsqueeze(0))[0].item())

    raw_diffs, rt_diffs, rt_max, age_diffs, missing = [], [], [], [], 0
    for row in df.itertuples(index=False):
        original = read_image(Path(args.utk_dir) / row.path)
        stored = read_image(Path(args.crops_dir) / row.name)
        if original is None or stored is None:
            missing += 1
            continue
        box = [row.x1, row.y1, row.x2, row.y2]
        landmarks = np.array([getattr(row, k) for k in KPS], dtype=float)
        new = make_crop(original, box, landmarks, mode=args.mode, size=args.size, zoom=args.zoom, margin=args.margin)
        if new is None or new.shape != stored.shape:
            missing += 1
            continue
        raw_diffs.append(np.abs(new.astype(float) - stored.astype(float)).mean())
        new_rt = jpeg_roundtrip(new)
        d = np.abs(new_rt.astype(float) - stored.astype(float))
        rt_diffs.append(d.mean())
        rt_max.append(d.max())
        if model is not None:
            age_diffs.append(abs(predict(new) - predict(stored)))

    n = len(rt_diffs)
    if n == 0:
        raise SystemExit("Nenhuma imagem comparada: confirma --utk-dir, --crops-dir e o --manifest.")
    print(f"Imagens comparadas: {n} (não comparáveis: {missing}) | modo={args.mode} tamanho={args.size} zoom={args.zoom}")
    print("Diferença média por pixel (0-255), recorte novo vs guardado:")
    print(f"   sem JPEG:  média {np.mean(raw_diffs):.3f}")
    print(f"   com JPEG:  média {np.mean(rt_diffs):.3f} | pior imagem (média) {np.max(rt_diffs):.3f} | pixel mais diferente {int(np.max(rt_max))}")
    if age_diffs:
        print(f"Diferença de idade prevista (novo vs guardado): média {np.mean(age_diffs):.3f} | máx {np.max(age_diffs):.3f} anos")

    if np.mean(rt_diffs) < 0.5:
        print("\nVEREDITO: IDÊNTICO. O make_crop com estes parâmetros reproduz os recortes do treino.")
    else:
        print("\nVEREDITO: DIFERENTE. O recorte da aplicação não coincide com o do treino: confirma --mode/--size/--zoom/--margin "
              "(devem ser os do prepare_utkface.py) e o alignment.py.")


if __name__ == "__main__":
    main()
