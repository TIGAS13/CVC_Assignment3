import argparse
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

from alignment import make_crop
from detectors import build_detector
from lab_common import ROOT, write_image
from model import MultiTaskFaceAttributes, age_to_group_label

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def resolve_retinaface_weights(user_weights: str | None) -> str:
    """Procura automaticamente os pesos do RetinaFace se não forem passados."""
    if user_weights and Path(user_weights).exists():
        return user_weights

    candidates = [
        ROOT / "weights" / "mobilenetv2_final.pth",
        ROOT / "weights" / "mobilenetv2_final",
        ROOT / "weights" / "retinaface_mv2.pth",
        ROOT / "retinaface-pytorch" / "weights" / "mobilenetv2_final.pth",
        ROOT / "retinaface-pytorch" / "weights" / "retinaface_mv2.pth",
        Path("../weights/mobilenetv2_final.pth"),
        Path("../weights/mobilenetv2_final"),
        Path("../weights/retinaface_mv2.pth"),
    ]
    for c in candidates:
        if c.exists():
            return str(c)

    raise FileNotFoundError(
        "Pesos do RetinaFace não encontrados. Passa o caminho com --det-weights <caminho_real> "
        "ou usa --detector scrfd."
    )


def load_attribute_model(ckpt_path: str, backbone_override: str | None, device: torch.device):
    """Carrega o checkpoint gerado pelo train_attributes.py."""
    ckpt_file = Path(ckpt_path)
    if not ckpt_file.exists():
        raise FileNotFoundError(f"Checkpoint de atributos não encontrado: {ckpt_file.resolve()}")

    ckpt = torch.load(str(ckpt_file), map_location="cpu", weights_only=True)
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state_dict = ckpt["state_dict"]
        backbone_name = backbone_override or ckpt.get("backbone", "resnet18")
        img_size = int(ckpt.get("img_size", 224))
        crop_mode = ckpt.get("crop_mode")  # None em checkpoints antigos
    else:
        state_dict = ckpt
        backbone_name = backbone_override or "resnet18"
        img_size = 224
        crop_mode = None

    state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    model = MultiTaskFaceAttributes(backbone_name=backbone_name, pretrained=False)
    model.load_state_dict(state_dict, strict=True)
    model.to(device).eval()
    return model, backbone_name, img_size, crop_mode


def parse_args():
    parser = argparse.ArgumentParser(description="Inferência Webcam: Deteção + Atributos Faciais")
    parser.add_argument(
        "--attributes-checkpoint", "--attr-weights",
        dest="attributes_checkpoint",
        type=str,
        default="../checkpoints/resnet18_aligned.pt",
        help="Caminho para o checkpoint treinado (ex: ../checkpoints/resnet18_aligned.pt)",
    )
    parser.add_argument(
        "--detector",
        type=str,
        default="scrfd",
        choices=["scrfd", "retinaface"],
        help="Detetor facial a usar: 'scrfd' ou 'retinaface'",
    )
    parser.add_argument(
        "--det-weights",
        type=str,
        default=None,
        help="Caminho para os pesos do RetinaFace (opcional se estiverem na pasta weights/)",
    )
    parser.add_argument(
        "--backbone",
        type=str,
        default=None,
        choices=["resnet18", "mobilenet_v3_small"],
        help="Força a backbone (normalmente lida automaticamente do checkpoint)",
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="aligned",
        choices=["aligned", "bbox"],
        help="Modo de recorte usado no prepare_utkface.py ('aligned' ou 'bbox')",
    )
    parser.add_argument(
        "--zoom",
        type=float,
        default=0.7,
        help="Zoom do alinhamento usado no prepare_utkface.py (0.7 por defeito)",
    )
    parser.add_argument(
        "--crop-size",
        type=int,
        default=128,
        help="Lado do recorte usado no prepare_utkface.py (128 por defeito)",
    )
    parser.add_argument(
        "--smooth",
        type=int,
        default=0,
        help="Nº de frames para a mediana da idade (0 = desligado; só funciona com 1 cara)",
    )
    parser.add_argument(
        "--conf-thresh",
        type=float,
        default=0.6,
        help="Limiar de confiança para deteção facial",
    )
    parser.add_argument(
        "--min-face-px",
        type=int,
        default=60,
        help="Tamanho mínimo (largura e altura em px) para ignorar falsos positivos no fundo",
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="Índice da webcam",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Inicializar o detetor facial escolhido
    if args.detector == "retinaface":
        det_weights = resolve_retinaface_weights(args.det_weights)
        detector = build_detector(
            name="retinaface",
            weights=det_weights,
            network="mobilenetv2",
            conf_threshold=args.conf_thresh,
        )
    else:
        detector = build_detector(
            name="scrfd",
            conf_threshold=args.conf_thresh,
        )

    # 2. Carregar a backbone treinada pelo train_attributes.py
    attr_model, backbone_name, img_size, ckpt_mode = load_attribute_model(
        args.attributes_checkpoint, args.backbone, device
    )
    print(
        f"Detetor: {args.detector} | Atributos: {backbone_name} ({img_size}x{img_size}, "
        f"mode={args.mode}, zoom={args.zoom}) | Device: {device}"
    )

    if ckpt_mode and ckpt_mode != args.mode:
        print(f"AVISO: o checkpoint foi treinado com '{ckpt_mode}' mas --mode={args.mode}")

    # Mesma cadeia do treino: recorte a crop_size -> Resize (PIL) a img_size -> normalizar
    resize = T.Resize((img_size, img_size))
    preprocess = T.Compose([
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    history = deque(maxlen=max(args.smooth, 1))  # últimas idades previstas
    last_crop = None  # para guardar com a tecla 's'

    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        raise RuntimeError(f"Não foi possível abrir a webcam {args.camera}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        boxes, scores, landmarks = detector.detect(frame)

        if len(boxes) > 0:
            widths = boxes[:, 2] - boxes[:, 0]
            heights = boxes[:, 3] - boxes[:, 1]
            keep = (scores >= args.conf_thresh) & (widths >= args.min_face_px) & (heights >= args.min_face_px)
            boxes, scores, landmarks = boxes[keep], scores[keep], landmarks[keep]

        if len(boxes) > 0:
            crops_tensors = []
            valid_indices = []

            for idx, (box, lm) in enumerate(zip(boxes, landmarks)):
                # Usa exatamente a mesma função e zoom=0.7 do prepare_utkface.py
                face_bgr = make_crop(
                    frame, box, lm,
                    mode=args.mode,
                    size=args.crop_size,
                    zoom=args.zoom,
                )
                if face_bgr is None:
                    continue
                last_crop = face_bgr
                face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
                face_pil = Image.fromarray(face_rgb)
                crops_tensors.append(preprocess(resize(face_pil)))
                valid_indices.append(idx)

            if crops_tensors:
                batch = torch.stack(crops_tensors).to(device)

                with torch.no_grad():
                    age_preds, gender_logits = attr_model(batch)
                    gender_probs = torch.sigmoid(gender_logits).cpu().numpy()
                    ages = age_preds.cpu().numpy()

                # Suavização temporal (opcional): mediana das últimas previsões, só com 1 cara
                if args.smooth > 0 and len(valid_indices) == 1:
                    history.append(float(ages[0]))
                    ages[0] = float(np.median(history))

                for idx, age_val, g_prob in zip(valid_indices, ages, gender_probs):
                    x1, y1, x2, y2 = map(int, boxes[idx])
                    age_years = max(0, int(round(float(age_val))))
                    age_group = age_to_group_label(age_val)

                    gender_str = "F" if g_prob >= 0.5 else "M"
                    conf_g = g_prob if g_prob >= 0.5 else (1.0 - g_prob)

                    label = f"{gender_str} ({conf_g:.0%}) | {age_years}a [{age_group}]"
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        frame, label, (x1, max(20, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
                    )

        else:
            history.clear()  # sem cara: recomeça a mediana

        cv2.imshow(f"Webcam - {args.detector} + {backbone_name}", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key == ord("s") and last_crop is not None:
            write_image("debug_crop.jpg", last_crop)  # compara com uma imagem de UTKFace_crops
            print("Recorte guardado em debug_crop.jpg")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()