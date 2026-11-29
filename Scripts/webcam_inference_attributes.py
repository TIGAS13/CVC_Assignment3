import argparse
import time
import os
import psutil
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

from alignment import make_crop
from detectors import build_detector
from lab_common import ROOT, read_image, write_image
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
        "--det-size",
        type=int,
        default=640,
        help="Resolução de entrada do detetor (640 por defeito; 320 é ~4x mais rápido em CPU)",
    )
    parser.add_argument(
        "--gender-thresh",
        type=float,
        default=0.0,
        help="Confiança mínima do género; abaixo disto mostra '?' (0 = desligado). Escolher na validação.",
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
        "--source",
        type=str,
        default=None,
        help="Imagem (.jpg/.png) ou vídeo em vez da webcam, para testes repetíveis",
    )
    parser.add_argument("--print-preds", action="store_true", help="Imprime a idade e a prob. de género de cada cara (linhas PRED)")
    parser.add_argument("--max-frames", type=int, default=0, help="Termina depois de N frames (0 = sem limite)")
    parser.add_argument("--no-display", action="store_true", help="Não abre a janela (útil com --source)")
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
            det_size=args.det_size,
        )
    else:
        detector = build_detector(
            name="scrfd",
            conf_threshold=args.conf_thresh,
            det_size=args.det_size,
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
    loop_times, det_times, attr_times = [], [], []  # em segundos / ms, para o relatório

    source_image, cap, n_frames = None, None, 0
    if args.source and args.source.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
        source_image = read_image(args.source)  # imagem fixa: a mesma frame em cada iteração
        if source_image is None:
            raise RuntimeError(f"Não consegui ler a imagem {args.source}")
        if args.no_display and not args.max_frames:
            args.max_frames = 1  # sem janela e sem limite ficaria num ciclo infinito
    else:
        cap = cv2.VideoCapture(args.source if args.source else args.camera)
        if not cap.isOpened():
            raise RuntimeError(f"Não foi possível abrir a fonte de vídeo: {args.source or args.camera}")
    proc = psutil.Process(os.getpid())
    n_cpus = psutil.cpu_count() or 1
    proc.cpu_percent()
    cpu_samples, ram_samples = [], []
    last_sys_t = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    while True:
        t_loop = time.perf_counter()
        attr_ms = 0.0
        if source_image is not None:
            ret, frame = True, source_image.copy()
        else:
            ret, frame = cap.read()
        if not ret:
            break
        n_frames += 1

        t_det = time.perf_counter()
        boxes, scores, landmarks = detector.detect(frame)
        det_ms = (time.perf_counter() - t_det) * 1000
        det_times.append(det_ms)

        if len(boxes) > 0:
            widths = boxes[:, 2] - boxes[:, 0]
            heights = boxes[:, 3] - boxes[:, 1]
            keep = (scores >= args.conf_thresh) & (widths >= args.min_face_px) & (heights >= args.min_face_px)
            boxes, scores, landmarks = boxes[keep], scores[keep], landmarks[keep]

        if len(boxes) > 0:
            t_attr = time.perf_counter()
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
                attr_ms = (time.perf_counter() - t_attr) * 1000
                attr_times.append(attr_ms)

                # Suavização temporal (opcional): mediana das últimas previsões, só com 1 cara
                if args.smooth > 0 and len(valid_indices) == 1:
                    history.append(float(ages[0]))
                    ages[0] = float(np.median(history))

                for idx, age_val, g_prob in zip(valid_indices, ages, gender_probs):
                    x1, y1, x2, y2 = map(int, boxes[idx])
                    age_years = max(0, int(round(float(age_val))))
                    age_group = age_to_group_label(age_val)
                    if args.print_preds:
                        print(f"PRED area={(x2 - x1) * (y2 - y1)} age={float(age_val):.4f} gender_prob={float(g_prob):.4f}")

                    gender_str = "F" if g_prob >= 0.5 else "M"
                    conf_g = g_prob if g_prob >= 0.5 else (1.0 - g_prob)
                    if conf_g < args.gender_thresh:
                        gender_str = "?"  # confiança baixa: não afirmar o género

                    label = f"{gender_str} ({conf_g:.0%}) | {age_years}a [{age_group}]"
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        frame, label, (x1, max(20, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
                    )

        else:
            history.clear()  # sem cara: recomeça a mediana
            if args.print_preds:
                print("PRED none")

        if loop_times:
            fps = 1.0 / np.mean(loop_times[-30:])
            cv2.putText(frame, f"FPS {fps:.1f} | det {det_ms:.1f} ms | attr {attr_ms:.1f} ms", (10, 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

        if args.no_display:
            key = 255  # sem janela
        else:
            cv2.imshow(f"Webcam - {args.detector} + {backbone_name}", frame)
            key = cv2.waitKey(1) & 0xFF
        loop_times.append(time.perf_counter() - t_loop)
        if n_frames > 10 and (time.perf_counter() - last_sys_t) >= 1.0:
            cpu_samples.append(proc.cpu_percent() / n_cpus)
            ram_samples.append(proc.memory_info().rss / (1024 ** 2))
            last_sys_t = time.perf_counter()
        if args.max_frames and n_frames >= args.max_frames:
            break
        if key == ord("q"):
            break
        if key == ord("s") and last_crop is not None:
            write_image("debug_crop.jpg", last_crop)  # compara com uma imagem de UTKFace_crops
            print("Recorte guardado em debug_crop.jpg")

    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()

    # resumo (ignora as 10 primeiras frames, que incluem o arranque dos modelos)
    if len(loop_times) > 20:
        lt = np.array(loop_times[10:])
        print(f"\nFrames: {len(lt)} | FPS médio: {1.0 / lt.mean():.1f} | latência do ciclo: "
              f"média {lt.mean() * 1000:.1f} ms, p95 {np.percentile(lt, 95) * 1000:.1f} ms")
        print(f"Deteção: {np.mean(det_times[10:]):.1f} ms | Atributos: "
              f"{np.mean(attr_times[10:]) if len(attr_times) > 10 else float('nan'):.1f} ms (por frame com caras)")
        if ram_samples:
            print(f"RAM processo: média {np.mean(ram_samples):.0f} MB | pico {np.max(ram_samples):.0f} MB")
        if cpu_samples:
            print(f"CPU processo: média {np.mean(cpu_samples):.1f}%")
        if torch.cuda.is_available():
            print(f"VRAM PyTorch (pico): {torch.cuda.max_memory_allocated() / (1024 ** 2):.0f} MB")




if __name__ == "__main__":
    main()