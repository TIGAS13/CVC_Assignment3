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
from evaluate_emotion7 import COMMON7, load_model as load_emotion_model, restrict7
from face_id import FICHEIRO_GALERIA, carregar_galeria, embedding_com_landmarks, identificar
from live_attributes import COLORS as EMO_COLORS  # as mesmas cores por emoção da outra aplicação
from model import EMOTIONS, MultiTaskFaceAttributes, age_to_group_label
from lab_common import ROOT, read_image, write_image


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
    # Checkpoints antigos (só idade + género) não têm a sentiment_head: é a única falta aceite
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    missing = [k for k in missing if not k.startswith("sentiment_head.")]
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint incompatível. Em falta: {missing} | a mais: {unexpected}")
    model.to(device).eval()
    return model, backbone_name, img_size, crop_mode


def load_gallery(path: str, threshold_override: float | None):
    """Templates por pessoa + limiar. Devolve (None, None) se a galeria não existir."""
    if not Path(path).exists():
        print(f"AVISO: galeria não encontrada em {path}: identificação desligada. "
              "Corre primeiro: python avaliar_face_id.py")
        return None, None
    gallery, threshold = carregar_galeria(path)
    if threshold_override is not None:
        threshold = threshold_override
    print(f"Identificação: {len(gallery[0])} pessoas na galeria | limiar {threshold:.3f}")
    return gallery, threshold


def parse_args():
    parser = argparse.ArgumentParser(
        description="Inferência Webcam: Deteção + Idade/Género (--attributes-checkpoint) + "
                    "Expressão facial (--emotion-checkpoint)")
    parser.add_argument(
        "--attributes-checkpoint", "--attr-weights",
        dest="attributes_checkpoint",
        type=str,
        default="../checkpoints/resnet18_aligned.pt",
        help="Caminho para o checkpoint treinado (ex: ../checkpoints/resnet18_aligned.pt)",
    )
    parser.add_argument(
        "--emotion-checkpoint",
        type=str,
        default="../checkpoints/r18_ls01.pt",
        help="Checkpoint com a cabeça de emoção treinada (usado SÓ para a expressão facial)",
    )
    parser.add_argument(
        "--emo-classes",
        type=int,
        default=7,
        choices=[7, 8],
        help="7 = sem Contempt (protocolo da avaliação); 8 = todas as saídas do modelo",
    )
    parser.add_argument(
        "--emo-margin",
        type=float,
        default=0.0,
        help="Margem do recorte da emoção (caixa do detetor; o AffectNet tem recortes apertados)",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=3,
        help="Nº de emoções mostradas por baixo da caixa (1 = só a prevista)",
    )
    parser.add_argument(
        "--min-conf",
        type=float,
        default=0.4,
        help="Confiança mínima da emoção; abaixo disto mostra 'Incerto'",
    )
    parser.add_argument(
        "--gallery",
        type=str,
        default=FICHEIRO_GALERIA,
        help="Galeria de identidades (templates + limiar validado), criada pelo avaliar_face_id.py",
    )
    parser.add_argument(
        "--id-threshold",
        type=float,
        default=None,
        help="Substitui o limiar de identificação guardado na galeria (por omissão usa o validado)",
    )
    parser.add_argument(
        "--no-id",
        action="store_true",
        help="Desliga a identificação facial (tecla 'i' liga/desliga durante a execução)",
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

    # 3. Modelo da expressão facial (outro checkpoint; só se usa a sentiment_head)
    emo_model, emo_ckpt = load_emotion_model(args.emotion_checkpoint, device)
    emo_size = int(emo_ckpt.get("img_size", 224))
    emo_names = COMMON7 if args.emo_classes == 7 else EMOTIONS
    emo_resize = T.Resize((emo_size, emo_size))
    print(f"Expressão: {Path(args.emotion_checkpoint).stem} ({emo_ckpt.get('backbone')}), recorte bbox "
          f"m{args.emo_margin}, {args.emo_classes} classes")

    # 4. Galeria de identidades (ArcFace + limiar validado no avaliar_face_id.py)
    gallery, id_threshold = load_gallery(args.gallery, args.id_threshold)
    show_id = gallery is not None and not args.no_id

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
            emo_tensors = []
            valid_indices = []

            for idx, (box, lm) in enumerate(zip(boxes, landmarks)):
                # Usa exatamente a mesma função e zoom=0.7 do prepare_utkface.py
                face_bgr = make_crop(
                    frame, box, lm,
                    mode=args.mode,
                    size=args.crop_size,
                    zoom=args.zoom,
                )
                # Expressão: recorte pela caixa do detetor, quadrado e sem margem (como o AffectNet)
                emo_bgr = make_crop(frame, box, lm, mode="bbox", size=128, margin=args.emo_margin)
                if face_bgr is None or emo_bgr is None:
                    continue
                last_crop = face_bgr
                face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
                face_pil = Image.fromarray(face_rgb)
                crops_tensors.append(preprocess(resize(face_pil)))
                emo_pil = Image.fromarray(cv2.cvtColor(emo_bgr, cv2.COLOR_BGR2RGB))
                emo_tensors.append(preprocess(emo_resize(emo_pil)))
                valid_indices.append(idx)

            if crops_tensors:
                batch = torch.stack(crops_tensors).to(device)

                with torch.no_grad():
                    # o modelo devolve (idade, género, emoção); este script só usa as duas primeiras
                    age_preds, gender_logits = attr_model(batch)[:2]
                    gender_probs = torch.sigmoid(gender_logits).cpu().numpy()
                    ages = age_preds.cpu().numpy()
                attr_ms = (time.perf_counter() - t_attr) * 1000
                attr_times.append(attr_ms)

                # Expressão com o outro modelo (só a 3.ª saída interessa)
                with torch.no_grad():
                    emo_logits = emo_model(torch.stack(emo_tensors).to(device))[2]
                    if args.emo_classes == 7:
                        emo_logits = restrict7(emo_logits)  # retira o logit de Contempt antes do softmax
                    emo_probs = emo_logits.softmax(1).cpu().numpy()

                # Suavização temporal (opcional): mediana das últimas previsões, só com 1 cara
                if args.smooth > 0 and len(valid_indices) == 1:
                    history.append(float(ages[0]))
                    ages[0] = float(np.median(history))

                for idx, age_val, g_prob, e_prob in zip(valid_indices, ages, gender_probs, emo_probs):
                    x1, y1, x2, y2 = map(int, boxes[idx])

                    # Identidade: alinhamento 112x112 pelos 5 landmarks + ArcFace + cosseno com a galeria
                    if show_id:
                        emb = embedding_com_landmarks(frame, landmarks[idx])
                        if emb is None:
                            name, sim = "Unknown", float("nan")
                        else:
                            name, sim = identificar(emb, gallery, id_threshold)
                        known = name != "Unknown"
                        id_label = f"{name} ({sim:.2f})"
                        (tw, th), _ = cv2.getTextSize(id_label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)
                        y_id = max(th + 4, y1 - 56)
                        cv2.rectangle(frame, (x1, y_id - th - 6), (x1 + tw + 8, y_id + 6),
                                      (0, 140, 0) if known else (0, 0, 180), -1)
                        cv2.putText(frame, id_label, (x1 + 4, y_id), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                                    (255, 255, 255), 2, cv2.LINE_AA)
                    age_years = max(0, int(round(float(age_val))))
                    age_group = age_to_group_label(age_val)
                    if args.print_preds:
                        print(f"PRED area={(x2 - x1) * (y2 - y1)} age={float(age_val):.4f} gender_prob={float(g_prob):.4f}")

                    gender_str = "F" if g_prob >= 0.5 else "M"
                    conf_g = g_prob if g_prob >= 0.5 else (1.0 - g_prob)
                    if conf_g < args.gender_thresh:
                        gender_str = "?"  # confiança baixa: não afirmar o género

                    order = np.argsort(-e_prob)
                    top, conf_e = emo_names[order[0]], float(e_prob[order[0]])
                    emo_label = f"{top} ({conf_e:.0%})" if conf_e >= args.min_conf else f"Incerto ({top} {conf_e:.0%})"
                    emo_color = (0, 255, 255) if conf_e >= args.min_conf else (160, 160, 160)

                    label = f"{gender_str} ({conf_g:.0%}) | {age_years}a [{age_group}]"
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(
                        frame, emo_label, (x1, max(20, y1 - 32)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, emo_color, 2
                    )
                    cv2.putText(
                        frame, label, (x1, max(40, y1 - 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
                    )
                    # barras do top-k ao lado da caixa (como no live_attributes.py)
                    if args.topk > 1:
                        bx, bw = x2 + 8, 90
                        if bx + bw + 80 > frame.shape[1]:          # sem espaço à direita: à esquerda
                            bx = max(0, x1 - bw - 88)
                        for r, k in enumerate(order[:args.topk]):
                            yy = y1 + r * 20
                            p = float(e_prob[k])
                            cv2.rectangle(frame, (bx, yy), (bx + bw, yy + 14), (50, 50, 50), -1)
                            cv2.rectangle(frame, (bx, yy), (bx + int(bw * p), yy + 14), EMO_COLORS[emo_names[k]], -1)
                            cv2.putText(frame, f"{emo_names[k]} {p * 100:.0f}%", (bx + bw + 4, yy + 12),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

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
        if key == ord("i") and gallery is not None:
            show_id = not show_id
            print(f"Identificação {'ligada' if show_id else 'desligada'}")
        if key == ord("r"):   # recarregar a galeria (ex.: depois de inscrever alguém e correr avaliar_face_id.py)
            gallery, id_threshold = load_gallery(args.gallery, args.id_threshold)
            show_id = gallery is not None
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