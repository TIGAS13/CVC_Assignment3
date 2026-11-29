"""Aplicação em tempo real: deteção + idade + género + expressão facial (webcam ou vídeo).

    python live_attributes.py                                   (modelo r18_ls01 por omissão)
    python live_attributes.py --topk 3 --classes 8
    python live_attributes.py --source video.mp4 --save out.mp4
    python live_attributes.py --checkpoint ..\\checkpoints\\outro_modelo.pt

Teclas: q/ESC sair | k mostrar/esconder top-k | s guardar captura

Cada cara tem DOIS recortes, um por tarefa, iguais aos do treino:
  - idade/género: alinhado pelos 5 landmarks (size/zoom do treino, ex.: s128 z0.7);
  - emoção: caixa do detetor, quadrada e sem margem (o AffectNet tem recortes apertados).
    Medido no AffectNet test (evaluate_emotion7.py --crop): com o recorte da idade
    (z0.7) a accuracy cai de 62% para 37%; com a caixa sem margem fica nos 62%.
Os dois recortes vão no mesmo batch (um só forward).

As probabilidades são suavizadas no tempo por cara (EMA), com um seguimento simples
por IoU entre frames; abaixo de --min-conf a emoção aparece como "Incerto".
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import torch

from alignment import make_crop
from detectors import build_detector
from evaluate_emotion7 import COMMON7, load_model, restrict7, utk_crop_config
from lab_common import RESULTS, ROOT, write_image
from model import EMOTIONS

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# BGR, uma cor por emoção
COLORS = {"Anger": (40, 40, 220), "Disgust": (40, 140, 40), "Fear": (160, 60, 160), "Happy": (0, 200, 255),
          "Sad": (200, 120, 40), "Surprise": (0, 140, 255), "Neutral": (180, 180, 180), "Contempt": (120, 90, 60)}


def to_tensor(crops_bgr, img_size):
    """Lista de recortes BGR -> tensor normalizado (igual ao get_transforms(train=False))."""
    batch = []
    for c in crops_bgr:
        rgb = cv2.cvtColor(cv2.resize(c, (img_size, img_size), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
        batch.append(((rgb.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1))
    return torch.from_numpy(np.stack(batch))


def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


class Tracker:
    """Associa caras entre frames (IoU guloso) e suaviza as previsões com uma EMA."""

    def __init__(self, alpha=0.3, iou_thr=0.3, max_missed=10):
        self.alpha, self.iou_thr, self.max_missed = alpha, iou_thr, max_missed
        self.tracks = []

    def update(self, boxes, emo_probs, ages, p_fem):
        for t in self.tracks:
            t["missed"] += 1
        out = []
        free = list(self.tracks)
        for box, pe, age, pf in zip(boxes, emo_probs, ages, p_fem):
            best = max(free, key=lambda t: iou(t["box"], box), default=None)
            if best is not None and iou(best["box"], box) >= self.iou_thr:
                free = [t for t in free if t is not best]   # por identidade (o == compararia os arrays)
                a = self.alpha
                best["emo"] = (1 - a) * best["emo"] + a * pe
                best["age"] = (1 - a) * best["age"] + a * age
                best["p_fem"] = (1 - a) * best["p_fem"] + a * pf
                best["box"], best["missed"] = box, 0
                out.append(best)
            else:
                t = {"box": box, "emo": pe.copy(), "age": float(age), "p_fem": float(pf), "missed": 0}
                self.tracks.append(t)
                out.append(t)
        self.tracks = [t for t in self.tracks if t["missed"] <= self.max_missed]
        return out


def draw_face(frame, t, names, min_conf, topk, show_age):
    x1, y1, x2, y2 = [int(v) for v in t["box"]]
    order = np.argsort(-t["emo"])
    top, conf = names[order[0]], float(t["emo"][order[0]])
    color = COLORS[top] if conf >= min_conf else (128, 128, 128)
    label = f"{top} {conf * 100:.0f}%" if conf >= min_conf else f"Incerto ({top} {conf * 100:.0f}%)"
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    lines = [label]
    if show_age:
        lines.append(f"{t['age']:.0f} anos | {'F' if t['p_fem'] >= 0.5 else 'M'} "
                     f"{max(t['p_fem'], 1 - t['p_fem']) * 100:.0f}%")
    for i, text in enumerate(reversed(lines)):
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        yb = y1 - 6 - i * (th + 10)
        cv2.rectangle(frame, (x1, yb - th - 6), (x1 + tw + 6, yb + 4), color if i == len(lines) - 1 else (40, 40, 40), -1)
        cv2.putText(frame, text, (x1 + 3, yb), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (0, 0, 0) if i == len(lines) - 1 else (255, 255, 255), 2, cv2.LINE_AA)

    if topk > 1:   # barras do top-k ao lado da caixa
        bx, bw = x2 + 8, 90
        if bx + bw + 80 > frame.shape[1]:
            bx = max(0, x1 - bw - 88)
        for r, k in enumerate(order[:topk]):
            yy = y1 + r * 20
            p = float(t["emo"][k])
            cv2.rectangle(frame, (bx, yy), (bx + bw, yy + 14), (50, 50, 50), -1)
            cv2.rectangle(frame, (bx, yy), (bx + int(bw * p), yy + 14), COLORS[names[k]], -1)
            cv2.putText(frame, f"{names[k]} {p * 100:.0f}%", (bx + bw + 4, yy + 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)


def main():
    p = argparse.ArgumentParser(description="Idade + género + expressão facial em tempo real")
    p.add_argument("--checkpoint", default=str(ROOT / "checkpoints" / "r18_ls01.pt"),
                   help="modelo multi-tarefa (idade + género + emoção); por omissão o r18_ls01")
    p.add_argument("--source", default="0", help="índice da câmara ou caminho de um vídeo")
    p.add_argument("--detector", choices=["scrfd", "retinaface"], default="scrfd")
    p.add_argument("--det-size", type=int, default=640)
    p.add_argument("--det-conf", type=float, default=0.5)
    p.add_argument("--classes", type=int, choices=[7, 8], default=7,
                   help="7 = sem Contempt (o protocolo da avaliação); 8 = todas as saídas do modelo")
    p.add_argument("--topk", type=int, default=3, help="nº de emoções nas barras (1 = só a prevista)")
    p.add_argument("--min-conf", type=float, default=0.4, help="abaixo disto mostra 'Incerto'")
    p.add_argument("--ema", type=float, default=0.3, help="peso do frame atual na suavização (1 = sem suavizar)")
    p.add_argument("--emo-margin", type=float, default=0.0, help="margem do recorte da emoção (bbox)")
    p.add_argument("--no-age", action="store_true", help="mostrar só a expressão")
    p.add_argument("--save", default=None, help="gravar o vídeo anotado (.mp4)")
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ckpt = load_model(args.checkpoint, device)
    img_size = ckpt.get("img_size", 224)
    crop_mode = ckpt.get("crop_mode", "aligned")
    utk_size, utk_zoom = utk_crop_config(ckpt)
    names = COMMON7 if args.classes == 7 else EMOTIONS
    print(f"Modelo {ckpt.get('tag')} ({ckpt.get('backbone')}) | idade/género: {crop_mode} s{utk_size} z{utk_zoom} "
          f"| emoção: bbox m{args.emo_margin}, {args.classes} classes | {device}")

    detector = build_detector(args.detector, det_size=args.det_size, conf_threshold=args.det_conf)
    src = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(src, cv2.CAP_DSHOW) if isinstance(src, int) else cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Não consegui abrir a fonte de vídeo: {args.source}")

    writer = None
    tracker = Tracker(alpha=args.ema)
    show_topk = args.topk > 1
    fps, t_prev = 0.0, time.perf_counter()
    win = "Atributos faciais (q para sair)"

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        boxes, scores, lms = detector.detect(frame)
        keep = scores >= args.det_conf
        boxes, lms = boxes[keep], lms[keep]

        faces = []
        if len(boxes):
            ag_crops, emo_crops, kept = [], [], []
            for b, lm in zip(boxes, lms):
                ag = make_crop(frame, b, lm, mode=crop_mode, size=utk_size, zoom=utk_zoom)
                emo = make_crop(frame, b, lm, mode="bbox", size=128, margin=args.emo_margin)
                if ag is not None and emo is not None:
                    ag_crops.append(ag)
                    emo_crops.append(emo)
                    kept.append(b)
            if kept:
                n = len(kept)
                x = to_tensor(ag_crops + emo_crops, img_size).to(device)
                with torch.no_grad():
                    age, g_logit, e_logit = model(x)
                e_logit = e_logit[n:]                       # emoção: recortes da caixa
                if args.classes == 7:
                    e_logit = restrict7(e_logit)            # sem Contempt, como na avaliação
                faces = tracker.update(kept, e_logit.softmax(1).cpu().numpy(),
                                       age[:n].cpu().numpy(), g_logit[:n].sigmoid().cpu().numpy())
        else:
            tracker.update([], [], [], [])

        for t in faces:
            draw_face(frame, t, names, args.min_conf, args.topk if show_topk else 1, not args.no_age)

        now = time.perf_counter()
        fps = 0.9 * fps + 0.1 / max(now - t_prev, 1e-6)
        t_prev = now
        cv2.putText(frame, f"{fps:.1f} FPS | {len(faces)} cara(s)", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 0), 2, cv2.LINE_AA)

        if args.save:
            if writer is None:
                Path(args.save).parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"),
                                         cap.get(cv2.CAP_PROP_FPS) or 25, (frame.shape[1], frame.shape[0]))
            writer.write(frame)

        cv2.imshow(win, frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("k"):
            show_topk = not show_topk
        if key == ord("s"):
            path = RESULTS / "live" / f"captura_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
            write_image(path, frame)
            print(f"Captura guardada: {path}")

    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
