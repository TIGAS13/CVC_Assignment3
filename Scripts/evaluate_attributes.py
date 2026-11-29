import json
import time
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import transforms
import matplotlib.pyplot as plt

import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from lab_common import parse_utkface_name

from model import MultiTaskFaceAttributes, AGE_GROUPS, EMOTIONS, age_to_group_idx
from train_attributes import FaceAttributesDataset, load_samples, load_manifest_samples, evaluate, evaluate_sentiment


def save_emotion_figure(y_true, y_pred, metrics, tag, out_dir):
    """Matriz de confusão das emoções: normalizada por linha (recall de cada
    classe, legível apesar do desequilíbrio) e com as contagens em baixo."""
    labels = list(range(len(EMOTIONS)))
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(labels)
    ax.set_yticks(labels)
    ax.set_xticklabels(EMOTIONS, rotation=45, ha="right")
    ax.set_yticklabels(EMOTIONS)
    ax.set_xlabel("Emoção Prevista")
    ax.set_ylabel("Emoção Real")
    ax.set_title(f"Emoção - {tag}\nAcc={metrics['sent_acc']*100:.1f}% | F1-macro={metrics['sent_f1']:.3f}")
    for i in labels:
        for j in labels:
            ax.text(j, i, f"{cm_norm[i, j]*100:.0f}%\n({cm[i, j]})", ha="center", va="center", fontsize=7,
                    color="white" if cm_norm[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, label="Recall por classe")
    plt.tight_layout()
    fig_path = out_dir / "emotion_confusion.png"
    plt.savefig(fig_path, dpi=200)
    plt.close(fig)
    return fig_path


def group_report(y_true, y_pred):
    """MAE por faixa etária (real) e % de erros de faixa que são entre faixas vizinhas."""
    true_g = np.array([age_to_group_idx(a) for a in y_true])
    pred_g = np.array([age_to_group_idx(a) for a in y_pred])

    rows = []
    for g, name in enumerate(AGE_GROUPS):
        mask = true_g == g
        if mask.sum() == 0:
            continue
        rows.append({
            "faixa": name,
            "n": int(mask.sum()),
            "mae": float(np.mean(np.abs(y_true[mask] - y_pred[mask]))),
            "bias": float(np.mean(y_pred[mask] - y_true[mask])),  # >0 = sobrestima
            "acc_faixa": float(np.mean(pred_g[mask] == true_g[mask])),
        })

    wrong = true_g != pred_g
    adjacent = float(np.mean(np.abs(true_g[wrong] - pred_g[wrong]) == 1)) if wrong.any() else 1.0
    return rows, adjacent, true_g, pred_g


def main():
    parser = argparse.ArgumentParser(description="Avaliação dos modelos de Idade + Género + Emoção")
    parser.add_argument("--checkpoint", type=str, required=True, help="Caminho para o .pt treinado")
    parser.add_argument("--data-dir", type=str, required=True, help="Pasta das imagens (aligned ou bbox)")
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"],
                        help="Split do manifesto do UTKFace a avaliar (o val foi usado para escolher o checkpoint)")
    parser.add_argument("--val-csv", type=str, default=None, help="CSV de avaliação (substitui o --split)")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--out-dir", type=str, default="../results")
    parser.add_argument("--affectnet-root", type=str, default=None, help="Pasta do AffectNetCustom")
    parser.add_argument("--affectnet-split", type=str, default="test", choices=["val", "test"],
                        help="Split do AffectNet a avaliar (o val foi usado para escolher o checkpoint)")
    parser.add_argument("--no-sentiment", action="store_true", help="Não avaliar a emoção")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.checkpoint, map_location=device)
    backbone_name = ckpt.get("backbone", "resnet18")
    # checkpoints antigos não têm crop_mode: deduz-se pelo nome da pasta
    crop_mode = ckpt.get("crop_mode") or ("bbox" if "bbox" in Path(args.data_dir).name else "aligned")
    img_size = ckpt.get("img_size", 224)
    print("evaluate_attributes (versão com género)")  # para saberes que é a versão nova
    print(f"Dispositivo: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    # evita avaliar um modelo com recortes diferentes dos do treino (ex.: aligned com bbox)
    crops_name = ckpt.get("crops_name")
    if crops_name and crops_name != Path(args.data_dir).name:
        print(f"AVISO: o modelo foi treinado com '{crops_name}' mas --data-dir é '{Path(args.data_dir).name}'")

    model = MultiTaskFaceAttributes(backbone_name=backbone_name, pretrained=False).to(device)
    # strict=False: checkpoints antigos (só idade + género) não têm a sentiment_head
    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
    missing = [k for k in missing if not k.startswith("sentiment_head.")]
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint incompatível. Em falta: {missing} | a mais: {unexpected}")
    model.eval()

    val_tf = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    split_source = ckpt.get("args", {}).get("split_source", "random")
    if args.val_csv:
        val_samples = load_samples(args.data_dir, args.val_csv)
        utk_desc = f"CSV {args.val_csv}"
        # o load_samples ignora em silêncio os ficheiros que não existem: confirma a contagem
        n_csv = sum(1 for _ in open(args.val_csv, encoding="utf-8")) - 1
        print(f"Imagens avaliadas: {len(val_samples)} (linhas no CSV: {n_csv})")
        if len(val_samples) < n_csv:
            print("AVISO: faltam imagens na pasta de recortes; os resultados não são sobre o conjunto completo.")
    elif split_source == "manifest":
        val_samples = load_manifest_samples(args.data_dir, args.split)
        utk_desc = f"manifesto, split '{args.split}'"
    else:
        # Checkpoints antigos: treinados com o 80/20 aleatório, que não é
        # compatível com o manifesto (o 'test' do manifesto esteve no treino).
        print("AVISO: sem --val-csv, o split é aleatório e pode incluir imagens vistas no treino.")
        all_samples = load_samples(args.data_dir)
        rng = np.random.default_rng(42)
        indices = rng.permutation(len(all_samples))
        split = int(0.8 * len(all_samples))
        val_samples = [all_samples[i] for i in indices[split:]]
        utk_desc = "80/20 aleatório (checkpoint antigo; NÃO comparável com o baseline)"
    print(f"UTKFace: {len(val_samples)} imagens ({utk_desc})")

    val_loader = DataLoader(FaceAttributesDataset(val_samples, val_tf), batch_size=args.batch_size, shuffle=False)
    metrics = evaluate(model, val_loader, nn.SmoothL1Loss(beta=2.0), nn.BCEWithLogitsLoss(), device, 0.1, 1.0)

    # Emoção: só faz sentido se a sentiment_head foi treinada (checkpoints
    # antigos têm-na com pesos aleatórios).
    trained_sentiment = ckpt.get("trained_sentiment", False)
    sent_metrics = None
    if args.no_sentiment:
        pass
    elif not trained_sentiment:
        print("Checkpoint sem a cabeça de emoção treinada: avaliação da emoção ignorada.")
    else:
        from affectnet_data import DEFAULT_ROOT, AffectNetDataset, get_transforms
        from affectnet_data import load_samples as load_affectnet_samples

        aff_root = args.affectnet_root or DEFAULT_ROOT
        aff_ds = AffectNetDataset(load_affectnet_samples(aff_root, args.affectnet_split),
                                  get_transforms(img_size, train=False))
        aff_loader = DataLoader(aff_ds, batch_size=args.batch_size, shuffle=False)
        sent_metrics = evaluate_sentiment(model, aff_loader, nn.CrossEntropyLoss(), device)

    # Medição de latência (ms/imagem) e número de parâmetros
    dummy = torch.randn(1, 3, img_size, img_size, device=device)
    for _ in range(10):
        with torch.no_grad():
            _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(100):
        with torch.no_grad():
            _ = model(dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()
    latency_ms = ((time.perf_counter() - t0) / 100.0) * 1000.0
    params_m = sum(p.numel() for p in model.parameters()) / 1e6

    print(f"\n=== Resultados: {backbone_name} ({crop_mode}) ===")
    print(f"Parâmetros:          {params_m:.2f} M")
    print(f"Latência (1 face):   {latency_ms:.2f} ms")
    print(f"MAE (Idade):         {metrics['mae']:.2f} anos")
    print(f"RMSE (Idade):        {metrics['rmse']:.2f} anos")
    print(f"Erro <= 5 anos:      {metrics['within_5']*100:.1f}%")
    print(f"Acc Faixa Etária:    {metrics['age_group_acc']*100:.2f}%")
    print(f"Acc Género:          {metrics['gender_acc']*100:.2f}%")
    y_true, y_pred = metrics["y_true"], metrics["y_pred"]
    rows, adjacent, true_g, pred_g = group_report(y_true, y_pred)
    print("\nPor faixa etária (real):")
    print(f"{'faixa':>7} {'n':>6} {'MAE':>7} {'viés':>7} {'acc':>7}")
    for r in rows:
        print(f"{r['faixa']:>7} {r['n']:>6} {r['mae']:>7.2f} {r['bias']:>+7.2f} {r['acc_faixa']*100:>6.1f}%")
    print(f"Erros de faixa que são entre faixas vizinhas: {adjacent*100:.1f}%")

    if sent_metrics is not None:
        print(f"Acc Emoção:          {sent_metrics['sent_acc']*100:.2f}%  (AffectNet {args.affectnet_split})")
        print(f"F1-macro Emoção:     {sent_metrics['sent_f1']:.3f}")
        print("\nPor emoção:")
        print(classification_report(sent_metrics["sent_true"], sent_metrics["sent_pred"],
                                    labels=list(range(len(EMOTIONS))), target_names=EMOTIONS,
                                    digits=3, zero_division=0))

    # Tudo o que é desta avaliação vai para results/eval/<tag>/ (lido pelo compare_attributes.py)
    tag = ckpt.get("tag") or (f"{backbone_name}_{crop_mode}" + ("_emo" if trained_sentiment else ""))
    out_dir = Path(args.out_dir) / "eval" / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    utk_df = pd.DataFrame({
        "name": [Path(p).name for p, _, _ in val_samples],
        "age": metrics["y_true"],
        "gender": metrics["gender_true"],
        "race": [parse_utkface_name(p)[2] for p, _, _ in val_samples],
        "age_pred": metrics["y_pred"],
        "gender_pred": metrics["gender_pred"],
        "gender_prob": metrics["gender_prob"],
    })
    utk_df.to_csv(out_dir / "utk_predictions.csv", index=False)

    summary = {
        "tag": tag,
        "backbone": backbone_name,
        "crop_mode": crop_mode,
        "checkpoint": str(args.checkpoint),
        "epoch": ckpt.get("epoch"),
        "utk_eval": utk_desc,
        "params_m": params_m,
        "latency_ms": latency_ms,
        "device": str(device),
        **{k: metrics[k] for k in ("mae", "rmse", "within_5", "age_group_acc", "gender_acc")},
    }
    if sent_metrics is not None:
        emo_df = pd.DataFrame(sent_metrics["sent_prob"], columns=[f"p_{e}" for e in EMOTIONS])
        emo_df.insert(0, "pred", sent_metrics["sent_pred"])
        emo_df.insert(0, "label", sent_metrics["sent_true"])
        emo_df.insert(0, "path", [p for p, _ in aff_ds.samples])
        emo_df.to_csv(out_dir / "emotion_predictions.csv", index=False)
        summary.update({"affectnet_split": args.affectnet_split,
                        "sent_acc": sent_metrics["sent_acc"], "sent_f1": sent_metrics["sent_f1"]})
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"\nPrevisões e métricas guardadas em: {out_dir}")

    # uma linha por imagem (mesma ordem do CSV de teste): serve para o analyze_predictions.py
    pd.DataFrame({
        "name": [Path(s[0]).name for s in val_samples],
        "age_true": y_true,
        "age_pred": y_pred,
        "gender_true": metrics["gender_true"],
        "gender_prob": metrics["gender_prob"],
    }).to_csv(out_dir / f"predictions_{tag}.csv", index=False, float_format="%.4f")
    print(f"Previsões guardadas em: {out_dir / ('predictions_' + tag + '.csv')}")
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # 1. Dispersão Idade Real vs Prevista
    axes[0].scatter(y_true, y_pred, alpha=0.25, s=10)
    axes[0].plot([0, 100], [0, 100], "r--", linewidth=1.5, label="Ideal (y = x)")
    axes[0].set_title(f"Regressão Idade - {tag}\nMAE={metrics['mae']:.2f}a | RMSE={metrics['rmse']:.2f}a")
    axes[0].set_xlabel("Idade Real (anos)")
    axes[0].set_ylabel("Idade Prevista (anos)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # 2. Matriz de Confusão das 5 Faixas Etárias (derivadas da regressão)
    cm = np.zeros((len(AGE_GROUPS), len(AGE_GROUPS)), dtype=int)
    for t, p in zip(true_g, pred_g):
        cm[t, p] += 1

    im = axes[1].imshow(cm, cmap="Blues")
    axes[1].set_xticks(range(len(AGE_GROUPS)))
    axes[1].set_yticks(range(len(AGE_GROUPS)))
    axes[1].set_xticklabels(AGE_GROUPS)
    axes[1].set_yticklabels(AGE_GROUPS)
    axes[1].set_xlabel("Faixa Prevista (via Regressão)")
    axes[1].set_ylabel("Faixa Real")
    axes[1].set_title(f"Faixas Etárias ({metrics['age_group_acc']*100:.1f}% Acc)")
    for i in range(len(AGE_GROUPS)):
        for j in range(len(AGE_GROUPS)):
            axes[1].text(j, i, str(cm[i, j]), ha="center", va="center",
                         color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=9)
    fig.colorbar(im, ax=axes[1], fraction=0.046)

    plt.tight_layout()
    fig_path = out_dir / "age.png"
    plt.savefig(fig_path, dpi=200)
    plt.close(fig)
    print(f"Gráfico guardado em: {fig_path}")

    if sent_metrics is not None:
        emo_path = save_emotion_figure(sent_metrics["sent_true"], sent_metrics["sent_pred"], sent_metrics, tag, out_dir)
        print(f"Gráfico da emoção guardado em: {emo_path}")


if __name__ == "__main__":
    main()