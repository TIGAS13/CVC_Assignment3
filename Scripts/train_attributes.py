"""Treino multi-tarefa: idade (regressão) + género (UTKFace) + emoção (AffectNet).

Cada passo de treino junta um batch do UTKFace e um do AffectNet num único
forward. As losses de idade/género usam só a parte UTKFace do batch e a loss
de emoção só a parte AffectNet.

    python train_attributes.py --data-dir ../data/UTKFace_crops/aligned_s128_z0.7
    python train_attributes.py --data-dir ... --w-sentiment 0     # só idade + género
"""
import os
import csv
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import f1_score

from model import MultiTaskFaceAttributes, AGE_GROUPS, EMOTIONS, age_to_group_idx


class FaceAttributesDataset(Dataset):
    def __init__(self, samples, transform=None):
        """
        samples: lista de tuplos (img_path, age_float, gender_int)
        """
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, age, gender = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return (
            img,
            torch.tensor(age, dtype=torch.float32),
            torch.tensor(gender, dtype=torch.float32),
        )


def load_samples(data_dir: str, csv_path: str = None):
    samples = []
    data_dir = Path(data_dir)

    if csv_path and os.path.isfile(csv_path):
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for row in reader:
                rel_path = row.get("image_path") or row.get("filename") or row.get("file")
                full_path = data_dir / rel_path if not os.path.isabs(rel_path) else Path(rel_path)
                if full_path.exists():
                    age = float(row["age"])
                    gender = int(float(row["gender"]))
                    samples.append((str(full_path), age, gender))
    else:
        # Fallback: formato UTKFace (ex.: 25_0_1_20170116.jpg -> age=25, gender=0)
        for ext in ("*.jpg", "*.jpeg", "*.png"):
            for p in sorted(data_dir.rglob(ext)):  # sorted: ordem igual em qualquer máquina
                parts = p.stem.split("_")
                if len(parts) >= 2 and parts[0].isdigit() and parts[1] in ("0", "1"):
                    samples.append((str(p), float(parts[0]), int(parts[1])))

    if not samples:
        raise RuntimeError(f"Nenhuma imagem encontrada em {data_dir} (csv={csv_path}).")
    return samples


def load_manifest_samples(data_dir, split):
    """Amostras de um split (train/val/test) do manifesto criado pelo prepare_utkface.py.

    Usa o MESMO split que o baseline_insightface.py, por isso os resultados no
    'test' são comparáveis. Os recortes têm o mesmo nome que a imagem original.
    """
    from lab_common import load_manifest

    df = load_manifest()
    df = df[(df.det_ok == 1) & (df.split == split)]
    data_dir = Path(data_dir)
    samples, missing = [], 0
    for row in df.itertuples(index=False):
        path = data_dir / row.name
        if path.exists():
            samples.append((str(path), float(row.age), int(row.gender)))
        else:
            missing += 1
    if missing:
        print(f"AVISO: {missing} recortes do split '{split}' não existem em {data_dir}")
    if not samples:
        raise RuntimeError(f"Nenhum recorte do split '{split}' encontrado em {data_dir}")
    return samples


def evaluate(model, loader, criterion_age, criterion_gender, device, w_age, w_gender):
    """Avaliação de idade + género (UTKFace). A saída de emoção é ignorada."""
    model.eval()
    total_loss = 0.0
    all_age_true, all_age_pred = [], []
    all_gender_true, all_gender_pred, all_gender_prob = [], [], []

    with torch.no_grad():
        for imgs, ages, genders in loader:
            imgs = imgs.to(device)
            ages = ages.to(device)
            genders = genders.to(device)

            age_pred, gender_logit, _ = model(imgs)
            loss_age = criterion_age(age_pred, ages)
            loss_gender = criterion_gender(gender_logit, genders)
            loss = w_age * loss_age + w_gender * loss_gender

            total_loss += loss.item() * imgs.size(0)
            all_age_true.extend(ages.cpu().numpy().tolist())
            all_age_pred.extend(age_pred.cpu().numpy().tolist())

            gender_prob = torch.sigmoid(gender_logit)  # P(feminino), convenção UTKFace 1 = feminino
            all_gender_true.extend(genders.long().cpu().numpy().tolist())
            all_gender_pred.extend((gender_prob >= 0.5).long().cpu().numpy().tolist())
            all_gender_prob.extend(gender_prob.cpu().numpy().tolist())

    n = len(all_age_true)
    y_true = np.array(all_age_true)
    y_pred = np.array(all_age_pred)

    # Métricas de Regressão
    mae = float(np.mean(np.abs(y_true - y_pred)))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))

    # Classificação derivada da Regressão (discretização nas 5 faixas etárias)
    true_groups = np.array([age_to_group_idx(a) for a in y_true])
    pred_groups = np.array([age_to_group_idx(a) for a in y_pred])
    age_group_acc = float(np.mean(true_groups == pred_groups))

    # Métrica de Classificação de Género (mesma backbone)
    gender_acc = float(np.mean(np.array(all_gender_true) == np.array(all_gender_pred)))

    return {
        "loss": total_loss / n,
        "mae": mae,
        "rmse": rmse,
        "age_group_acc": age_group_acc,
        "gender_acc": gender_acc,
        "within_5": float(np.mean(np.abs(y_true - y_pred) <= 5)),
        "y_true": y_true,
        "y_pred": y_pred,
        "gender_true": np.array(all_gender_true),
        "gender_pred": np.array(all_gender_pred),
        "gender_prob": np.array(all_gender_prob),
    }


def evaluate_sentiment(model, loader, criterion_sentiment, device):
    """Avaliação de emoção (AffectNet): loss, accuracy e F1-macro.

    O F1-macro dá o mesmo peso a todas as classes, por isso não é inflacionado
    pelas classes frequentes (Happy, Neutral) como a accuracy.
    """
    model.eval()
    total_loss = 0.0
    y_true, y_pred, probs = [], [], []

    with torch.no_grad():
        for imgs, labels in loader:
            imgs, labels = imgs.to(device), labels.to(device)
            _, _, sentiment_logit = model(imgs)
            total_loss += criterion_sentiment(sentiment_logit, labels).item() * imgs.size(0)
            y_true.extend(labels.cpu().numpy().tolist())
            y_pred.extend(sentiment_logit.argmax(dim=1).cpu().numpy().tolist())
            probs.append(torch.softmax(sentiment_logit, dim=1).cpu().numpy())

    y_true, y_pred = np.array(y_true), np.array(y_pred)
    return {
        "sent_loss": total_loss / len(y_true),
        "sent_acc": float(np.mean(y_true == y_pred)),
        "sent_f1": float(f1_score(y_true, y_pred, average="macro", labels=list(range(len(EMOTIONS))), zero_division=0)),
        "sent_true": y_true,
        "sent_pred": y_pred,
        "sent_prob": np.concatenate(probs),  # (N, n_emoções), para top-k / calibração
    }


def infinite(loader):
    """Percorre um DataLoader indefinidamente (recomeça e volta a baralhar no fim)."""
    while True:
        for batch in loader:
            yield batch


def selection_score(metrics, select):
    """Valor a MAXIMIZAR para escolher o melhor checkpoint."""
    if select == "mae" or "sent_f1" not in metrics:
        return -metrics["mae"]
    if select == "sentiment_f1":
        return metrics["sent_f1"]
    # "score": 1 ano de MAE vale o mesmo que 0.1 de F1-macro de emoção
    return metrics["sent_f1"] - metrics["mae"] / 10.0


def main():
    parser = argparse.ArgumentParser(description="Treino Multi-Task (Idade + Género + Emoção)")
    parser.add_argument("--backbone", type=str, default="resnet18", choices=["resnet18", "mobilenet_v3_small"])
    parser.add_argument("--data-dir", type=str, required=True, help="Pasta com os recortes do UTKFace")
    parser.add_argument("--crop-mode", type=str, default=None, choices=["aligned", "bbox"],
                        help="Modo dos recortes (por omissão deduz-se do nome da --data-dir)")
    parser.add_argument("--split-source", type=str, default="manifest", choices=["manifest", "csv", "random"],
                        help="manifest = splits do prepare_utkface.py (recomendado); csv = --train-csv/--val-csv; "
                             "random = 80/20 aleatório (comportamento antigo)")
    parser.add_argument("--train-csv", type=str, default=None, help="CSV de treino (com --split-source csv)")
    parser.add_argument("--val-csv", type=str, default=None, help="CSV de validação (com --split-source csv)")
    parser.add_argument("--tag", type=str, default=None,
                        help="Nome da experiência (checkpoint e log). Por omissão: <backbone>_<modo>[_emo]")
    parser.add_argument("--affectnet-root", type=str, default=None, help="Pasta do AffectNetCustom")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=64, help="Batch de CADA dataset (o forward leva o dobro)")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--w-age", type=float, default=0.1, help="Peso da loss de regressão de idade")
    parser.add_argument("--w-gender", type=float, default=0.5, help="Peso da loss de género")
    parser.add_argument("--w-sentiment", type=float, default=1.0, help="Peso da loss de emoção (0 = sem AffectNet)")
    parser.add_argument("--sentiment-balance", type=str, default="weights", choices=["weights", "sampler", "none"],
                        help="Como compensar o desequilíbrio de classes do AffectNet")
    parser.add_argument("--label-smoothing", type=float, default=0.1,
                        help="Label smoothing da loss de emoção (reduz o excesso de confiança)")
    parser.add_argument("--select", type=str, default="score", choices=["score", "mae", "sentiment_f1"],
                        help="Critério do melhor checkpoint (score = F1_emoção - MAE/10)")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--checkpoint-out", type=str, default=None)
    parser.add_argument("--log-out", type=str, default=None)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    np.random.seed(42)

    use_sentiment = args.w_sentiment > 0
    crop_mode = args.crop_mode or ("bbox" if "bbox" in Path(args.data_dir).name else "aligned")

    # ------------------------------------------------------------------ UTKFace
    train_tf = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(brightness=0.15, contrast=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((args.img_size, args.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    if args.split_source == "manifest":
        train_samples = load_manifest_samples(args.data_dir, "train")
        val_samples = load_manifest_samples(args.data_dir, "val")
    elif args.split_source == "csv":
        if not (args.train_csv and args.val_csv):
            raise SystemExit("--split-source csv precisa de --train-csv e --val-csv")
        train_samples = load_samples(args.data_dir, args.train_csv)
        val_samples = load_samples(args.data_dir, args.val_csv)
    else:
        all_samples = load_samples(args.data_dir)
        rng = np.random.default_rng(42)
        indices = rng.permutation(len(all_samples))
        split = int(0.8 * len(all_samples))
        train_samples = [all_samples[i] for i in indices[:split]]
        val_samples = [all_samples[i] for i in indices[split:]]

    loader_kw = dict(batch_size=args.batch_size, num_workers=args.num_workers, pin_memory=device.type == "cuda")
    utk_train = DataLoader(FaceAttributesDataset(train_samples, train_tf), shuffle=True, drop_last=True, **loader_kw)
    utk_val = DataLoader(FaceAttributesDataset(val_samples, val_tf), shuffle=False, **loader_kw)
    print(f"UTKFace: {len(train_samples)} treino | {len(val_samples)} validação | recortes '{crop_mode}' | "
          f"split '{args.split_source}'")

    # ----------------------------------------------------------------- AffectNet
    criterion_sentiment = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    if use_sentiment:
        from affectnet_data import DEFAULT_ROOT, build_dataloaders, class_weights

        aff_root = args.affectnet_root or DEFAULT_ROOT
        aff_loaders = build_dataloaders(aff_root, img_size=args.img_size, batch_size=args.batch_size,
                                        num_workers=args.num_workers, balance=(args.sentiment_balance == "sampler"))
        aff_train, aff_val = aff_loaders["train"], aff_loaders["val"]
        if args.sentiment_balance == "weights":
            criterion_sentiment = nn.CrossEntropyLoss(weight=class_weights(aff_train.dataset.samples).to(device),
                                                      label_smoothing=args.label_smoothing)
        print(f"AffectNet: {len(aff_train.dataset)} treino | {len(aff_val.dataset)} validação | "
              f"balanceamento '{args.sentiment_balance}' | label smoothing {args.label_smoothing}")
        # Uma época = passar pelo maior dos dois datasets; o mais pequeno recomeça.
        steps_per_epoch = max(len(utk_train), len(aff_train))
        aff_iter = infinite(aff_train)
    else:
        steps_per_epoch = len(utk_train)
        print("Sem AffectNet (--w-sentiment 0): treino só de idade + género.")
    utk_iter = infinite(utk_train)

    # ------------------------------------------------------------- Modelo/treino
    model = MultiTaskFaceAttributes(backbone_name=args.backbone, pretrained=True).to(device)

    # SmoothL1Loss (Huber) é robusta a outliers na regressão de idade
    criterion_age = nn.SmoothL1Loss(beta=2.0)
    criterion_gender = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    tag = args.tag or (f"{args.backbone}_{crop_mode}" + ("_emo" if use_sentiment else ""))
    ckpt_path = Path(args.checkpoint_out or f"../checkpoints/{tag}.pt")
    if ckpt_path.exists() and not args.tag and not args.checkpoint_out:
        print(f"AVISO: {ckpt_path} já existe e vai ser substituído. Usa --tag para não perder experiências.")
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    last_path = ckpt_path.with_name(ckpt_path.stem + "_last.pt")
    log_path = Path(args.log_out or f"../results/{tag}_log.csv")
    log_path.parent.mkdir(parents=True, exist_ok=True)

    columns = ["epoch", "lr", "train_loss", "train_mae", "train_gender_acc", "train_sent_acc",
               "val_loss", "val_mae", "val_rmse", "val_age_group_acc", "val_gender_acc",
               "val_sent_loss", "val_sent_acc", "val_sent_f1"]
    best_score, best_epoch = -float("inf"), 0

    with open(log_path, "w", newline="", encoding="utf-8") as log_f:
        writer = csv.DictWriter(log_f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()

        for epoch in range(1, args.epochs + 1):
            model.train()
            tr_loss = 0.0
            tr_age_err, tr_g_hits, tr_s_hits = [], [], []

            for _ in range(steps_per_epoch):
                imgs_u, ages, genders = next(utk_iter)
                imgs_u, ages, genders = imgs_u.to(device), ages.to(device), genders.to(device)
                n_u = imgs_u.size(0)

                if use_sentiment:
                    imgs_a, labels = next(aff_iter)
                    imgs = torch.cat([imgs_u, imgs_a.to(device)])
                    labels = labels.to(device)
                else:
                    imgs = imgs_u

                optimizer.zero_grad()
                age_pred, gender_logit, sentiment_logit = model(imgs)
                # As primeiras n_u linhas são UTKFace, as restantes AffectNet
                age_pred, gender_logit = age_pred[:n_u], gender_logit[:n_u]
                loss = args.w_age * criterion_age(age_pred, ages) + args.w_gender * criterion_gender(gender_logit, genders)
                if use_sentiment:
                    sentiment_logit = sentiment_logit[n_u:]
                    loss = loss + args.w_sentiment * criterion_sentiment(sentiment_logit, labels)
                loss.backward()
                optimizer.step()

                tr_loss += loss.item()
                tr_age_err.extend((age_pred.detach() - ages).abs().cpu().tolist())
                tr_g_hits.extend(((gender_logit.detach() >= 0) == (genders >= 0.5)).cpu().tolist())
                if use_sentiment:
                    tr_s_hits.extend((sentiment_logit.detach().argmax(1) == labels).cpu().tolist())

            lr = optimizer.param_groups[0]["lr"]
            scheduler.step()

            metrics = {
                "epoch": epoch,
                "lr": lr,
                "train_loss": tr_loss / steps_per_epoch,
                "train_mae": float(np.mean(tr_age_err)),
                "train_gender_acc": float(np.mean(tr_g_hits)),
                "train_sent_acc": float(np.mean(tr_s_hits)) if tr_s_hits else "",
            }
            val = evaluate(model, utk_val, criterion_age, criterion_gender, device, args.w_age, args.w_gender)
            metrics.update({"val_loss": val["loss"], "val_mae": val["mae"], "val_rmse": val["rmse"],
                            "val_age_group_acc": val["age_group_acc"], "val_gender_acc": val["gender_acc"]})
            sel = {"mae": val["mae"]}
            if use_sentiment:
                sv = evaluate_sentiment(model, aff_val, criterion_sentiment, device)
                metrics.update({"val_sent_loss": sv["sent_loss"], "val_sent_acc": sv["sent_acc"],
                                "val_sent_f1": sv["sent_f1"]})
                sel["sent_f1"] = sv["sent_f1"]
            writer.writerow(metrics)
            log_f.flush()

            msg = (f"Epoch {epoch:02d}/{args.epochs:02d} | Val MAE: {val['mae']:.2f} anos | "
                   f"Group Acc: {val['age_group_acc']:.3f} | Gender Acc: {val['gender_acc']:.3f}")
            if use_sentiment:
                msg += f" | Emo Acc: {sv['sent_acc']:.3f} | Emo F1: {sv['sent_f1']:.3f}"

            ckpt = {
                "tag": tag,
                "args": vars(args),
                "backbone": args.backbone,
                "img_size": args.img_size,
                "crop_mode": crop_mode,
                "age_groups": AGE_GROUPS,
                "emotions": EMOTIONS,
                "trained_sentiment": use_sentiment,
                "epoch": epoch,
                "state_dict": model.state_dict(),
                **{k: v for k, v in metrics.items() if k.startswith("val_")},
            }
            torch.save(ckpt, last_path)
            score = selection_score(sel, args.select)
            if score > best_score:
                best_score, best_epoch = score, epoch
                torch.save(ckpt, ckpt_path)
                msg += "  *"
            print(msg)

    print(f"\nMelhor modelo (critério '{args.select}', época {best_epoch}) guardado em: {ckpt_path}")
    print(f"Última época guardada em: {last_path}")
    print(f"Log: {log_path}")


if __name__ == "__main__":
    main()
