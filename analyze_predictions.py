"""Analisa um CSV de previsões gerado pelo evaluate_attributes.py (não precisa de modelo nem GPU).

Calcula o que o enunciado pede para o género (precisão, recall, F1, matriz de confusão),
o erro de idade por grupo demográfico e a relação cobertura/precisão do género.

    python analyze_predictions.py --pred ../results/predictions_resnet18_aligned.csv

A raça vem do manifesto (utkface_manifest.csv), ligada pelo nome do ficheiro.
"""
import argparse

import numpy as np
import pandas as pd

RACES = {0: "White", 1: "Black", 2: "Asian", 3: "Indian", 4: "Others", -1: "(sem raça)"}
GENDERS = {0: "Masculino", 1: "Feminino"}  # convenção do UTKFace


def gender_report(g_true, g_pred):
    """Matriz de confusão 2x2 e precisão/recall/F1 por classe (classe 1 = feminino)."""
    cm = np.zeros((2, 2), dtype=int)
    for t, p in zip(g_true, g_pred):
        cm[t, p] += 1

    rows = []
    for c in (0, 1):
        tp = cm[c, c]
        precision = tp / cm[:, c].sum() if cm[:, c].sum() else 0.0
        recall = tp / cm[c, :].sum() if cm[c, :].sum() else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        rows.append({"classe": GENDERS[c], "n": int(cm[c, :].sum()),
                     "precisao": precision, "recall": recall, "f1": f1})
    macro_f1 = float(np.mean([r["f1"] for r in rows]))
    balanced_acc = float(np.mean([r["recall"] for r in rows]))
    return cm, rows, macro_f1, balanced_acc


def group_table(df, column, names):
    """Erro de idade e acerto de género por grupo (n pequeno => cuidado com as conclusões)."""
    out = []
    for key, name in names.items():
        part = df[df[column] == key]
        if len(part) == 0:
            continue
        err = part.age_pred - part.age_true
        out.append({
            "grupo": name,
            "n": len(part),
            "mae": float(err.abs().mean()),
            "vies": float(err.mean()),  # > 0 = sobrestima a idade
            "acc_genero": float((part.gender_hat == part.gender_true).mean()),
        })
    return out


def coverage_table(df, thresholds):
    """Se só mostrarmos o género quando a confiança >= limiar, que acerto e cobertura temos?"""
    conf = np.maximum(df.gender_prob, 1 - df.gender_prob)
    correct = df.gender_hat == df.gender_true
    out = []
    for t in thresholds:
        keep = conf >= t
        out.append({
            "limiar": t,
            "cobertura": float(keep.mean()),
            "acc": float(correct[keep].mean()) if keep.any() else float("nan"),
        })
    return out


def main():
    p = argparse.ArgumentParser(description="Análise de género, demografia e incerteza")
    p.add_argument("--pred", required=True, help="CSV de previsões (predictions_<modelo>.csv)")
    p.add_argument("--manifest", default="../data/utkface_manifest.csv")
    args = p.parse_args()

    df = pd.read_csv(args.pred)
    for col in ("name", "gender_true", "gender_prob"):
        if col not in df.columns:
            raise SystemExit(f"Falta a coluna '{col}': volta a correr o evaluate_attributes.py novo.")
    df["gender_true"] = df.gender_true.astype(int)
    df["gender_hat"] = (df.gender_prob >= 0.5).astype(int)

    manifest = pd.read_csv(args.manifest, usecols=["name", "race"])
    df = df.merge(manifest, on="name", how="left")
    df["race"] = df.race.fillna(-1).astype(int)
    print(f"Imagens: {len(df)} | sem raça no manifesto: {(df.race == -1).sum()}")

    # --- 1. Género por classe -------------------------------------------------
    cm, rows, macro_f1, bal_acc = gender_report(df.gender_true.values, df.gender_hat.values)
    print("\nMatriz de confusão do género (linhas = real, colunas = previsto):")
    print(f"{'':>10} {'prev M':>8} {'prev F':>8}")
    for c in (0, 1):
        print(f"{GENDERS[c]:>10} {cm[c, 0]:>8} {cm[c, 1]:>8}")
    print(f"\n{'classe':>10} {'n':>6} {'prec':>7} {'recall':>7} {'F1':>7}")
    for r in rows:
        print(f"{r['classe']:>10} {r['n']:>6} {r['precisao']:>7.3f} {r['recall']:>7.3f} {r['f1']:>7.3f}")
    print(f"Macro-F1 = {macro_f1:.3f} | acerto balanceado = {bal_acc:.3f}")

    # --- 2. Cobertura do intervalo de idade -----------------------------------
    err = (df.age_pred - df.age_true).abs()
    print("\nIntervalo de idade (previsto +- k anos) -> % de vezes que contém a idade real:")
    for k in (3, 5, 10):
        print(f"  +-{k:>2} anos: {(err <= k).mean() * 100:.1f}%")

    # --- 3. Grupos demográficos -----------------------------------------------
    header = f"{'grupo':>12} {'n':>6} {'MAE':>7} {'viés':>7} {'acc género':>11}"
    for titulo, col, names in (("Por género real", "gender_true", GENDERS), ("Por raça (rótulo UTKFace)", "race", RACES)):
        print(f"\n{titulo}:")
        print(header)
        for r in group_table(df, col, names):
            print(f"{r['grupo']:>12} {r['n']:>6} {r['mae']:>7.2f} {r['vies']:>+7.2f} {r['acc_genero'] * 100:>10.1f}%")

    print("\nAcerto de género por (raça, género real):")
    print(f"{'raça':>12} {'género':>10} {'n':>6} {'acc':>7}")
    for rk, rn in RACES.items():
        for gk, gn in GENDERS.items():
            part = df[(df.race == rk) & (df.gender_true == gk)]
            if len(part):
                print(f"{rn:>12} {gn:>10} {len(part):>6} {(part.gender_hat == part.gender_true).mean() * 100:>6.1f}%")

    # --- 4. Cobertura vs precisão do género -----------------------------------
    print("\nGénero só mostrado se a confiança >= limiar:")
    print(f"{'limiar':>8} {'cobertura':>10} {'acc':>7}")
    for r in coverage_table(df, [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]):
        print(f"{r['limiar']:>8.2f} {r['cobertura'] * 100:>9.1f}% {r['acc'] * 100:>6.1f}%")
    print("NOTA: escolhe o limiar com o CSV de VALIDAÇÃO e só depois reporta no de teste.")


if __name__ == "__main__":
    main()
