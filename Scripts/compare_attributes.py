"""Compara vários modelos: tabelas (Markdown + LaTeX) e gráficos.

Lê, para cada tag:
    results/eval/<tag>/metrics.json, emotion_predictions.csv, utk_predictions.csv
        (criados pelo evaluate_attributes.py / baseline_insightface.py)
    results/<tag>_log.csv  (curvas de treino; opcional)

Só emoção (por omissão):
    python compare_attributes.py --tags resnet18_aligned_emo r18_ls01 mnv3_aligned \
                                 --labels "R18 sem LS" "R18 LS" MNv3

Gera em results/comparison/ (ou --out-dir):
    emotion_tables.md / .tex         resumo (acc, top-2, top-3, F1, ECE, params, latência),
                                     precisão/recall/F1 por emoção, principais confusões
    curves_emotion.png               F1 de validação por época | accuracy treino vs validação
    emotion_f1_by_class.png          F1 por emoção
    emotion_confusion_comparison.png matrizes de confusão lado a lado
    emotion7_tables.md / .tex        7 classes (sem Contempt): AffectNet teste vs. BTFER, com acc,
                                     balanced acc, P/R/F1 macro e F1 por emoção (evaluate_emotion7.py)
    emotion7_comparison.png          balanced acc intra vs. cross e F1 por emoção no BTFER

Com --tasks all junta também idade e género (tables.md/.tex, curves_age.png, age_by_group.png).
"""
import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_fscore_support

from lab_common import RESULTS
from model import AGE_GROUPS, EMOTIONS, age_to_group_idx

RACES = {0: "White", 1: "Black", 2: "Asian", 3: "Indian", 4: "Others"}
GENDERS = ["Masculino", "Feminino"]


# --------------------------------------------------------------------------- tabelas
class Table:
    """Tabela com colunas agrupadas (ex.: 'MAE' por cima de R18-al | MNv3)."""

    def __init__(self, title, index_cols, groups):
        self.title = title
        self.index_cols = index_cols      # ex.: ["Faixa", "n"]
        self.groups = groups              # ex.: [("MAE", ["R18-al", "MNv3"]), ("Viés", [...])]
        self.rows = []                    # listas de células (str ou float)
        self.fmt = {}                     # nome do grupo -> função de formatação

    def add(self, row):
        self.rows.append(row)

    def _cells(self, row, decimal):
        out = []
        col = len(self.index_cols)
        out += [str(c) for c in row[:col]]
        for gname, cols in self.groups:
            f = self.fmt.get(gname, lambda v: f"{v:.2f}")
            for v in row[col:col + len(cols)]:
                if v is None or (isinstance(v, float) and np.isnan(v)):
                    s = "–"
                else:
                    s = f(v) if not isinstance(v, str) else v
                out.append(s.replace(".", decimal) if decimal != "." else s)
            col += len(cols)
        return out

    def markdown(self):
        header = list(self.index_cols)
        for gname, cols in self.groups:
            header += [f"{gname} {c}".strip() for c in cols]
        lines = [f"### {self.title}", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
        lines += ["| " + " | ".join(self._cells(r, ".")) + " |" for r in self.rows]
        return "\n".join(lines) + "\n"

    def latex(self, decimal=","):
        n_idx = len(self.index_cols)
        n_cols = n_idx + sum(len(c) for _, c in self.groups)
        top, cmid, start = [""] * n_idx, [], n_idx + 1
        for gname, cols in self.groups:
            top.append(rf"\multicolumn{{{len(cols)}}}{{c}}{{{tex(gname)}}}" if gname else "")
            if not gname:
                top += [""] * (len(cols) - 1)
            else:
                cmid.append(rf"\cmidrule(lr){{{start}-{start + len(cols) - 1}}}")
            start += len(cols)
        sub = [tex(c) for c in list(self.index_cols) + [c for _, cols in self.groups for c in cols]]
        body = [" & ".join("$-$" + tex(c[1:]) if c.startswith("-") else tex(c)
                           for c in self._cells(r, decimal)) + r" \\" for r in self.rows]
        has_groups = any(g for g, _ in self.groups)
        lines = [r"\begin{table}[ht]", r"\centering", rf"\caption{{{tex(self.title)}}}",
                 rf"\begin{{tabular}}{{l{'r' * (n_cols - 1)}}}", r"\toprule"]
        if has_groups:
            lines += [" & ".join(top) + r" \\", " ".join(cmid)]
        lines += [" & ".join(sub) + r" \\", r"\midrule", *body, r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        return "\n".join(lines) + "\n"


def tex(s):
    """Escapa texto para LaTeX (o % sem escape comentaria o resto da linha)."""
    return (s.replace("%", r"\%").replace("≤", r"$\leq$").replace("−", "$-$")
             .replace("_", r"\_").replace("&", r"\&"))


def signed(v):
    return f"{v:+.2f}"


def pct(v):
    return f"{v * 100:.1f}"


# --------------------------------------------------------------------------- dados
def load_run(tag):
    d = RESULTS / "eval" / tag
    if not (d / "metrics.json").exists():
        raise SystemExit(f"Falta {d / 'metrics.json'}. Corre primeiro o evaluate_attributes.py para '{tag}'.")
    run = {"tag": tag, "metrics": json.load(open(d / "metrics.json", encoding="utf-8"))}
    utk = d / "utk_predictions.csv"
    run["utk"] = pd.read_csv(utk) if utk.exists() else None
    if run["utk"] is not None:
        run["utk"]["group"] = run["utk"].age.map(age_to_group_idx)
    emo = d / "emotion_predictions.csv"
    run["emo"] = pd.read_csv(emo) if emo.exists() else None
    log = RESULTS / f"{tag}_log.csv"
    run["log"] = pd.read_csv(log) if log.exists() else None
    # Avaliação a 7 classes (evaluate_emotion7.py): {"affectnet_test": {...}, "btfer_all_bbox_m0.0": {...}, ...}
    run["emo7"] = {m.parent.name: json.load(open(m, encoding="utf-8"))
                   for m in sorted((d / "emotion7").glob("*/metrics.json"))}
    return run


def check_same_test_set(runs, key, column, what):
    sets = [set(r[key][column]) for r in runs]
    if any(s != sets[0] for s in sets[1:]):
        print(f"AVISO: os modelos não foram avaliados exatamente nas mesmas imagens do {what}. "
              "A comparação pode não ser justa.")


# --------------------------------------------------------------------------- emoção
def prob_matrix(df):
    """Probabilidades por ordem de índice (as colunas p_* são gravadas por ordem; não
    se usam os nomes, para não depender da lista EMOTIONS da altura da avaliação)."""
    return df[[c for c in df.columns if c.startswith("p_")]].to_numpy()


def top_k_acc(df, k):
    probs = prob_matrix(df)
    topk = np.argsort(-probs, axis=1)[:, :k]
    return float(np.mean([lab in row for lab, row in zip(df.label.to_numpy(), topk)]))


def ece(df, n_bins=15):
    """Expected Calibration Error: diferença média entre a confiança (prob. máxima)
    e a accuracy real. Baixo = as probabilidades mostradas na aplicação são fiáveis."""
    probs = prob_matrix(df)
    conf, pred = probs.max(1), probs.argmax(1)
    hit = pred == df.label.to_numpy()
    bins = np.linspace(0, 1, n_bins + 1)
    total = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(conf[m].mean() - hit[m].mean())
    return float(total)


def confusion(df):
    n = len(EMOTIONS)
    cm = np.zeros((n, n), dtype=int)
    for t, p in zip(df.label, df.pred):
        cm[t, p] += 1
    return cm


def build_emotion_tables(runs, labels, top_confusions=5):
    tables = []
    has_probs = all(prob_matrix(r["emo"]).shape[1] == len(EMOTIONS) for r in runs)

    # 1. Resumo
    cols = ["Params (M)", "Latência (ms)", "Accuracy (%)"]
    if has_probs:
        cols += ["Top-2 (%)", "Top-3 (%)"]
    cols += ["F1-macro (%)"] + (["ECE (%)"] if has_probs else []) + ["Época"]
    t = Table("Emoção: resumo no AffectNet teste", ["Modelo"], [("", cols)])
    t.fmt[""] = lambda v: f"{v:.2f}" if isinstance(v, float) else str(v)
    for r, lab in zip(runs, labels):
        m, df = r["metrics"], r["emo"]
        row = [lab, m.get("params_m"), m.get("latency_ms"), float((df.label == df.pred).mean()) * 100]
        if has_probs:
            row += [top_k_acc(df, 2) * 100, top_k_acc(df, 3) * 100]
        f1 = precision_recall_fscore_support(df.label, df.pred, labels=list(range(len(EMOTIONS))),
                                             zero_division=0)[2].mean()
        row += [f1 * 100] + ([ece(df) * 100] if has_probs else []) + [m.get("epoch")]
        t.add(row)
    tables.append(t)

    # 2. Por classe: precisão, recall, F1
    t = Table("Emoção por classe (%), AffectNet teste", ["Emoção", "n"],
              [("Precisão", labels), ("Recall", labels), ("F1", labels)])
    t.fmt.update({"Precisão": pct, "Recall": pct, "F1": pct})
    prf = [precision_recall_fscore_support(r["emo"].label, r["emo"].pred, labels=list(range(len(EMOTIONS))),
                                           zero_division=0) for r in runs]
    base = runs[0]["emo"]
    for c, name in enumerate(EMOTIONS):
        t.add([name, int((base.label == c).sum())]
              + [p[0][c] for p in prf] + [p[1][c] for p in prf] + [p[2][c] for p in prf])
    t.add(["Média (macro)", len(base)]
          + [p[0].mean() for p in prf] + [p[1].mean() for p in prf] + [p[2].mean() for p in prf])
    tables.append(t)

    # 3. Principais confusões (real -> prevista, % das imagens da classe real)
    t = Table(f"Emoção: {top_confusions} principais confusões (real → prevista, % da classe real)",
              ["#"], [("", labels)])
    t.fmt[""] = str
    per_model = []
    for r in runs:
        cm = confusion(r["emo"])
        rate = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        np.fill_diagonal(rate, 0)
        order = np.dstack(np.unravel_index(np.argsort(-rate, axis=None), rate.shape))[0][:top_confusions]
        per_model.append([f"{EMOTIONS[i]} → {EMOTIONS[j]} ({rate[i, j] * 100:.1f}%)" for i, j in order])
    for k in range(top_confusions):
        t.add([str(k + 1)] + [pm[k] for pm in per_model])
    tables.append(t)
    return tables


def plot_emotion(runs, labels, out_dir):
    colors = [f"C{i}" for i in range(len(runs))]

    # Curvas de treino
    logged = [(r, lab, c) for r, lab, c in zip(runs, labels, colors)
              if r["log"] is not None and "val_sent_f1" in r["log"] and r["log"].val_sent_f1.notna().any()]
    if logged:
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
        for r, lab, c in logged:
            log = r["log"]
            axes[0].plot(log.epoch, log.val_sent_f1, color=c, label=lab)
            axes[1].plot(log.epoch, log.train_sent_acc, "--", color=c, label=f"{lab} – treino")
            axes[1].plot(log.epoch, log.val_sent_acc, "-", color=c, label=f"{lab} – validação")
        axes[0].set_title("F1-macro de emoção (validação) por época")
        axes[0].set_ylabel("F1-macro")
        axes[1].set_title("Accuracy de emoção: treino (tracejado) vs. validação")
        axes[1].set_ylabel("Accuracy")
        for ax in axes:
            ax.set_xlabel("Época")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(out_dir / "curves_emotion.png", dpi=200)
        plt.close(fig)
    else:
        print("Sem logs de treino com emoção: curves_emotion.png não gerado.")

    # F1 por classe
    fig, ax = plt.subplots(figsize=(10, 4.5))
    series = [precision_recall_fscore_support(r["emo"].label, r["emo"].pred, labels=list(range(len(EMOTIONS))),
                                              zero_division=0)[2] for r in runs]
    grouped_bars(ax, EMOTIONS, series, labels, "F1", "F1 por emoção (AffectNet teste)")
    ax.set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig(out_dir / "emotion_f1_by_class.png", dpi=200)
    plt.close(fig)

    # Matrizes de confusão lado a lado (normalizadas por linha)
    n = len(runs)
    fig, axes = plt.subplots(1, n, figsize=(5.2 * n, 5), squeeze=False, gridspec_kw={"wspace": 0.35})
    for k, (ax, r, lab) in enumerate(zip(axes[0], runs, labels)):
        cm = confusion(r["emo"])
        rate = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        im = ax.imshow(rate, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(len(EMOTIONS)))
        ax.set_yticks(range(len(EMOTIONS)))
        ax.set_xticklabels(EMOTIONS, rotation=45, ha="right", fontsize=8)
        ax.set_yticklabels(EMOTIONS, fontsize=8)
        ax.set_xlabel("Prevista")
        if k == 0:
            ax.set_ylabel("Real")
        ax.set_title(f"{lab} (acc {np.trace(cm) / cm.sum() * 100:.1f}%)")
        for i in range(len(EMOTIONS)):
            for j in range(len(EMOTIONS)):
                ax.text(j, i, f"{rate[i, j] * 100:.0f}", ha="center", va="center", fontsize=7,
                        color="white" if rate[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=axes[0].tolist(), fraction=0.02, label="% da classe real")
    plt.savefig(out_dir / "emotion_confusion_comparison.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# --------------------------------------------------------------------------- emoção, 7 classes
EMO7_SETS = [("affectnet_test", "AffectNet teste"), ("btfer_all", "BTFER")]


def emo7_metrics(run, key, variant):
    return run["emo7"].get(key + variant)


def build_emotion7_tables(runs, labels, variant=""):
    """Intra (AffectNet teste) vs. cross-dataset (BTFER), 7 classes, logit de Contempt retirado."""
    tables = []
    crop = f", recorte {variant.strip('_')}" if variant else ""
    metric_cols = ["Acc", "Bal. acc", "P macro", "R macro", "F1 macro"]
    keys = ["accuracy", "balanced_accuracy", "precision_macro", "recall_macro", "f1_macro"]

    t = Table(f"Expressão facial, 7 classes comuns (%{crop}): intra vs. cross-dataset", ["Modelo"],
              [(name, metric_cols) for _, name in EMO7_SETS] + [("", ["Δ Bal. acc (pp)", "ECE BTFER"])])
    for _, name in EMO7_SETS:
        t.fmt[name] = pct
    t.fmt[""] = lambda v: v if isinstance(v, str) else pct(v)
    for r, lab in zip(runs, labels):
        row = [lab]
        ms = [emo7_metrics(r, k, variant) for k, _ in EMO7_SETS]
        for m in ms:
            row += [m[k] if m else None for k in keys]
        a, b = ms
        row += [f"{(b['balanced_accuracy'] - a['balanced_accuracy']) * 100:+.1f}" if a and b else None,
                b["ece"] if b else None]
        t.add(row)
    tables.append(t)

    emotions = next(m["classes"] for r in runs for m in r["emo7"].values())
    for key, name in EMO7_SETS:
        t = Table(f"F1 por emoção (%), {name}, 7 classes{crop}", ["Emoção"], [("", labels)])
        t.fmt[""] = pct
        for e in emotions:
            t.add([e] + [(emo7_metrics(r, key, variant) or {}).get("per_class", {}).get(e, {}).get("f1")
                         for r in runs])
        tables.append(t)
    return tables


def plot_emotion7(runs, labels, out_dir, variant=""):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1, 1.6]})

    # Balanced accuracy intra vs. cross, por modelo
    x = np.arange(len(runs))
    width = 0.38
    for i, (key, name) in enumerate(EMO7_SETS):
        vals = [(emo7_metrics(r, key, variant) or {}).get("balanced_accuracy", np.nan) * 100 for r in runs]
        bars = axes[0].bar(x + (i - 0.5) * width, vals, width, label=name, color=f"C{i}")
        axes[0].bar_label(bars, fmt="%.1f", fontsize=7, padding=2)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=20, ha="right")
    axes[0].set_ylabel("Balanced accuracy (%)")
    axes[0].set_ylim(0, 100)
    axes[0].set_title("Intra (AffectNet) vs. cross-dataset (BTFER)")
    axes[0].grid(True, axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)

    # F1 por emoção no BTFER
    emotions = next(m["classes"] for r in runs for m in r["emo7"].values())
    series = [[(emo7_metrics(r, "btfer_all", variant) or {}).get("per_class", {}).get(e, {}).get("f1", np.nan)
               for e in emotions] for r in runs]
    grouped_bars(axes[1], emotions, series, labels, "F1", "F1 por emoção no BTFER")
    axes[1].set_ylim(0, 1)
    plt.tight_layout()
    plt.savefig(out_dir / f"emotion7_comparison{variant}.png", dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------- tabelas
def build_tables(runs, labels):
    """Tabelas de idade e género (só com --tasks all)."""
    tables = []

    # 1. Resumo
    t = Table("Idade e género: resumo no teste", ["Modelo"],
              [("", ["Params (M)", "Latência (ms)", "MAE", "RMSE", "Erro ≤5 anos (%)", "Acc faixa (%)",
                     "Acc género (%)"])])
    t.fmt[""] = lambda v: f"{v:.2f}"
    for r, lab in zip(runs, labels):
        m = r["metrics"]
        t.add([lab, m.get("params_m"), m.get("latency_ms"), m["mae"], m["rmse"],
               m["within_5"] * 100, m["age_group_acc"] * 100, m["gender_acc"] * 100])
    tables.append(t)

    # 2. Idade por faixa: MAE e viés (previsto - real)
    t = Table("MAE e viés (previsto − real, em anos) por faixa etária real, no teste", ["Faixa", "n"],
              [("MAE", labels), ("Viés", labels)])
    t.fmt["Viés"] = signed
    base = runs[0]["utk"]
    for g, name in enumerate(AGE_GROUPS):
        maes, biases = [], []
        for r in runs:
            sub = r["utk"][r["utk"].group == g]
            err = sub.age_pred - sub.age
            maes.append(float(err.abs().mean()) if len(sub) else None)
            biases.append(float(err.mean()) if len(sub) else None)
        t.add([name, int((base.group == g).sum())] + maes + biases)
    tables.append(t)

    # 3. Por raça: MAE e accuracy de género (viés demográfico)
    t = Table("MAE e accuracy de género (%) por raça, no teste", ["Raça", "n"],
              [("MAE", labels), ("Acc género", labels)])
    t.fmt["Acc género"] = pct
    for code, name in RACES.items():
        maes, accs = [], []
        for r in runs:
            sub = r["utk"][r["utk"].race == code]
            maes.append(float((sub.age_pred - sub.age).abs().mean()) if len(sub) else None)
            accs.append(float((sub.gender == sub.gender_pred).mean()) if len(sub) else None)
        t.add([name, int((base.race == code).sum())] + maes + accs)
    tables.append(t)

    # 4. Género por classe
    t = Table("Género por classe (%), no teste", ["Classe", "n"],
              [("Precisão", labels), ("Recall", labels), ("F1", labels)])
    t.fmt.update({"Precisão": pct, "Recall": pct, "F1": pct})
    prf = [precision_recall_fscore_support(r["utk"].gender, r["utk"].gender_pred, labels=[0, 1], zero_division=0)
           for r in runs]
    for c, name in enumerate(GENDERS):
        t.add([name, int((base.gender == c).sum())]
              + [p[0][c] for p in prf] + [p[1][c] for p in prf] + [p[2][c] for p in prf])
    tables.append(t)
    return tables


# --------------------------------------------------------------------------- gráficos
def plot_age_curves(runs, labels, out_dir):
    logged = [(r, lab, f"C{i}") for i, (r, lab) in enumerate(zip(runs, labels)) if r["log"] is not None]
    if not logged:
        print("Sem logs de treino: curvas não geradas.")
        return

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for r, lab, c in logged:
        log = r["log"]
        axes[0].plot(log.epoch, log.val_mae, color=c, label=lab)
        axes[1].plot(log.epoch, log.train_mae, "--", color=c, label=f"{lab} – treino")
        axes[1].plot(log.epoch, log.val_mae, "-", color=c, label=f"{lab} – validação")
    axes[0].set_title("MAE de validação por época")
    axes[1].set_title("MAE de treino (tracejado) vs. validação")
    for ax in axes:
        ax.set_xlabel("Época")
        ax.set_ylabel("MAE (anos)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "curves_age.png", dpi=200)
    plt.close(fig)


def grouped_bars(ax, categories, series, labels, ylabel, title):
    width = 0.8 / len(series)
    x = np.arange(len(categories))
    for i, (vals, lab) in enumerate(zip(series, labels)):
        ax.bar(x + (i - (len(series) - 1) / 2) * width, vals, width, label=lab, color=f"C{i}")
    ax.set_xticks(x)
    ax.set_xticklabels(categories, rotation=30 if len(categories) > 5 else 0, ha="right" if len(categories) > 5 else "center")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=8)


def plot_age_bars(runs, labels, out_dir):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    series = [[(r["utk"][r["utk"].group == g].age_pred - r["utk"][r["utk"].group == g].age).abs().mean()
               for g in range(len(AGE_GROUPS))] for r in runs]
    grouped_bars(ax, AGE_GROUPS, series, labels, "MAE (anos)", "MAE por faixa etária real (teste)")
    plt.tight_layout()
    plt.savefig(out_dir / "age_by_group.png", dpi=200)
    plt.close(fig)


def write_tables(tables, out_dir, name):
    md = "\n".join(t.markdown() for t in tables)
    tex = "% Requer \\usepackage{booktabs}\n" + "\n".join(t.latex() for t in tables)
    (out_dir / f"{name}.md").write_text(md, encoding="utf-8")
    (out_dir / f"{name}.tex").write_text(tex, encoding="utf-8")
    print(md)


def main():
    p = argparse.ArgumentParser(description="Comparação de modelos (tabelas + gráficos)")
    p.add_argument("--tags", nargs="+", required=True, help="Tags das experiências (results/eval/<tag>)")
    p.add_argument("--labels", nargs="+", default=None, help="Nomes curtos para as tabelas (mesma ordem)")
    p.add_argument("--tasks", choices=["emotion", "all"], default="emotion",
                   help="emotion = só emoção (por omissão); all = também idade e género")
    p.add_argument("--emo7-crop", default="",
                   help="variante da avaliação a 7 classes (ex.: bbox_m0.0); vazio = imagem original")
    p.add_argument("--out-dir", default=str(RESULTS / "comparison"))
    args = p.parse_args()

    import sys
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # consola do Windows (cp1252)

    labels = args.labels or args.tags
    if len(labels) != len(args.tags):
        raise SystemExit("--labels tem de ter o mesmo número de elementos que --tags")

    from pathlib import Path
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = [load_run(t) for t in args.tags]

    # ---- Emoção (só os modelos com a cabeça de emoção avaliada)
    emo = [(r, lab) for r, lab in zip(runs, labels) if r["emo"] is not None]
    skipped = [lab for r, lab in zip(runs, labels) if r["emo"] is None]
    if skipped:
        print(f"Sem avaliação de emoção (ignorados na parte de emoção): {', '.join(skipped)}")
    if emo:
        emo_runs, emo_labels = [r for r, _ in emo], [lab for _, lab in emo]
        check_same_test_set(emo_runs, "emo", "path", "AffectNet")
        write_tables(build_emotion_tables(emo_runs, emo_labels), out_dir, "emotion_tables")
        plot_emotion(emo_runs, emo_labels, out_dir)
    elif args.tasks == "emotion":
        raise SystemExit("Nenhum dos modelos tem emotion_predictions.csv (corre o evaluate_attributes.py).")

    # ---- Emoção a 7 classes: AffectNet teste vs. BTFER (evaluate_emotion7.py)
    variant = f"_{args.emo7_crop}" if args.emo7_crop else ""
    has7 = [any(emo7_metrics(r, k, variant) for k, _ in EMO7_SETS) for r in runs]
    e7 = [(r, lab) for r, lab, ok in zip(runs, labels, has7) if ok]
    missing = [lab for lab, ok in zip(labels, has7) if not ok]
    if missing:
        print(f"Sem avaliação a 7 classes{variant} (corre o evaluate_emotion7.py): {', '.join(missing)}")
    if e7:
        e7_runs, e7_labels = [r for r, _ in e7], [lab for _, lab in e7]
        write_tables(build_emotion7_tables(e7_runs, e7_labels, variant), out_dir, f"emotion7_tables{variant}")
        plot_emotion7(e7_runs, e7_labels, out_dir, variant)

    # ---- Idade e género
    if args.tasks == "all":
        ag = [(r, lab) for r, lab in zip(runs, labels) if r["utk"] is not None]
        ag_runs, ag_labels = [r for r, _ in ag], [lab for _, lab in ag]
        check_same_test_set(ag_runs, "utk", "name", "UTKFace")
        write_tables(build_tables(ag_runs, ag_labels), out_dir, "tables")
        plot_age_curves(ag_runs, ag_labels, out_dir)
        plot_age_bars(ag_runs, ag_labels, out_dir)

    print(f"Tabelas e gráficos guardados em: {out_dir}")


if __name__ == "__main__":
    main()
