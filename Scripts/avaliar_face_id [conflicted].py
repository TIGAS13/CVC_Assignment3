"""Avaliação da identificação facial em galeria pequena (< 20 pessoas), com rejeição "Unknown".

    python avaliar_face_id.py
    python avaliar_face_id.py --fpir-alvo 0.05 --nomes

Pessoas inscritas: face-identification/<pessoa>/. As imagens de cada pessoa são divididas
(semente fixa) em inscrição (~40%), validação (~30%) e teste (~30%), com >= 1 em cada.
Template de cada pessoa = média normalizada dos embeddings ArcFace das imagens de inscrição.
Os genuínos (imagens de validação/teste dos inscritos) são comparados com a galeria completa.

Dois protocolos, que só diferem nos impostores (pessoas NÃO inscritas):
  A (principal) impostores REAIS, leave-one-person-out: cada pessoa do face-identification faz
                de desconhecida e as suas imagens de validação/teste são comparadas com a galeria
                das OUTRAS pessoas. É o caso da aplicação: um desconhecido filmado nas mesmas
                condições (mesmas câmaras, idades e contexto) que os inscritos.
  B             impostores do gt_db (Georgia Tech Face Database, 50 pessoas, outra câmara),
                divididos POR PESSOA entre validação e teste.

Em ambos, o limiar é calibrado SÓ nas imagens de validação (o menor limiar com FPIR <= --fpir-alvo)
e o teste é avaliado uma única vez com esse limiar. A galeria da aplicação (galeria.npz) é gravada
com o limiar do protocolo A.

Métricas:
  Rank-1         identidade certa no 1.º lugar, sem limiar (closed-set)
  DIR            detection & identification rate: identidade certa E similaridade >= limiar
  FNIR = 1 - DIR inscritos não reconhecidos (rejeitados como Unknown ou trocados)
  Troca          inscritos aceites com a identidade ERRADA
  FPIR           impostores aceites como alguém da galeria (falsa aceitação)
  Rejeição       impostores corretamente devolvidos como "Unknown" (= 1 - FPIR)

Gera em results/face_id/ (identidades anonimizadas como "Pessoa A..", exceto com --nomes):
  summary.md / .tex          comparação dos protocolos e limiares cruzados
  protocolo_A/, protocolo_B/ summary.md/.tex, metrics.json, probes.csv, scores_hist.png,
                             threshold_curve.png, confusion.png, enrol_count.png, conditions.png
  protocolo_A/ (robustez)    summary_robustez.md/.tex, robustez.json, degradacoes.csv, diversidade.csv,
                             degradacoes.png, degradacoes_exemplos.png

Robustez (protocolo A, limiar validado fixo, imagens de validação + teste dos inscritos):
  - degradações sintéticas, um fator de cada vez: resolução da cara (reduzir e voltar a ampliar),
    iluminação (gama), oclusão (retângulos pelos landmarks) e rotação no plano. Cada imagem degradada
    passa de novo por deteção + alinhamento + ArcFace; o mesmo embedding conta como genuíno (galeria
    completa) e como impostor (galeria sem a pessoa).
  - diversidade da inscrição: com o mesmo nº k de imagens, as k mais parecidas entre si vs. as k mais
    diferentes vs. k aleatórias.
"""
import argparse
import itertools
import json
import string
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from face_id import (PASTA_DADOS, PASTA_IMPOSTORES, carregar_pasta, detetar_caras, embedding_com_landmarks,
                     guardar_galeria)
from lab_common import RESULTS, read_image

UNKNOWN = "Unknown"
PROTOCOLOS = {
    "A": "impostores reais (leave-one-person-out no face-identification)",
    "B": "impostores do gt_db (outra base, outra câmara)",
}


# --------------------------------------------------------------------------- dados
def dividir_inscritos(dados, rng):
    """Marca cada imagem com 'inscricao', 'val' ou 'teste' (por pessoa)."""
    por_pessoa = {}
    for d in dados:
        por_pessoa.setdefault(d["pessoa"], []).append(d)
    for pessoa, lista in sorted(por_pessoa.items()):
        n = len(lista)
        if n < 3:
            raise SystemExit(f"{pessoa} tem só {n} imagens com cara (são precisas >= 3).")
        n_teste = max(1, int(0.3 * n))
        n_val = max(1, int(0.3 * n))
        for k, i in enumerate(rng.permutation(n)):
            lista[i]["split"] = "teste" if k < n_teste else ("val" if k < n_teste + n_val else "inscricao")


def dividir_por_pessoa(dados, rng):
    """Metade das PESSOAS para validação, a outra metade para teste (gt_db)."""
    pessoas = sorted({d["pessoa"] for d in dados})
    val = {pessoas[i] for i in rng.permutation(len(pessoas))[: len(pessoas) // 2]}
    for d in dados:
        d["split"] = "val" if d["pessoa"] in val else "teste"


def medidas(d):
    """Tamanho (px), rotação horizontal aproximada e brilho da cara.

    Rotação = desvio horizontal do nariz ao ponto médio dos olhos, a dividir pela LARGURA da
    caixa (~0 de frente, até ~0,5 de perfil). Dividir pela distância entre os olhos (como o
    rotacao_cabeca() do face_id) faz a medida explodir de perfil, quando os olhos quase se tocam.
    """
    x1, y1, x2, y2 = d["bbox"]
    kps = np.asarray(d["kps"])
    rot = abs(kps[2, 0] - (kps[0, 0] + kps[1, 0]) / 2) / max(x2 - x1, 1e-6)
    return {"tamanho": float(min(x2 - x1, y2 - y1)), "rotacao": float(rot), "brilho": float(d["brilho"])}


def templates_de(inscricao, rng=None, k=None):
    """{pessoa: template}. Com k, usa só k imagens de inscrição aleatórias por pessoa."""
    por_pessoa = {}
    for d in inscricao:
        por_pessoa.setdefault(d["pessoa"], []).append(d["emb"])
    out = {}
    for p, embs in sorted(por_pessoa.items()):
        embs = np.array(embs)
        if k is not None:
            embs = embs[rng.choice(len(embs), size=min(k, len(embs)), replace=False)]
        m = embs.mean(0)
        out[p] = m / np.linalg.norm(m)
    return out


# --------------------------------------------------------------------------- pontuação
def pontuar(genuinos, impostores, templates, lopo):
    """Uma linha por probe: melhor template, similaridade máxima e ao próprio template.

    lopo=True: cada impostor (pessoa do face-identification) é comparado com a galeria SEM ele.
    """
    pessoas = list(templates)
    T = np.array([templates[p] for p in pessoas])
    linhas = []
    for d in genuinos:
        s = T @ d["emb"]
        b = int(s.argmax())
        linhas.append({"verdadeira": d["pessoa"], "prevista_top1": pessoas[b], "sim_max": float(s[b]),
                       "sim_propria": float(s[pessoas.index(d["pessoa"])]), "origem": d["pessoa"],
                       "split": d["split"], **medidas(d)})
    for d in impostores:
        keep = [i for i, p in enumerate(pessoas) if not (lopo and p == d["pessoa"])]
        s = T[keep] @ d["emb"]
        b = int(s.argmax())
        linhas.append({"verdadeira": UNKNOWN, "prevista_top1": pessoas[keep[b]], "sim_max": float(s[b]),
                       "sim_propria": np.nan, "origem": d["pessoa"], "split": d["split"], **medidas(d)})
    return pd.DataFrame(linhas)


def metricas(df, limiar):
    gen, imp = df[df.verdadeira != UNKNOWN], df[df.verdadeira == UNKNOWN]
    certo = gen.prevista_top1 == gen.verdadeira
    aceite_g = gen.sim_max >= limiar
    aceite_i = imp.sim_max >= limiar
    return {
        "n_genuinos": int(len(gen)), "n_impostores": int(len(imp)),
        "rank1": float(certo.mean()),
        "dir": float((certo & aceite_g).mean()),
        "fnir": float(1 - (certo & aceite_g).mean()),
        "troca": float((~certo & aceite_g).mean()),
        "fpir": float(aceite_i.mean()),
        "rejeicao_unknown": float(1 - aceite_i.mean()),
    }


def calibrar(val, fpir_alvo):
    """Menor limiar com FPIR <= alvo nos impostores de validação."""
    imp = np.sort(val[val.verdadeira == UNKNOWN].sim_max.to_numpy())[::-1]
    k = int(np.floor(fpir_alvo * len(imp)))         # nº máximo de impostores aceites
    return float(imp[k] + 1e-6) if k < len(imp) else float(imp[-1])


def eer(df):
    grelha = np.linspace(0, 1, 1001)
    m = [metricas(df, t) for t in grelha]
    i = int(np.argmin([abs(x["fpir"] - x["fnir"]) for x in m]))
    return float(grelha[i]), float((m[i]["fpir"] + m[i]["fnir"]) / 2)


def prever(df, limiar):
    return np.where(df.sim_max >= limiar, df.prevista_top1, UNKNOWN)


# --------------------------------------------------------------------------- figuras
def fig_hist(val, teste, limiar, nome_imp, out):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    bins = np.linspace(-0.2, 1, 49)
    for ax, df, nome in [(axes[0], val, "Validação"), (axes[1], teste, "Teste")]:
        gen = df[df.verdadeira != UNKNOWN].sim_propria
        imp = df[df.verdadeira == UNKNOWN].sim_max
        ax.hist(imp, bins=bins, alpha=0.6, density=True, color="C3", label=f"{nome_imp}, máx. galeria (n={len(imp)})")
        ax.hist(gen, bins=bins, alpha=0.6, density=True, color="C0", label=f"Genuínos, próprio template (n={len(gen)})")
        ax.axvline(limiar, color="k", ls="--", label=f"Limiar = {limiar:.3f}")
        ax.set_title(nome)
        ax.set_xlabel("Similaridade do cosseno")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Densidade")
    plt.tight_layout()
    plt.savefig(out / "scores_hist.png", dpi=200)
    plt.close(fig)


def fig_curva(val, teste, limiar, out):
    grelha = np.linspace(0, 1, 201)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, df, nome in [(axes[0], val, "Validação"), (axes[1], teste, "Teste")]:
        m = [metricas(df, t) for t in grelha]
        ax.plot(grelha, [x["dir"] for x in m], label="DIR (inscritos reconhecidos)")
        ax.plot(grelha, [x["fpir"] for x in m], label="FPIR (impostores aceites)")
        ax.plot(grelha, [x["troca"] for x in m], label="Troca de identidade")
        ax.axvline(limiar, color="k", ls="--", lw=1, label=f"Limiar validado ({limiar:.3f})")
        ax.set_title(nome)
        ax.set_xlabel("Limiar de similaridade")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Taxa")
    axes[0].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out / "threshold_curve.png", dpi=200)
    plt.close(fig)


def fig_confusao(teste, limiar, rotulos, nome_imp, out):
    classes = rotulos + [UNKNOWN]
    pred = prever(teste, limiar)
    cm = pd.crosstab(pd.Categorical(teste.verdadeira, classes), pd.Categorical(pred, classes),
                     dropna=False).to_numpy()
    norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes)))
    ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right")
    ax.set_yticklabels(rotulos + [f"Unknown\n({nome_imp})"])
    ax.set_xlabel("Prevista")
    ax.set_ylabel("Real")
    ax.set_title(f"Identificação no teste (limiar {limiar:.3f})")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=11,
                    color="white" if norm[i, j] > 0.5 else "black")
    fig.colorbar(im, ax=ax, fraction=0.046, label="Proporção da classe real")
    plt.tight_layout()
    plt.savefig(out / "confusion.png", dpi=200)
    plt.close(fig)


def fig_condicoes(gen, limiar, out):
    certo = (gen.prevista_top1 == gen.verdadeira) & (gen.sim_max >= limiar)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for ax, col, xl in [(axes[0], "tamanho", "Tamanho da cara (px, lado menor da caixa)"),
                        (axes[1], "rotacao", "Rotação da cabeça (desvio do nariz / largura da caixa)"),
                        (axes[2], "brilho", "Brilho médio da cara (0-255)")]:
        ax.scatter(gen[col][certo], gen.sim_propria[certo], s=18, c="C0", label="Reconhecido")
        ax.scatter(gen[col][~certo], gen.sim_propria[~certo], s=30, c="C3", marker="x", label="Falhado")
        ax.axhline(limiar, color="k", ls="--", lw=1, label="Limiar")
        ax.set_xlabel(xl)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Similaridade ao próprio template")
    axes[0].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out / "conditions.png", dpi=200)
    plt.close(fig)


def fig_n_inscricao(tab, out):
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for c, nome in [("rank1", "Rank-1 (sem limiar)"), ("dir", "DIR (com limiar)"), ("fpir", "FPIR")]:
        ax.errorbar(tab.k, tab[f"{c}_media"], yerr=tab[f"{c}_dp"], marker="o", capsize=3, label=nome)
    ax.set_xlabel("Nº de imagens de inscrição por pessoa (máx.; limitado ao disponível)")
    ax.set_ylabel("Taxa no teste")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("Efeito do número de imagens de inscrição (limiar fixo)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out / "enrol_count.png", dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------- experiências
def efeito_n_inscricao(inscricao, gen_teste, imp_teste, lopo, limiar, rng, reps=30):
    k_max = max(pd.Series([d["pessoa"] for d in inscricao]).value_counts())
    linhas = []
    for k in range(1, k_max + 1):
        res = [metricas(pontuar(gen_teste, imp_teste, templates_de(inscricao, rng, k), lopo), limiar)
               for _ in range(reps)]
        linhas.append({"k": k,
                       **{f"{c}_media": float(np.mean([r[c] for r in res])) for c in ("rank1", "dir", "fpir")},
                       **{f"{c}_dp": float(np.std([r[c] for r in res])) for c in ("rank1", "dir", "fpir")}})
    return pd.DataFrame(linhas)


def tabela_condicoes(gen, limiar):
    gen = gen.copy()
    gen["ok"] = (gen.prevista_top1 == gen.verdadeira) & (gen.sim_max >= limiar)
    linhas = []
    for col, nome in [("tamanho", "Tamanho"), ("rotacao", "Rotação"), ("brilho", "Brilho")]:
        gen["bin"] = pd.qcut(gen[col], 3, labels=["baixo", "médio", "alto"])
        for b, g in gen.groupby("bin", observed=True):
            linhas.append({"fator": nome, "tercil": str(b), "intervalo": f"{g[col].min():.2f}–{g[col].max():.2f}",
                           "n": len(g), "sim_media": float(g.sim_propria.mean()), "dir": float(g.ok.mean())})
    return pd.DataFrame(linhas)


# --------------------------------------------------------------------------- robustez: degradações
def _resolucao(img, d, alvo):
    """Reduz a imagem até a cara ter `alvo` px de largura e volta a ampliá-la ao tamanho original:
    a cara ocupa o mesmo espaço, mas só tem o detalhe de uma cara a essa distância."""
    x1, _, x2, _ = d["bbox"]
    escala = alvo / max(x2 - x1, 1)
    if escala >= 1:
        return img
    h, w = img.shape[:2]
    peq = cv2.resize(img, (max(1, int(w * escala)), max(1, int(h * escala))), interpolation=cv2.INTER_AREA)
    return cv2.resize(peq, (w, h), interpolation=cv2.INTER_LINEAR)


def _gama(img, d, g):
    """g > 1 escurece, g < 1 clareia."""
    lut = np.clip(255.0 * (np.arange(256) / 255.0) ** g, 0, 255).astype(np.uint8)
    return cv2.LUT(img, lut)


def _oclusao(img, d, tipo):
    """Retângulo preto colocado pelos landmarks da imagem original."""
    if tipo == "nenhuma":
        return img
    x1, y1, x2, y2 = d["bbox"]
    k = np.asarray(d["kps"])          # olho esq, olho dir, nariz, boca esq, boca dir
    w = x2 - x1
    out = img.copy()
    if tipo == "olhos":               # tipo óculos escuros
        yc = (k[0, 1] + k[1, 1]) / 2
        r = (x1, yc - 0.15 * w, x2, yc + 0.12 * w)
    elif tipo == "boca":
        yc = (k[3, 1] + k[4, 1]) / 2
        r = (k[3, 0] - 0.12 * w, yc - 0.10 * w, k[4, 0] + 0.12 * w, yc + 0.12 * w)
    elif tipo == "máscara":           # do nariz para baixo
        r = (x1, k[2, 1] - 0.03 * w, x2, y2)
    elif tipo == "metade lateral":
        xc = k[2, 0]
        r = (x1 - 0.1 * w, y1, xc, y2)
    else:
        raise ValueError(tipo)
    a, b, c, e = [int(round(v)) for v in r]
    cv2.rectangle(out, (a, b), (c, e), (0, 0, 0), -1)
    return out


def _rotacao(img, d, ang):
    if ang == 0:
        return img
    x1, y1, x2, y2 = d["bbox"]
    M = cv2.getRotationMatrix2D(((x1 + x2) / 2, (y1 + y2) / 2), ang, 1.0)
    return cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), borderMode=cv2.BORDER_REPLICATE)


DEGRADACOES = [   # (fator, nome do nível, valor numérico para o eixo, função, parâmetro)
    *[("Resolução da cara", f"{a}px" if a else "original", a or 160, _resolucao, a or 10**6)
      for a in (None, 112, 64, 48, 32, 24, 16, 12)],
    *[("Iluminação (gama)", f"γ={g:g}", g, _gama, g) for g in (0.3, 0.5, 1.0, 2.0, 3.0, 4.0)],
    *[("Oclusão", t, i, _oclusao, t) for i, t in enumerate(["nenhuma", "boca", "olhos", "máscara", "metade lateral"])],
    *[("Rotação no plano", f"{a}°", a, _rotacao, a) for a in (0, 15, 30, 45, 60, 90)],
]


def embedding_degradado(img, d, fn, param):
    img2 = fn(img, d, param)
    caras = detetar_caras(img2)
    if not caras:
        return None, img2
    return embedding_com_landmarks(img2, caras[0].kps), img2


def robustez_degradacoes(probes_d, templates, limiar, out, exemplo_d=None):
    """Para cada degradação: deteção, similaridade ao próprio template, DIR e troca (genuínos, galeria
    completa) e FPIR (as mesmas imagens como impostoras, galeria SEM a pessoa: leave-one-person-out).

    exemplo_d: imagem usada SÓ para a figura de exemplos (do gt_db, base pública: as caras das pessoas
    inscritas não vão para results/, que está no git)."""
    pessoas = list(templates)
    T = np.array([templates[p] for p in pessoas])
    imagens = {d["caminho"]: read_image(d["caminho"]) for d in probes_d}
    linhas, exemplos = [], {}
    img_ex = read_image(exemplo_d["caminho"]) if exemplo_d is not None else None
    for fator, nivel, x, fn, param in DEGRADACOES:
        if img_ex is not None:
            exemplos[(fator, nivel)] = fn(img_ex, exemplo_d, param)
        det, sims, ok, troca, aceite_imp = [], [], [], [], []
        for d in probes_d:
            emb, img2 = embedding_degradado(imagens[d["caminho"]], d, fn, param)
            if emb is None:                                  # cara não detetada
                det.append(False); ok.append(False); troca.append(False); aceite_imp.append(False)
                continue
            s = T @ emb
            i_prop = pessoas.index(d["pessoa"])
            b = int(s.argmax())
            det.append(True)
            sims.append(float(s[i_prop]))
            ok.append(b == i_prop and s[b] >= limiar)
            troca.append(b != i_prop and s[b] >= limiar)
            s_imp = np.delete(s, i_prop)                     # galeria sem a pessoa
            aceite_imp.append(bool(s_imp.max() >= limiar))
        linhas.append({"fator": fator, "nivel": nivel, "x": x, "n": len(probes_d),
                       "detecao": float(np.mean(det)), "sim_media": float(np.mean(sims)) if sims else np.nan,
                       "dir": float(np.mean(ok)), "troca": float(np.mean(troca)), "fpir": float(np.mean(aceite_imp))})
        print(f"  {fator:<20} {nivel:<15} deteção {np.mean(det) * 100:5.1f}% | sim {linhas[-1]['sim_media']:.3f} | "
              f"DIR {np.mean(ok) * 100:5.1f}% | FPIR {np.mean(aceite_imp) * 100:5.1f}%")
    tab = pd.DataFrame(linhas)
    tab.to_csv(out / "degradacoes.csv", index=False)

    fatores = list(dict.fromkeys(tab.fator))
    fig, axes = plt.subplots(1, len(fatores), figsize=(4.6 * len(fatores), 4.2), sharey=True)
    for ax, f in zip(axes, fatores):
        g = tab[tab.fator == f]
        xs = np.arange(len(g)) if f in ("Oclusão", "Resolução da cara") else g.x.to_numpy()
        ax.plot(xs, g.dir, "o-", label="DIR (inscrito reconhecido)")
        ax.plot(xs, g.sim_media, "s-", label="Similaridade média ao próprio template")
        ax.plot(xs, g.fpir, "^-", label="FPIR (impostor aceite)")
        ax.plot(xs, g.detecao, "x--", color="gray", label="Taxa de deteção")
        ax.axhline(limiar, color="k", ls=":", lw=1, label=f"Limiar ({limiar:.3f})")
        if f in ("Oclusão", "Resolução da cara"):
            ax.set_xticks(xs)
            ax.set_xticklabels(g.nivel, rotation=30, ha="right")
        ax.set_title(f)
        ax.grid(alpha=0.3)
        ax.set_ylim(-0.02, 1.02)
    axes[0].set_ylabel("Taxa / similaridade")
    axes[0].legend(fontsize=7, loc="lower left")
    axes[1].set_xlabel("γ (> 1 escurece)")
    axes[3].set_xlabel("Ângulo (graus)")
    plt.tight_layout()
    plt.savefig(out / "degradacoes.png", dpi=200)
    plt.close(fig)

    if exemplos:   # uma imagem de exemplo por nível (recorte à volta da cara), para o relatório
        x1, y1, x2, y2 = exemplo_d["bbox"]
        lado = 1.6 * max(x2 - x1, y2 - y1)
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        fig, axes = plt.subplots(len(fatores), max(tab.groupby("fator").size()), figsize=(14, 2.4 * len(fatores)))
        for i, f in enumerate(fatores):
            g = tab[tab.fator == f]
            for j in range(axes.shape[1]):
                ax = axes[i, j]
                ax.axis("off")
                if j < len(g):
                    im = exemplos[(f, g.nivel.iloc[j])]
                    h, w = im.shape[:2]
                    a, b = int(max(0, cx - lado / 2)), int(max(0, cy - lado / 2))
                    crop = im[b:int(min(h, cy + lado / 2)), a:int(min(w, cx + lado / 2))]
                    ax.imshow(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                    ax.set_title(g.nivel.iloc[j], fontsize=8)
            axes[i, 0].text(-0.1, 0.5, f, transform=axes[i, 0].transAxes, ha="right", va="center", fontsize=9)
        plt.tight_layout()
        plt.savefig(out / "degradacoes_exemplos.png", dpi=120)
        plt.close(fig)
    return tab


# --------------------------------------------------------------------------- robustez: diversidade
def robustez_diversidade(inscricao, gen_teste, limiar, rng, out, ks=(2, 3), reps=30):
    """Com o mesmo nº k de imagens de inscrição por pessoa: as k mais PARECIDAS entre si (pouca
    diversidade), as k mais DIFERENTES (muita diversidade) e k aleatórias. Diversidade = 1 - média
    das similaridades entre os pares de imagens escolhidas."""
    por_pessoa = {}
    for d in inscricao:
        por_pessoa.setdefault(d["pessoa"], []).append(d)
    linhas = []
    for k in ks:
        for modo in ("pouca", "aleatória", "muita"):
            res, divs, rots = [], [], []
            for r in range(reps if modo == "aleatória" else 1):
                escolha = []
                for p, ds in sorted(por_pessoa.items()):
                    E = np.array([d["emb"] for d in ds])
                    if len(ds) <= k:
                        idx = list(range(len(ds)))
                    elif modo == "aleatória":
                        idx = list(rng.choice(len(ds), size=k, replace=False))
                    else:
                        combos = list(itertools.combinations(range(len(ds)), k))
                        media = [np.mean([E[i] @ E[j] for i, j in itertools.combinations(c, 2)]) for c in combos]
                        idx = list(combos[int(np.argmax(media) if modo == "pouca" else np.argmin(media))])
                    sel = [ds[i] for i in idx]
                    escolha += sel
                    if len(sel) > 1:
                        divs.append(1 - np.mean([a["emb"] @ b["emb"] for a, b in itertools.combinations(sel, 2)]))
                        rots.append(np.ptp([medidas(s)["rotacao"] for s in sel]))
                pr = pontuar(gen_teste, gen_teste, templates_de(escolha), lopo=True)
                m = metricas(pr, limiar)
                m["sim_propria"] = float(pr[pr.verdadeira != UNKNOWN].sim_propria.mean())
                res.append(m)
            linhas.append({"k": k, "diversidade": modo, "indice_diversidade": float(np.mean(divs)),
                           "amplitude_rotacao": float(np.mean(rots)),
                           **{c: float(np.mean([x[c] for x in res])) for c in ("rank1", "dir", "fpir", "sim_propria")}})
    tab = pd.DataFrame(linhas)
    tab.to_csv(out / "diversidade.csv", index=False)
    n_limitadas = [p for p, ds in por_pessoa.items() if len(ds) <= max(ks)]
    return tab, len(n_limitadas)


def correr_robustez(probes_d, inscricao, gen_teste, templates, limiar, exemplo_d, rng, out):
    from compare_attributes import Table, pct, write_tables

    print("\n######## Robustez (protocolo A, limiar fixo): degradações sintéticas")
    tab_d = robustez_degradacoes(probes_d, templates, limiar, out, exemplo_d)
    print("######## Robustez: diversidade das imagens de inscrição")
    tab_v, n_lim = robustez_diversidade(inscricao, gen_teste, limiar, rng, out)

    t1 = Table(f"Robustez a degradações sintéticas (protocolo A, limiar {limiar:.3f}; {len(probes_d)} imagens de "
               "validação + teste; sem deteção = não reconhecido / impostor rejeitado)",
               ["Fator", "Nível"], [("", ["Deteção (%)", "Sim. média", "DIR (%)", "Troca (%)", "FPIR (%)"])])
    t1.fmt[""] = lambda v: v if isinstance(v, str) else f"{v:.3f}"
    for r in tab_d.itertuples():
        t1.add([r.fator, r.nivel, pct(r.detecao), r.sim_media, pct(r.dir), pct(r.troca), pct(r.fpir)])

    t2 = Table(f"Diversidade das imagens de inscrição, com o mesmo nº k por pessoa (teste, protocolo A; "
               f"{n_lim} pessoa(s) com ≤ {tab_v.k.max()} imagens de inscrição usam sempre todas)",
               ["k", "Diversidade"], [("", ["Índice div.", "Amplitude rotação", "Sim. própria", "DIR (%)",
                                            "FPIR (%)"])])
    t2.fmt[""] = lambda v: v if isinstance(v, str) else f"{v:.3f}"
    for r in tab_v.itertuples():
        t2.add([r.k, r.diversidade, r.indice_diversidade, r.amplitude_rotacao, r.sim_propria, pct(r.dir), pct(r.fpir)])
    write_tables([t1, t2], out, "summary_robustez")
    with open(out / "robustez.json", "w", encoding="utf-8") as f:
        json.dump({"limiar": limiar, "n_imagens": len(probes_d),
                   "degradacoes": tab_d.to_dict(orient="records"), "diversidade": tab_v.to_dict(orient="records")},
                  f, indent=2, ensure_ascii=False)


# --------------------------------------------------------------------------- protocolo
def correr_protocolo(nome, probes, inscricao, gen_teste_d, imp_teste_d, lopo, anon, rotulos, args, rng, out):
    from compare_attributes import Table, pct, write_tables

    out.mkdir(parents=True, exist_ok=True)
    nome_imp = "reais (LOPO)" if lopo else "gt_db"
    val, teste = probes[probes.split == "val"], probes[probes.split == "teste"]
    limiar = calibrar(val, args.fpir_alvo)
    t_eer, v_eer = eer(val)
    m_val, m_teste = metricas(val, limiar), metricas(teste, limiar)
    tab_k = efeito_n_inscricao(inscricao, gen_teste_d, imp_teste_d, lopo, limiar, rng)

    # a partir daqui tudo anonimizado
    pa = probes.copy()
    for col in ("verdadeira", "prevista_top1", "origem"):
        pa[col] = pa[col].map(lambda x: anon.get(x, x))
    val_a, teste_a = pa[pa.split == "val"], pa[pa.split == "teste"]
    gen_nao_insc = pa[pa.verdadeira != UNKNOWN]

    fig_hist(val_a, teste_a, limiar, f"Impostores {nome_imp}", out)
    fig_curva(val_a, teste_a, limiar, out)
    fig_confusao(teste_a, limiar, rotulos, nome_imp, out)
    fig_condicoes(gen_nao_insc, limiar, out)
    fig_n_inscricao(tab_k, out)

    titulo = f"Protocolo {nome}: {PROTOCOLOS[nome]}"
    t1 = Table(f"{titulo}. Limiar validado {limiar:.3f} (FPIR ≤ {args.fpir_alvo * 100:g}% na validação); "
               f"valores em %", ["Partição", "Genuínos", "Impostores"],
               [("", ["Rank-1", "DIR", "FNIR", "Troca", "FPIR", "Rejeição Unknown"])])
    t1.fmt[""] = pct
    for nm, m in [("Validação", m_val), ("Teste", m_teste)]:
        t1.add([nm, m["n_genuinos"], m["n_impostores"], m["rank1"], m["dir"], m["fnir"], m["troca"],
                m["fpir"], m["rejeicao_unknown"]])

    t2 = Table(f"Protocolo {nome}: sensibilidade ao limiar, no teste (%)", ["Limiar"],
               [("", ["DIR", "Troca", "FPIR"])])
    t2.fmt[""] = pct
    for dlt in (-0.10, -0.05, 0.0, 0.05, 0.10):
        t = limiar + dlt
        m = metricas(teste, t)
        t2.add([f"{t:.3f}" + (" (validado)" if dlt == 0 else ""), m["dir"], m["troca"], m["fpir"]])

    t3 = Table(f"Protocolo {nome}: genuínos por identidade, no teste (%)", ["Identidade", "n"],
               [("", ["Rank-1", "DIR"])])
    t3.fmt[""] = pct
    for r in rotulos:
        g = teste_a[teste_a.verdadeira == r]
        t3.add([r, len(g), float((g.prevista_top1 == r).mean()),
                float(((g.prevista_top1 == r) & (g.sim_max >= limiar)).mean())])
    tabelas = [t1, t2, t3]

    if lopo:
        t4 = Table(f"Protocolo {nome}: cada pessoa como desconhecida (galeria sem ela), validação + teste",
                   ["Desconhecida", "n"], [("", ["Sim. máx. média", "Sim. máx.", "Aceite como (mais frequente)",
                                                 "FPIR (%)"])])
        t4.fmt[""] = lambda v: v if isinstance(v, str) else f"{v:.3f}"
        imp = pa[pa.verdadeira == UNKNOWN]
        for r in rotulos:
            g = imp[imp.origem == r]
            if len(g):
                t4.add([r, len(g), float(g.sim_max.mean()), float(g.sim_max.max()),
                        g.prevista_top1.mode().iloc[0], f"{(g.sim_max >= limiar).mean() * 100:.1f}"])
        tabelas.append(t4)

    tc = tabela_condicoes(gen_nao_insc, limiar)
    t5 = Table(f"Protocolo {nome}: efeito das condições (tercis; genuínos de validação + teste)",
               ["Fator", "Tercil", "Intervalo", "n"], [("", ["Similaridade média", "DIR (%)"])])
    t5.fmt[""] = lambda v: v if isinstance(v, str) else f"{v:.3f}"
    for r in tc.itertuples():
        t5.add([r.fator, r.tercil, r.intervalo, r.n, r.sim_media, f"{r.dir * 100:.1f}"])
    tabelas.append(t5)

    t6 = Table(f"Protocolo {nome}: efeito do número de imagens de inscrição (teste, média de 30 sorteios; %)",
               ["k"], [("", ["Rank-1", "DIR", "FPIR"])])
    t6.fmt[""] = pct
    for r in tab_k.itertuples():
        t6.add([r.k, r.rank1_media, r.dir_media, r.fpir_media])
    tabelas.append(t6)

    print(f"\n######## Protocolo {nome}: {PROTOCOLOS[nome]}")
    write_tables(tabelas, out, "summary")
    pa.to_csv(out / "probes.csv", index=False)
    tab_k.to_csv(out / "enrol_count.csv", index=False)
    resumo = {"protocolo": nome, "descricao": PROTOCOLOS[nome], "limiar": limiar,
              "criterio": f"FPIR <= {args.fpir_alvo} nos impostores de validação", "seed": args.seed,
              "eer_val": {"limiar": t_eer, "eer": v_eer}, "validacao": m_val, "teste": m_teste}
    with open(out / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(resumo, f, indent=2, ensure_ascii=False)
    return limiar, m_teste


# --------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description="Avaliação da identificação facial (galeria < 20 pessoas)")
    p.add_argument("--fpir-alvo", type=float, default=0.01, help="FPIR máximo na validação para escolher o limiar")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--nomes", action="store_true", help="mostrar os nomes reais nos resultados (por omissão anonimiza)")
    p.add_argument("--out-dir", default=str(RESULTS / "face_id"))
    p.add_argument("--sem-robustez", action="store_true", help="não correr as degradações nem a diversidade")
    args = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    out = Path(args.out_dir)
    rng = np.random.default_rng(args.seed)

    print("Embeddings das pessoas inscritas (face-identification)...")
    inscritos = [d for d in carregar_pasta(PASTA_DADOS) if d["inscrito"]]
    print("Embeddings do gt_db...")
    gtdb = carregar_pasta(PASTA_IMPOSTORES)
    dividir_inscritos(inscritos, rng)
    dividir_por_pessoa(gtdb, rng)

    inscricao = [d for d in inscritos if d["split"] == "inscricao"]
    templates = templates_de(inscricao)
    pessoas = list(templates)
    anon = {p_: (p_ if args.nomes else f"Pessoa {string.ascii_uppercase[i]}") for i, p_ in enumerate(pessoas)}
    rotulos = [anon[p_] for p_ in pessoas]

    genuinos = [d for d in inscritos if d["split"] in ("val", "teste")]
    imp_reais = genuinos                          # as mesmas imagens, cada uma contra a galeria SEM a sua pessoa
    gen_teste = [d for d in genuinos if d["split"] == "teste"]

    probes_A = pontuar(genuinos, imp_reais, templates, lopo=True)
    probes_B = pontuar(genuinos, gtdb, templates, lopo=False)

    lim_A, m_A = correr_protocolo("A", probes_A, inscricao, gen_teste, gen_teste, True, anon, rotulos, args, rng,
                                  out / "protocolo_A")
    lim_B, m_B = correr_protocolo("B", probes_B, inscricao, gen_teste,
                                  [d for d in gtdb if d["split"] == "teste"], False, anon, rotulos, args, rng,
                                  out / "protocolo_B")

    # Limiares cruzados: o limiar de cada protocolo aplicado aos impostores de teste do outro
    from compare_attributes import Table, pct, write_tables
    t = Table("Limiares cruzados: DIR e FPIR no teste (%) com o limiar calibrado em cada protocolo",
              ["Limiar calibrado em", "Limiar"],
              [("", ["DIR", "FPIR impostores reais (A)", "FPIR impostores gt_db (B)"])])
    t.fmt[""] = pct
    te_A, te_B = probes_A[probes_A.split == "teste"], probes_B[probes_B.split == "teste"]
    for nome, lim in [("A (impostores reais)", lim_A), ("B (impostores gt_db)", lim_B)]:
        t.add([nome, f"{lim:.3f}", metricas(te_A, lim)["dir"], metricas(te_A, lim)["fpir"], metricas(te_B, lim)["fpir"]])
    print("\n######## Comparação dos protocolos")
    write_tables([t], out, "summary")

    if not args.sem_robustez:
        exemplo_d = max(gtdb, key=lambda d: d["bbox"][2] - d["bbox"][0])   # cara grande do gt_db (pública)
        correr_robustez(genuinos, inscricao, gen_teste, templates, lim_A, exemplo_d, rng, out / "protocolo_A")

    guardar_galeria((pessoas, np.array([templates[p_] for p_ in pessoas])), lim_A)
    print(f"Galeria da aplicação: {len(pessoas)} pessoas, limiar {lim_A:.3f} (protocolo A) -> {PASTA_DADOS}")
    print(f"Resultados em {out}")


if __name__ == "__main__":
    main()
