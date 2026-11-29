# Identificação facial com galeria pequena (< 20 pessoas)
# Funções base: deteção + alinhamento + embedding ArcFace, galeria e identificação.
#
# Reaproveita o código do projeto:
#   detectors.py  -> build_detector("retinaface" | "scrfd"): caixas, scores e 5 landmarks
#   alignment.py  -> align_face(): alinhamento pelos 5 landmarks para o template do ArcFace
#   lab_common.py -> onnx_providers(), read_image()
# Do insightface só se usa o reconhecedor ArcFace (w600k_r50.onnx do pack buffalo_l).
#
# Estrutura da pasta face-identification/:
#   joao/      *.jpg   -> pessoa inscrita (nome da pasta = classe)
#   maria/     *.jpg
#   _pessoaX/  *.jpg   -> pastas começadas por "_" = pessoas NÃO inscritas
#                         (opcional; só servem para testar a resposta "Unknown")
import os
import pickle
from types import SimpleNamespace

import cv2
import numpy as np

from alignment import align_face
from detectors import build_detector
from lab_common import ROOT, onnx_providers, read_image

PASTA_DADOS = str(ROOT / "face-identification")   # na raiz do projeto (fora do git)
PASTA_IMPOSTORES = str(ROOT / "gt_db")            # Georgia Tech Face DB: pessoas NÃO inscritas
FICHEIRO_GALERIA = os.path.join(PASTA_DADOS, "galeria.npz")
FICHEIRO_CACHE = "cache_embeddings.pkl"
EXTENSOES = (".jpg", ".jpeg", ".png", ".bmp", ".ppm")

DETETOR = "scrfd"          # o mesmo da webcam ("retinaface" exige o repositório retinaface-pytorch na raiz)
DET_SIZE = 640             # aumentar (ex. 1024) se houver caras pequenas por detetar
LIMIAR_DETECAO = 0.5       # confiança mínima de uma deteção (o 0.02 do WIDER é só para AP)

# O ArcFace foi treinado com caras alinhadas ao template original, a 112x112 e SEM zoom.
# Não usar aqui o zoom=0.7 do modelo de idade/género.
TAMANHO_ALINHADO = 112
ZOOM = 1.0

_detetor = None    # carregados UMA vez e reutilizados
_arcface = None


def get_detetor():
    global _detetor
    if _detetor is None:
        _detetor = build_detector(DETETOR, det_size=DET_SIZE)
    return _detetor


def get_arcface():
    """Reconhecedor ArcFace ResNet-50 (WebFace600K) do pack buffalo_l, em onnxruntime."""
    global _arcface
    if _arcface is None:
        from insightface.model_zoo import get_model
        from insightface.utils.storage import ensure_available
        pasta_modelos = ensure_available("models", "buffalo_l", root="~/.insightface")  # descarrega se faltar
        providers, ctx_id = onnx_providers()
        _arcface = get_model(os.path.join(pasta_modelos, "w600k_r50.onnx"), providers=providers)
        _arcface.prepare(ctx_id=ctx_id)
    return _arcface


def ler_imagem(caminho):
    return read_image(caminho)


def detetar_caras(img):
    """Todas as caras com confiança >= LIMIAR_DETECAO, da maior para a menor.
    Cada cara tem .bbox (x1, y1, x2, y2), .score e .kps (5 landmarks)."""
    caixas, scores, landmarks = get_detetor().detect(img)
    caras = [SimpleNamespace(bbox=b, score=float(s), kps=k)
             for b, s, k in zip(caixas, scores, landmarks) if s >= LIMIAR_DETECAO]
    caras.sort(key=lambda c: (c.bbox[2] - c.bbox[0]) * (c.bbox[3] - c.bbox[1]), reverse=True)
    return caras


def embedding_com_landmarks(frame, landmarks):
    """Alinha a cara com os 5 landmarks (alignment.py) e calcula o embedding ArcFace
    normalizado (norma 1). É esta a função a chamar na webcam, por cada cara detetada."""
    alinhada = align_face(frame, landmarks, size=TAMANHO_ALINHADO, zoom=ZOOM)
    if alinhada is None:
        return None
    emb = get_arcface().get_feat(alinhada).ravel()    # recebe BGR, como o OpenCV
    return (emb / np.linalg.norm(emb)).astype(np.float32)


def maior_cara(img):
    """Deteta as caras e devolve a maior com o embedding (ou None).
    Tem .bbox, .kps e .normed_embedding."""
    caras = detetar_caras(img)
    if len(caras) == 0:
        return None
    cara = caras[0]
    cara.normed_embedding = embedding_com_landmarks(img, cara.kps)
    return cara if cara.normed_embedding is not None else None


def brilho_cara(img, bbox):
    """Média dos níveis de cinzento dentro da caixa da cara (0 = preto, 255 = branco)."""
    x1, y1, x2, y2 = [max(0, int(v)) for v in bbox]
    cara = img[y1:y2, x1:x2]
    return float(cv2.cvtColor(cara, cv2.COLOR_BGR2GRAY).mean()) if cara.size else float("nan")


def rotacao_cabeca(kps):
    """Estimativa aproximada da rotação horizontal da cabeça (yaw) com os 5 landmarks:
    desvio do nariz em relação ao ponto médio dos olhos, a dividir pela distância
    entre os olhos. ~0 = de frente; quanto maior, mais virada para o lado."""
    olho_esq, olho_dir, nariz = kps[0], kps[1], kps[2]
    dist_olhos = np.linalg.norm(olho_dir - olho_esq) + 1e-6
    return abs(nariz[0] - (olho_esq[0] + olho_dir[0]) / 2) / dist_olhos


def carregar_pasta(pasta=PASTA_DADOS):
    """Lê pasta/<pessoa>/*.jpg e calcula o embedding de cada imagem.
    Devolve uma lista com um dicionário por imagem (só as que têm cara detetada).
    Os embeddings ficam guardados em cache para não serem recalculados
    (apagar o ficheiro de cache se mudares o detetor, o DET_SIZE ou as imagens)."""
    ficheiro_cache = os.path.join(pasta, FICHEIRO_CACHE)
    cache = {}
    if os.path.exists(ficheiro_cache):
        with open(ficheiro_cache, "rb") as f:
            cache = pickle.load(f)

    dados = []
    for pessoa in sorted(os.listdir(pasta)):
        pasta_pessoa = os.path.join(pasta, pessoa)
        if not os.path.isdir(pasta_pessoa):
            continue
        for ficheiro in sorted(os.listdir(pasta_pessoa)):
            if not ficheiro.lower().endswith(EXTENSOES):
                continue
            caminho = os.path.join(pasta_pessoa, ficheiro)
            if caminho not in cache:
                img = ler_imagem(caminho)
                cara = maior_cara(img) if img is not None else None
                if cara is None:
                    cache[caminho] = None
                else:
                    cache[caminho] = {"emb": cara.normed_embedding, "bbox": cara.bbox, "kps": cara.kps,
                                      "brilho": brilho_cara(img, cara.bbox)}
            if cache[caminho] is None:
                print("Sem cara detetada (ignorada):", caminho)
                continue
            d = dict(cache[caminho])
            d["pessoa"] = pessoa
            d["ficheiro"] = ficheiro
            d["caminho"] = caminho
            d["inscrito"] = not pessoa.startswith("_")
            dados.append(d)

    with open(ficheiro_cache, "wb") as f:
        pickle.dump(cache, f)
    return dados


def criar_galeria(dados):
    """Um template por pessoa = média dos embeddings de enrolment, normalizada (norma 1).
    Devolve (lista de nomes, matriz de templates)."""
    pessoas = sorted(set(d["pessoa"] for d in dados))
    templates = []
    for p in pessoas:
        media = np.mean([d["emb"] for d in dados if d["pessoa"] == p], axis=0)
        templates.append(media / np.linalg.norm(media))
    return pessoas, np.array(templates)


def similaridades(emb, galeria):
    """Similaridade do cosseno entre um embedding e cada template.
    Como todos os vetores têm norma 1, o cosseno é apenas o produto interno."""
    pessoas, templates = galeria
    return templates @ emb


def identificar(emb, galeria, limiar):
    """Devolve (nome, similaridade). Se a melhor similaridade < limiar -> 'Unknown'."""
    sims = similaridades(emb, galeria)
    i = int(np.argmax(sims))
    if sims[i] < limiar:
        return "Unknown", float(sims[i])
    return galeria[0][i], float(sims[i])


def guardar_galeria(galeria, limiar, ficheiro=FICHEIRO_GALERIA):
    np.savez(ficheiro, pessoas=np.array(galeria[0]), templates=galeria[1], limiar=limiar)


def carregar_galeria(ficheiro=FICHEIRO_GALERIA):
    f = np.load(ficheiro)
    return ([str(p) for p in f["pessoas"]], f["templates"]), float(f["limiar"])
