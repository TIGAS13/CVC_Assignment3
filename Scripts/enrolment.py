# Enrolment de voluntários (com consentimento) e eliminação dos dados.
#
#   python enrolment.py joao          -> captura imagens do joao com a webcam
#   python enrolment.py apagar joao   -> apaga todas as imagens e dados do joao
#   python enrolment.py limpar        -> apaga a galeria e a cache de embeddings
#
# Teclas: ESPAÇO = tirar foto | N = saltar condição | Q = sair
#
# As instruções no ecrã servem só para ajudar a obter fotos variadas; a avaliação não
# depende delas (mede o tamanho, a rotação e o brilho diretamente em cada imagem).
#
# Só se guarda o recorte da cara (não o frame inteiro) e só se a imagem tiver
# exatamente UMA cara, para não recolher imagens de outras pessoas.
import os
import sys
import shutil
from datetime import date
import cv2
from face_id import PASTA_DADOS, FICHEIRO_GALERIA, FICHEIRO_CACHE, detetar_caras

FOTOS_POR_CONDICAO = 2
CONDICOES = [  # (nome usado no ficheiro, instrução no ecrã)
    ("frente", "Olhe de frente, expressao neutra"),
    ("sorriso", "Sorria"),
    ("surpresa", "Cara de surpresa"),
    ("esquerda", "Rode a cabeca para a esquerda"),
    ("direita", "Rode a cabeca para a direita"),
    ("cima", "Olhe para cima"),
    ("baixo", "Olhe para baixo"),
    ("luz_fraca", "Afaste-se da luz"),
    ("luz_lateral", "Luz so de um lado da cara"),
    ("oculos", "Com oculos (N para saltar)"),
    ("mao_boca", "Mao a frente da boca"),
]
FICHEIRO_CONSENTIMENTOS = os.path.join(PASTA_DADOS, "consentimentos.csv")


def recorte_cara(frame, bbox, margem=0.5):
    """Recorte à volta da cara, com margem para o detetor a voltar a encontrar depois."""
    x1, y1, x2, y2 = bbox
    lado = max(x2 - x1, y2 - y1) * (1 + 2 * margem)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    h, w = frame.shape[:2]
    xa, ya = int(max(0, cx - lado / 2)), int(max(0, cy - lado / 2))
    xb, yb = int(min(w, cx + lado / 2)), int(min(h, cy + lado / 2))
    return frame[ya:yb, xa:xb]


def guardar(caminho, img):
    cv2.imencode(".jpg", img)[1].tofile(caminho)   # funciona com acentos no caminho


def capturar(nome):
    print("\nAs imagens da sua cara serão guardadas localmente em", os.path.join(PASTA_DADOS, nome))
    print("Servem apenas para este trabalho académico e não são usadas para qualquer decisão.")
    print(f"Pode pedir a eliminação a qualquer momento: python enrolment.py apagar {nome}")
    if input("Dá o seu consentimento? (sim/não): ").strip().lower() != "sim":
        print("Sem consentimento: nada foi guardado.")
        return

    pasta = os.path.join(PASTA_DADOS, nome)
    os.makedirs(pasta, exist_ok=True)
    with open(FICHEIRO_CONSENTIMENTOS, "a", encoding="utf-8") as f:
        f.write(f"{nome},{date.today()}\n")

    cam = cv2.VideoCapture(0)
    i_condicao, n_fotos, total = 0, 0, 0
    while i_condicao < len(CONDICOES):
        ok, frame = cam.read()
        if not ok:
            break
        caras = detetar_caras(frame)
        condicao, instrucao = CONDICOES[i_condicao]

        ecra = frame.copy()
        for c in caras:
            x1, y1, x2, y2 = [int(v) for v in c.bbox]
            cor = (0, 255, 0) if len(caras) == 1 else (0, 0, 255)
            cv2.rectangle(ecra, (x1, y1), (x2, y2), cor, 2)
        cv2.putText(ecra, f"{instrucao} ({n_fotos}/{FOTOS_POR_CONDICAO})", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        if len(caras) != 1:
            cv2.putText(ecra, "Tem de haver exatamente 1 cara", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.imshow("Enrolment", ecra)

        tecla = cv2.waitKey(1) & 0xFF
        if tecla == ord("q"):
            break
        if tecla == ord("n"):
            i_condicao, n_fotos = i_condicao + 1, 0
        if tecla == ord(" ") and len(caras) == 1:
            n_fotos += 1
            total += 1
            guardar(os.path.join(pasta, f"{condicao}_{n_fotos}.jpg"), recorte_cara(frame, caras[0].bbox))
            if n_fotos == FOTOS_POR_CONDICAO:
                i_condicao, n_fotos = i_condicao + 1, 0

    cam.release()
    cv2.destroyAllWindows()
    print(f"{total} imagens guardadas em {pasta}")


def apagar(nome):
    pasta = os.path.join(PASTA_DADOS, nome)
    if os.path.isdir(pasta):
        shutil.rmtree(pasta)
    # a cache e a galeria têm embeddings desta pessoa -> apagar (são recriadas pela avaliação)
    for f in [os.path.join(PASTA_DADOS, FICHEIRO_CACHE), FICHEIRO_GALERIA]:
        if os.path.exists(f):
            os.remove(f)
    if os.path.exists(FICHEIRO_CONSENTIMENTOS):
        with open(FICHEIRO_CONSENTIMENTOS, encoding="utf-8") as f:
            linhas = [l for l in f if not l.startswith(nome + ",")]
        with open(FICHEIRO_CONSENTIMENTOS, "w", encoding="utf-8") as f:
            f.writelines(linhas)
    print(f"Dados de {nome} apagados. Volte a correr avaliar_face_id.py para criar a galeria nova.")


def limpar():
    """Apaga a galeria e a cache de embeddings (as imagens de cada pessoa ficam)."""
    for f in [os.path.join(PASTA_DADOS, FICHEIRO_CACHE), FICHEIRO_GALERIA]:
        if os.path.exists(f):
            os.remove(f)
    print("Galeria e cache apagadas. Volte a correr avaliar_face_id.py para criar a galeria nova.")


if __name__ == "__main__":
    os.makedirs(PASTA_DADOS, exist_ok=True)
    if len(sys.argv) == 3 and sys.argv[1] == "apagar":
        apagar(sys.argv[2])
    elif len(sys.argv) == 2 and sys.argv[1] == "limpar":
        limpar()
    elif len(sys.argv) == 2:
        capturar(sys.argv[1])
    else:
        print("Uso: python enrolment.py <nome> | apagar <nome> | limpar")
