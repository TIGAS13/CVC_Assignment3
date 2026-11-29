# CVC_Assignment3: Análise Facial em Tempo Real

Aplicação de webcam (`Scripts/webcam_inference_attributes.py`) que, para cada cara detetada, mostra:

- **idade e género**, com o modelo ResNet18 multi-tarefa (`checkpoints/resnet18_aligned.pt`);
- **expressão facial**, com as 7 classes comuns ao AffectNet e ao BTFER (`checkpoints/r18_ls01.pt`) e barras com as probabilidades do top-3;
- **identidade**, comparando o embedding ArcFace com a galeria (`face-identification/galeria.npz`). Abaixo do limiar validado, mostra `Unknown`.

A deteção usa o SCRFD (pack `buffalo_l` do InsightFace), que corre em onnxruntime.

---

## 1. Ambiente virtual (conda)

Testado em Windows 11 com Python 3.12, PyTorch 2.14 + CUDA 12.6 e uma GPU NVIDIA RTX 4060. Também corre em CPU, mais devagar.

### 1.1 Criar e ativar o ambiente

```powershell
conda create -n iacv_a3 python=3.12 -y
conda activate iacv_a3
```

### 1.2 Instalar as dependências a partir do `requirements.lock.txt`

O `requirements.lock.txt` tem as versões exatas do ambiente usado. O ficheiro já indica o índice do PyTorch, por isso o `torch`/`torchvision` com CUDA (`+cu126`) instalam-se com o mesmo comando. Na raiz do repositório:

```powershell
pip install -r requirements.lock.txt

# o insightface instala também o onnxruntime (CPU), que tapa o onnxruntime-gpu:
pip uninstall -y onnxruntime
pip install --force-reinstall --no-deps onnxruntime-gpu==1.22.0
```

Funciona com **Python 3.12 e 3.13**: todas as versões do lock têm wheels para Windows nas duas versões (verificado com `pip install --dry-run --python-version 3.13`).

> **Sem GPU NVIDIA:** no `requirements.lock.txt`, troca `onnxruntime-gpu==1.22.0` por `onnxruntime`, e `torch==2.14.0+cu126` / `torchvision==0.29.0+cu126` por `torch==2.14.0` / `torchvision==0.29.0`.
> Nunca tenhas o `onnxruntime` e o `onnxruntime-gpu` instalados ao mesmo tempo.
> O `onnxruntime-gpu` tem de ficar na 1.22.0, que é compatível com o CUDA 12 do PyTorch cu126. Versões mais recentes pedem CUDA 13 e falham com `cublasLt64_13.dll is missing`.

Em alternativa, o `requirements.txt` instala apenas o mínimo, sem versões fixas (exceto o PyTorch e o onnxruntime):

```powershell
pip install -r requirements.txt
```

### 1.3 Verificar a instalação

```powershell
python -c "import cv2, torch, onnxruntime as ort; print(cv2.__version__, torch.__version__, torch.cuda.is_available(), ort.get_available_providers())"
```

Deve aparecer algo como `4.10.0 2.14.0+cu126 True [..., 'CUDAExecutionProvider', 'CPUExecutionProvider']`.

---

## 2. Ficheiros necessários (não estão no git)

Os pesos e as imagens de pessoas estão no `.gitignore` e têm de ser copiados à parte, para estes caminhos (relativos à raiz do repositório):

| Ficheiro | Para quê | Como obter |
|---|---|---|
| `checkpoints/resnet18_aligned.pt` | idade e género | treinado com `train_attributes.py` (partilhado pelo grupo) |
| `checkpoints/r18_ls01.pt` | expressão facial | treinado com `train_attributes.py` (partilhado pelo grupo) |
| `~/.insightface/models/buffalo_l/` | detetor SCRFD (`det_10g.onnx`) e ArcFace (`w600k_r50.onnx`) | **descarregado automaticamente** na primeira execução |
| `face-identification/galeria.npz` | identificação (templates + limiar) | criado por `python avaliar_face_id.py` (ver 3.3) |

Sem a galeria, a aplicação corre na mesma, mas com a identificação desligada (aparece um aviso).

---

## 3. Correr a aplicação

Os caminhos por omissão (`../checkpoints/...`) são relativos à pasta `Scripts`, por isso **corre sempre a partir de `Scripts/`**:

```powershell
conda activate iacv_a3
cd Scripts
python webcam_inference_attributes.py
```

### 3.1 Teclas

| Tecla | Ação |
|---|---|
| `q` | sair |
| `i` | ligar/desligar a identificação facial |
| `r` | recarregar a galeria (depois de inscrever alguém) |
| `s` | guardar o recorte da última cara |

### 3.2 Opções mais úteis

```powershell
python webcam_inference_attributes.py --camera 1            # outra webcam
python webcam_inference_attributes.py --det-size 320        # mais rápido (sobretudo em CPU)
python webcam_inference_attributes.py --emo-classes 8       # inclui Contempt (o modelo tem 8 saídas)
python webcam_inference_attributes.py --topk 1              # só a emoção prevista, sem barras
python webcam_inference_attributes.py --no-id               # sem identificação facial
python webcam_inference_attributes.py --id-threshold 0.35   # limiar de identificação mais exigente
python webcam_inference_attributes.py --smooth 15           # mediana da idade em 15 frames (só com 1 cara)
python webcam_inference_attributes.py --source video.mp4    # vídeo ou imagem em vez da webcam
```

Todas as opções: `python webcam_inference_attributes.py --help`.

| Opção | Por omissão | Descrição |
|---|---|---|
| `--attributes-checkpoint` | `../checkpoints/resnet18_aligned.pt` | modelo de idade e género |
| `--emotion-checkpoint` | `../checkpoints/r18_ls01.pt` | modelo da expressão |
| `--emo-classes` | `7` | 7 = sem Contempt (protocolo da avaliação); 8 = todas as saídas |
| `--min-conf` | `0.4` | abaixo disto, a emoção aparece como `Incerto` |
| `--gallery` | `face-identification/galeria.npz` | galeria de identidades |
| `--detector` | `scrfd` | `retinaface` exige o repositório `retinaface-pytorch/` e os pesos em `weights/` |
| `--conf-thresh` | `0.6` | confiança mínima da deteção |
| `--min-face-px` | `60` | ignora caras mais pequenas (falsos positivos no fundo) |

### 3.3 Inscrever pessoas na galeria (identificação)

```powershell
python enrolment.py <nome>          # pede consentimento e captura fotos com a webcam
python avaliar_face_id.py           # calcula os embeddings, valida o limiar e grava galeria.npz
python enrolment.py apagar <nome>   # apaga as imagens, a galeria e o registo de consentimento dessa pessoa
python enrolment.py limpar          # apaga só a galeria e a cache de embeddings
```

Depois de correr `avaliar_face_id.py`, carrega `r` na aplicação para recarregar a galeria.

---

## 4. Problemas comuns

| Sintoma | Causa / solução |
|---|---|
| `cv2.error: ... The function is not implemented` no `imshow` | está instalado o OpenCV *headless*: `pip uninstall opencv-contrib-python-headless opencv-python -y` e depois `pip install opencv-python==4.10.0.84` |
| `cublasLt64_13.dll is missing` | versão errada do onnxruntime: `pip install onnxruntime-gpu==1.22.0` |
| `FileNotFoundError: ../checkpoints/...` | não estás na pasta `Scripts/`, ou faltam os pesos (ver secção 2) |
| `AVISO: galeria não encontrada` | corre `python avaliar_face_id.py` (secção 3.3) |
| A webcam não abre | experimenta `--camera 1`, ou fecha outras aplicações que a estejam a usar |
| Muito lento | confirma que `torch.cuda.is_available()` dá `True`; usa `--det-size 320` |
