### Expressão facial, 7 classes comuns (resnet18_aligned_emo); valores em %

| Conjunto | n | Accuracy | Balanced acc. | Precisão (macro) | Recall (macro) | F1 (macro) | Top-2 | ECE |
|---|---|---|---|---|---|---|---|---|
| AffectNet test | 2799 | 60.3 | 60.3 | 60.9 | 60.3 | 60.3 | 81.4 | 5.8 |
| BTFER | 2100 | 64.9 | 64.9 | 65.4 | 64.9 | 64.6 | 84.6 | 4.3 |

### Precisão / recall / F1 por emoção (resnet18_aligned_emo)

| Emoção | AffectNet test P | AffectNet test R | AffectNet test F1 | BTFER P | BTFER R | BTFER F1 |
|---|---|---|---|---|---|---|
| Anger | 0.467 | 0.610 | 0.529 | 0.573 | 0.683 | 0.623 |
| Disgust | 0.568 | 0.618 | 0.592 | 0.594 | 0.703 | 0.644 |
| Fear | 0.632 | 0.662 | 0.647 | 0.634 | 0.630 | 0.632 |
| Happy | 0.828 | 0.843 | 0.835 | 0.771 | 0.863 | 0.814 |
| Sad | 0.569 | 0.512 | 0.539 | 0.589 | 0.597 | 0.593 |
| Surprise | 0.643 | 0.479 | 0.549 | 0.746 | 0.617 | 0.675 |
| Neutral | 0.557 | 0.500 | 0.527 | 0.672 | 0.450 | 0.539 |

### Recall por emoção: AffectNet test vs BTFER (%; Δ em pontos percentuais)

| Emoção | AffectNet test | BTFER | Δ |
|---|---|---|---|
| Anger | 61.0 | 68.3 | +7.3 |
| Disgust | 61.8 | 70.3 | +8.6 |
| Fear | 66.2 | 63.0 | -3.2 |
| Happy | 84.2 | 86.3 | +2.1 |
| Sad | 51.2 | 59.7 | +8.4 |
| Surprise | 47.9 | 61.7 | +13.8 |
| Neutral | 50.0 | 45.0 | -5.0 |
| Média (balanced acc.) | 60.3 | 64.9 | +4.6 |
