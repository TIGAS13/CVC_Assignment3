### Expressão facial, 7 classes comuns (r18_w05); valores em %

| Conjunto | n | Accuracy | Balanced acc. | Precisão (macro) | Recall (macro) | F1 (macro) | Top-2 | ECE |
|---|---|---|---|---|---|---|---|---|
| AffectNet test | 2799 | 62.8 | 62.8 | 62.8 | 62.8 | 62.7 | 82.9 | 4.8 |
| BTFER | 2100 | 69.0 | 69.0 | 68.8 | 69.0 | 68.7 | 87.4 | 3.1 |

### Precisão / recall / F1 por emoção (r18_w05)

| Emoção | AffectNet test P | AffectNet test R | AffectNet test F1 | BTFER P | BTFER R | BTFER F1 |
|---|---|---|---|---|---|---|
| Anger | 0.580 | 0.573 | 0.576 | 0.670 | 0.703 | 0.686 |
| Disgust | 0.632 | 0.555 | 0.591 | 0.709 | 0.673 | 0.691 |
| Fear | 0.649 | 0.647 | 0.648 | 0.675 | 0.547 | 0.604 |
| Happy | 0.820 | 0.868 | 0.843 | 0.802 | 0.903 | 0.850 |
| Sad | 0.601 | 0.568 | 0.584 | 0.639 | 0.573 | 0.605 |
| Surprise | 0.582 | 0.579 | 0.580 | 0.685 | 0.733 | 0.709 |
| Neutral | 0.533 | 0.608 | 0.568 | 0.638 | 0.700 | 0.668 |

### Recall por emoção: AffectNet test vs BTFER (%; Δ em pontos percentuais)

| Emoção | AffectNet test | BTFER | Δ |
|---|---|---|---|
| Anger | 57.2 | 70.3 | +13.1 |
| Disgust | 55.5 | 67.3 | +11.8 |
| Fear | 64.8 | 54.7 | -10.1 |
| Happy | 86.8 | 90.3 | +3.6 |
| Sad | 56.8 | 57.3 | +0.6 |
| Surprise | 57.9 | 73.3 | +15.4 |
| Neutral | 60.8 | 70.0 | +9.2 |
| Média (balanced acc.) | 62.8 | 69.0 | +6.2 |
