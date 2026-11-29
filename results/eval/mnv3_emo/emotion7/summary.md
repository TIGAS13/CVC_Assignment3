### Expressão facial, 7 classes comuns (mnv3_emo); valores em %

| Conjunto | n | Accuracy | Balanced acc. | Precisão (macro) | Recall (macro) | F1 (macro) | Top-2 | ECE |
|---|---|---|---|---|---|---|---|---|
| AffectNet test | 2799 | 61.1 | 61.1 | 61.5 | 61.1 | 61.1 | 81.0 | 2.8 |
| BTFER | 2100 | 69.1 | 69.1 | 69.4 | 69.1 | 68.8 | 87.0 | 5.7 |

### Precisão / recall / F1 por emoção (mnv3_emo)

| Emoção | AffectNet test P | AffectNet test R | AffectNet test F1 | BTFER P | BTFER R | BTFER F1 |
|---|---|---|---|---|---|---|
| Anger | 0.519 | 0.515 | 0.517 | 0.697 | 0.743 | 0.719 |
| Disgust | 0.631 | 0.560 | 0.593 | 0.786 | 0.613 | 0.689 |
| Fear | 0.700 | 0.600 | 0.646 | 0.678 | 0.540 | 0.601 |
| Happy | 0.789 | 0.840 | 0.814 | 0.785 | 0.877 | 0.828 |
| Sad | 0.604 | 0.565 | 0.584 | 0.630 | 0.597 | 0.613 |
| Surprise | 0.564 | 0.609 | 0.586 | 0.630 | 0.737 | 0.679 |
| Neutral | 0.497 | 0.588 | 0.538 | 0.650 | 0.730 | 0.688 |

### Recall por emoção: AffectNet test vs BTFER (%; Δ em pontos percentuais)

| Emoção | AffectNet test | BTFER | Δ |
|---|---|---|---|
| Anger | 51.5 | 74.3 | +22.8 |
| Disgust | 56.0 | 61.3 | +5.3 |
| Fear | 60.0 | 54.0 | -6.0 |
| Happy | 84.0 | 87.7 | +3.7 |
| Sad | 56.5 | 59.7 | +3.2 |
| Surprise | 60.9 | 73.7 | +12.8 |
| Neutral | 58.8 | 73.0 | +14.2 |
| Média (balanced acc.) | 61.1 | 69.1 | +8.0 |
