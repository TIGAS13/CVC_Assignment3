### Expressão facial, 7 classes comuns (r18_noLS); valores em %

| Conjunto | n | Accuracy | Balanced acc. | Precisão (macro) | Recall (macro) | F1 (macro) | Top-2 | ECE |
|---|---|---|---|---|---|---|---|---|
| AffectNet test | 2799 | 61.8 | 61.8 | 61.9 | 61.8 | 61.8 | 82.5 | 13.9 |
| BTFER | 2100 | 68.5 | 68.5 | 68.6 | 68.5 | 68.3 | 88.4 | 9.6 |

### Precisão / recall / F1 por emoção (r18_noLS)

| Emoção | AffectNet test P | AffectNet test R | AffectNet test F1 | BTFER P | BTFER R | BTFER F1 |
|---|---|---|---|---|---|---|
| Anger | 0.555 | 0.552 | 0.554 | 0.643 | 0.770 | 0.701 |
| Disgust | 0.633 | 0.578 | 0.604 | 0.735 | 0.600 | 0.661 |
| Fear | 0.638 | 0.635 | 0.637 | 0.656 | 0.560 | 0.604 |
| Happy | 0.809 | 0.845 | 0.826 | 0.820 | 0.867 | 0.843 |
| Sad | 0.625 | 0.583 | 0.603 | 0.628 | 0.603 | 0.616 |
| Surprise | 0.552 | 0.546 | 0.549 | 0.657 | 0.717 | 0.686 |
| Neutral | 0.522 | 0.590 | 0.554 | 0.662 | 0.680 | 0.671 |

### Recall por emoção: AffectNet test vs BTFER (%; Δ em pontos percentuais)

| Emoção | AffectNet test | BTFER | Δ |
|---|---|---|---|
| Anger | 55.2 | 77.0 | +21.8 |
| Disgust | 57.8 | 60.0 | +2.2 |
| Fear | 63.5 | 56.0 | -7.5 |
| Happy | 84.5 | 86.7 | +2.2 |
| Sad | 58.2 | 60.3 | +2.1 |
| Surprise | 54.6 | 71.7 | +17.0 |
| Neutral | 59.0 | 68.0 | +9.0 |
| Média (balanced acc.) | 61.8 | 68.5 | +6.7 |
