### Expressão facial, 7 classes comuns (r18_ls01); valores em %

| Conjunto | n | Accuracy | Balanced acc. | Precisão (macro) | Recall (macro) | F1 (macro) | Top-2 | ECE |
|---|---|---|---|---|---|---|---|---|
| AffectNet test | 2799 | 61.7 | 61.7 | 61.9 | 61.7 | 61.6 | 82.0 | 4.3 |
| BTFER | 2100 | 69.0 | 69.0 | 69.7 | 69.0 | 69.0 | 88.1 | 2.9 |

### Precisão / recall / F1 por emoção (r18_ls01)

| Emoção | AffectNet test P | AffectNet test R | AffectNet test F1 | BTFER P | BTFER R | BTFER F1 |
|---|---|---|---|---|---|---|
| Anger | 0.550 | 0.583 | 0.566 | 0.672 | 0.770 | 0.717 |
| Disgust | 0.688 | 0.530 | 0.599 | 0.839 | 0.590 | 0.693 |
| Fear | 0.641 | 0.630 | 0.636 | 0.619 | 0.660 | 0.639 |
| Happy | 0.798 | 0.838 | 0.817 | 0.837 | 0.873 | 0.855 |
| Sad | 0.573 | 0.657 | 0.612 | 0.620 | 0.630 | 0.625 |
| Surprise | 0.549 | 0.559 | 0.554 | 0.639 | 0.680 | 0.659 |
| Neutral | 0.537 | 0.522 | 0.530 | 0.653 | 0.627 | 0.639 |

### Recall por emoção: AffectNet test vs BTFER (%; Δ em pontos percentuais)

| Emoção | AffectNet test | BTFER | Δ |
|---|---|---|---|
| Anger | 58.2 | 77.0 | +18.8 |
| Disgust | 53.0 | 59.0 | +6.0 |
| Fear | 63.0 | 66.0 | +3.0 |
| Happy | 83.8 | 87.3 | +3.6 |
| Sad | 65.8 | 63.0 | -2.7 |
| Surprise | 55.9 | 68.0 | +12.1 |
| Neutral | 52.2 | 62.7 | +10.4 |
| Média (balanced acc.) | 61.7 | 69.0 | +7.3 |
