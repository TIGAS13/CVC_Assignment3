### Expressão facial, 7 classes comuns (r18_w05); valores em %

| Conjunto | n | Accuracy | Balanced acc. | Precisão (macro) | Recall (macro) | F1 (macro) | Top-2 | ECE |
|---|---|---|---|---|---|---|---|---|
| AffectNet test bbox m0.0 | 2799 | 62.2 | 62.2 | 62.2 | 62.2 | 62.1 | 82.2 | 4.5 |
| BTFER bbox m0.0 | 2100 | 71.7 | 71.7 | 71.6 | 71.7 | 71.4 | 90.3 | 3.6 |

### Precisão / recall / F1 por emoção (r18_w05)

| Emoção | AffectNet test bbox m0.0 P | AffectNet test bbox m0.0 R | AffectNet test bbox m0.0 F1 | BTFER bbox m0.0 P | BTFER bbox m0.0 R | BTFER bbox m0.0 F1 |
|---|---|---|---|---|---|---|
| Anger | 0.557 | 0.583 | 0.570 | 0.678 | 0.723 | 0.700 |
| Disgust | 0.630 | 0.588 | 0.608 | 0.763 | 0.707 | 0.734 |
| Fear | 0.653 | 0.625 | 0.639 | 0.653 | 0.653 | 0.653 |
| Happy | 0.801 | 0.865 | 0.832 | 0.779 | 0.940 | 0.852 |
| Sad | 0.625 | 0.575 | 0.599 | 0.705 | 0.613 | 0.656 |
| Surprise | 0.561 | 0.541 | 0.551 | 0.737 | 0.673 | 0.704 |
| Neutral | 0.525 | 0.578 | 0.550 | 0.695 | 0.707 | 0.701 |

### Recall por emoção: AffectNet test bbox m0.0 vs BTFER bbox m0.0 (%; Δ em pontos percentuais)

| Emoção | AffectNet test bbox m0.0 | BTFER bbox m0.0 | Δ |
|---|---|---|---|
| Anger | 58.2 | 72.3 | +14.1 |
| Disgust | 58.8 | 70.7 | +11.9 |
| Fear | 62.5 | 65.3 | +2.8 |
| Happy | 86.5 | 94.0 | +7.5 |
| Sad | 57.5 | 61.3 | +3.8 |
| Surprise | 54.1 | 67.3 | +13.2 |
| Neutral | 57.8 | 70.7 | +12.9 |
| Média (balanced acc.) | 62.2 | 71.7 | +9.5 |
