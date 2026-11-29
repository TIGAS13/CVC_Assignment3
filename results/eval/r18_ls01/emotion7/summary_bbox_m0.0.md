### Expressão facial, 7 classes comuns (r18_ls01); valores em %

| Conjunto | n | Accuracy | Balanced acc. | Precisão (macro) | Recall (macro) | F1 (macro) | Top-2 | ECE |
|---|---|---|---|---|---|---|---|---|
| AffectNet test bbox m0.0 | 2799 | 62.1 | 62.1 | 62.4 | 62.1 | 62.0 | 81.9 | 3.4 |
| BTFER bbox m0.0 | 2100 | 72.0 | 72.0 | 72.3 | 72.0 | 71.8 | 90.4 | 4.0 |

### Precisão / recall / F1 por emoção (r18_ls01)

| Emoção | AffectNet test bbox m0.0 P | AffectNet test bbox m0.0 R | AffectNet test bbox m0.0 F1 | BTFER bbox m0.0 P | BTFER bbox m0.0 R | BTFER bbox m0.0 F1 |
|---|---|---|---|---|---|---|
| Anger | 0.518 | 0.620 | 0.564 | 0.708 | 0.793 | 0.748 |
| Disgust | 0.682 | 0.515 | 0.587 | 0.840 | 0.663 | 0.741 |
| Fear | 0.622 | 0.630 | 0.626 | 0.646 | 0.700 | 0.672 |
| Happy | 0.820 | 0.853 | 0.836 | 0.791 | 0.920 | 0.851 |
| Sad | 0.592 | 0.635 | 0.613 | 0.672 | 0.677 | 0.674 |
| Surprise | 0.578 | 0.556 | 0.567 | 0.709 | 0.650 | 0.678 |
| Neutral | 0.557 | 0.535 | 0.546 | 0.692 | 0.637 | 0.663 |

### Recall por emoção: AffectNet test bbox m0.0 vs BTFER bbox m0.0 (%; Δ em pontos percentuais)

| Emoção | AffectNet test bbox m0.0 | BTFER bbox m0.0 | Δ |
|---|---|---|---|
| Anger | 62.0 | 79.3 | +17.3 |
| Disgust | 51.5 | 66.3 | +14.8 |
| Fear | 63.0 | 70.0 | +7.0 |
| Happy | 85.2 | 92.0 | +6.8 |
| Sad | 63.5 | 67.7 | +4.2 |
| Surprise | 55.6 | 65.0 | +9.4 |
| Neutral | 53.5 | 63.7 | +10.2 |
| Média (balanced acc.) | 62.1 | 72.0 | +9.9 |
