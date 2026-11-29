### Expressão facial, 7 classes comuns (%): intra vs. cross-dataset

| Modelo | AffectNet teste Acc | AffectNet teste Bal. acc | AffectNet teste P macro | AffectNet teste R macro | AffectNet teste F1 macro | BTFER Acc | BTFER Bal. acc | BTFER P macro | BTFER R macro | BTFER F1 macro | Δ Bal. acc (pp) | ECE BTFER |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Base | 60.3 | 60.3 | 60.9 | 60.3 | 60.3 | 64.9 | 64.9 | 65.4 | 64.9 | 64.6 | +4.6 | 4.3 |
| +Aug | 61.8 | 61.8 | 61.9 | 61.8 | 61.8 | 68.5 | 68.5 | 68.6 | 68.5 | 68.3 | +6.7 | 9.6 |
| +Aug+LS | 61.7 | 61.7 | 61.9 | 61.7 | 61.6 | 69.0 | 69.0 | 69.7 | 69.0 | 69.0 | +7.3 | 2.9 |
| +Aug+LS w0.5 | 62.8 | 62.8 | 62.8 | 62.8 | 62.7 | 69.0 | 69.0 | 68.8 | 69.0 | 68.7 | +6.2 | 3.1 |
| MNv3 | 61.1 | 61.1 | 61.5 | 61.1 | 61.1 | 69.1 | 69.1 | 69.4 | 69.1 | 68.8 | +8.0 | 5.7 |

### F1 por emoção (%), AffectNet teste, 7 classes

| Emoção | Base | +Aug | +Aug+LS | +Aug+LS w0.5 | MNv3 |
|---|---|---|---|---|---|
| Anger | 52.9 | 55.4 | 56.6 | 57.6 | 51.7 |
| Disgust | 59.2 | 60.4 | 59.9 | 59.1 | 59.3 |
| Fear | 64.7 | 63.7 | 63.6 | 64.8 | 64.6 |
| Happy | 83.5 | 82.6 | 81.7 | 84.3 | 81.4 |
| Sad | 53.9 | 60.3 | 61.2 | 58.4 | 58.4 |
| Surprise | 54.9 | 54.9 | 55.4 | 58.0 | 58.6 |
| Neutral | 52.7 | 55.4 | 53.0 | 56.8 | 53.8 |

### F1 por emoção (%), BTFER, 7 classes

| Emoção | Base | +Aug | +Aug+LS | +Aug+LS w0.5 | MNv3 |
|---|---|---|---|---|---|
| Anger | 62.3 | 70.1 | 71.7 | 68.6 | 71.9 |
| Disgust | 64.4 | 66.1 | 69.3 | 69.1 | 68.9 |
| Fear | 63.2 | 60.4 | 63.9 | 60.4 | 60.1 |
| Happy | 81.4 | 84.3 | 85.5 | 85.0 | 82.8 |
| Sad | 59.3 | 61.6 | 62.5 | 60.5 | 61.3 |
| Surprise | 67.5 | 68.6 | 65.9 | 70.9 | 67.9 |
| Neutral | 53.9 | 67.1 | 63.9 | 66.8 | 68.8 |
