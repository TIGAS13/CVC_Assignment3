### Emoção: resumo no AffectNet teste

| Modelo | Params (M) | Latência (ms) | Accuracy (%) | Top-2 (%) | Top-3 (%) | F1-macro (%) | ECE (%) | Época |
|---|---|---|---|---|---|---|---|---|
| Base | 11.37 | 4.34 | 56.14 | 78.56 | 88.50 | 56.10 | 5.92 | 5 |
| +Aug | 11.37 | 2.64 | 57.64 | 79.15 | 88.87 | 57.77 | 14.99 | 15 |
| +Aug+LS | 11.37 | 4.56 | 57.86 | 78.96 | 88.50 | 57.90 | 4.13 | 10 |
| +Aug+LS w0.5 | 11.37 | 3.26 | 58.27 | 79.74 | 89.03 | 58.35 | 5.49 | 14 |
| MNv3 | 1.91 | 4.06 | 56.96 | 78.34 | 88.12 | 57.17 | 3.16 | 14 |

### Emoção por classe (%), AffectNet teste

| Emoção | n | Precisão Base | Precisão +Aug | Precisão +Aug+LS | Precisão +Aug+LS w0.5 | Precisão MNv3 | Recall Base | Recall +Aug | Recall +Aug+LS | Recall +Aug+LS w0.5 | Recall MNv3 | F1 Base | F1 +Aug | F1 +Aug+LS | F1 +Aug+LS w0.5 | F1 MNv3 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Anger | 400 | 43.9 | 53.2 | 52.3 | 55.4 | 48.7 | 60.8 | 54.5 | 58.0 | 56.2 | 51.2 | 51.0 | 53.8 | 55.0 | 55.8 | 49.9 |
| Disgust | 400 | 52.8 | 59.7 | 64.7 | 60.1 | 60.7 | 61.3 | 56.8 | 52.8 | 53.8 | 55.5 | 56.7 | 58.2 | 58.1 | 56.7 | 58.0 |
| Fear | 400 | 62.9 | 63.3 | 63.3 | 64.4 | 69.2 | 66.2 | 63.5 | 63.0 | 64.8 | 60.0 | 64.6 | 63.4 | 63.2 | 64.6 | 64.3 |
| Happy | 400 | 74.6 | 73.7 | 74.8 | 74.2 | 72.8 | 72.5 | 70.8 | 71.2 | 72.0 | 71.0 | 73.5 | 72.2 | 73.0 | 73.1 | 71.9 |
| Sad | 400 | 54.0 | 60.6 | 54.6 | 57.0 | 59.2 | 50.5 | 57.8 | 65.5 | 56.0 | 56.5 | 52.2 | 59.2 | 59.5 | 56.5 | 57.8 |
| Surprise | 399 | 62.9 | 54.0 | 53.1 | 57.3 | 54.6 | 47.1 | 54.6 | 55.6 | 57.1 | 59.9 | 53.9 | 54.3 | 54.3 | 57.2 | 57.1 |
| Neutral | 400 | 47.0 | 44.6 | 46.2 | 46.1 | 42.3 | 42.5 | 50.2 | 47.5 | 50.7 | 48.0 | 44.6 | 47.2 | 46.9 | 48.3 | 45.0 |
| Contempt | 400 | 57.3 | 54.6 | 57.8 | 53.6 | 53.4 | 48.2 | 53.0 | 49.2 | 55.5 | 53.5 | 52.4 | 53.8 | 53.2 | 54.5 | 53.4 |
| Média (macro) | 3199 | 56.9 | 58.0 | 58.3 | 58.5 | 57.6 | 56.1 | 57.6 | 57.9 | 58.3 | 57.0 | 56.1 | 57.8 | 57.9 | 58.4 | 57.2 |

### Emoção: 5 principais confusões (real → prevista, % da classe real)

| # | Base | +Aug | +Aug+LS | +Aug+LS w0.5 | MNv3 |
|---|---|---|---|---|---|
| 1 | Neutral → Anger (20.2%) | Disgust → Anger (16.8%) | Disgust → Anger (18.8%) | Happy → Contempt (17.2%) | Fear → Surprise (17.5%) |
| 2 | Surprise → Fear (18.8%) | Contempt → Neutral (16.5%) | Surprise → Fear (17.3%) | Disgust → Anger (17.0%) | Neutral → Contempt (16.8%) |
| 3 | Disgust → Anger (18.0%) | Happy → Contempt (15.8%) | Contempt → Neutral (15.2%) | Neutral → Contempt (15.5%) | Disgust → Anger (15.2%) |
| 4 | Anger → Disgust (16.0%) | Surprise → Fear (15.5%) | Happy → Contempt (14.5%) | Fear → Surprise (14.2%) | Happy → Contempt (15.0%) |
| 5 | Sad → Anger (15.5%) | Sad → Neutral (15.5%) | Neutral → Sad (14.5%) | Contempt → Neutral (14.2%) | Sad → Neutral (14.2%) |
