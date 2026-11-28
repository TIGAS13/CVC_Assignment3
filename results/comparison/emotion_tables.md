### Emoção: resumo no AffectNet teste

| Modelo | Params (M) | Latência (ms) | Accuracy (%) | Top-2 (%) | Top-3 (%) | F1-macro (%) | ECE (%) | Época |
|---|---|---|---|---|---|---|---|---|
| R18 sem LS | 11.37 | 4.34 | 56.14 | 78.56 | 88.50 | 56.10 | 5.92 | 5 |
| R18 LS | 11.37 | 4.56 | 57.86 | 78.96 | 88.50 | 57.90 | 4.13 | 10 |

### Emoção por classe (%), AffectNet teste

| Emoção | n | Precisão R18 sem LS | Precisão R18 LS | Recall R18 sem LS | Recall R18 LS | F1 R18 sem LS | F1 R18 LS |
|---|---|---|---|---|---|---|---|
| Anger | 400 | 43.9 | 52.3 | 60.8 | 58.0 | 51.0 | 55.0 |
| Disgust | 400 | 52.8 | 64.7 | 61.3 | 52.8 | 56.7 | 58.1 |
| Fear | 400 | 62.9 | 63.3 | 66.2 | 63.0 | 64.6 | 63.2 |
| Happy | 400 | 74.6 | 74.8 | 72.5 | 71.2 | 73.5 | 73.0 |
| Sad | 400 | 54.0 | 54.6 | 50.5 | 65.5 | 52.2 | 59.5 |
| Surprise | 399 | 62.9 | 53.1 | 47.1 | 55.6 | 53.9 | 54.3 |
| Neutral | 400 | 47.0 | 46.2 | 42.5 | 47.5 | 44.6 | 46.9 |
| Contempt | 400 | 57.3 | 57.8 | 48.2 | 49.2 | 52.4 | 53.2 |
| Média (macro) | 3199 | 56.9 | 58.3 | 56.1 | 57.9 | 56.1 | 57.9 |

### Emoção: 5 principais confusões (real → prevista, % da classe real)

| # | R18 sem LS | R18 LS |
|---|---|---|
| 1 | Neutral → Anger (20.2%) | Disgust → Anger (18.8%) |
| 2 | Surprise → Fear (18.8%) | Surprise → Fear (17.3%) |
| 3 | Disgust → Anger (18.0%) | Contempt → Neutral (15.2%) |
| 4 | Anger → Disgust (16.0%) | Happy → Contempt (14.5%) |
| 5 | Sad → Anger (15.5%) | Neutral → Sad (14.5%) |
