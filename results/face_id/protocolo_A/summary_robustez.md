### Robustez a degradações sintéticas (protocolo A, limiar 0.262; 50 imagens de validação + teste; sem deteção = não reconhecido / impostor rejeitado)

| Fator | Nível | Deteção (%) | Sim. média | DIR (%) | Troca (%) | FPIR (%) |
|---|---|---|---|---|---|---|
| Resolução da cara | original | 100.0 | 0.754 | 98.0 | 0.0 | 2.0 |
| Resolução da cara | 112px | 100.0 | 0.758 | 98.0 | 0.0 | 2.0 |
| Resolução da cara | 64px | 100.0 | 0.756 | 98.0 | 0.0 | 4.0 |
| Resolução da cara | 48px | 100.0 | 0.751 | 98.0 | 0.0 | 4.0 |
| Resolução da cara | 32px | 100.0 | 0.730 | 98.0 | 0.0 | 8.0 |
| Resolução da cara | 24px | 100.0 | 0.684 | 96.0 | 0.0 | 8.0 |
| Resolução da cara | 16px | 100.0 | 0.577 | 98.0 | 0.0 | 4.0 |
| Resolução da cara | 12px | 100.0 | 0.472 | 96.0 | 0.0 | 0.0 |
| Iluminação (gama) | γ=0.3 | 100.0 | 0.738 | 98.0 | 0.0 | 2.0 |
| Iluminação (gama) | γ=0.5 | 100.0 | 0.750 | 98.0 | 0.0 | 8.0 |
| Iluminação (gama) | γ=1 | 100.0 | 0.754 | 98.0 | 0.0 | 2.0 |
| Iluminação (gama) | γ=2 | 100.0 | 0.748 | 98.0 | 0.0 | 2.0 |
| Iluminação (gama) | γ=3 | 100.0 | 0.733 | 98.0 | 0.0 | 4.0 |
| Iluminação (gama) | γ=4 | 100.0 | 0.712 | 98.0 | 0.0 | 4.0 |
| Oclusão | nenhuma | 100.0 | 0.754 | 98.0 | 0.0 | 2.0 |
| Oclusão | boca | 100.0 | 0.681 | 98.0 | 0.0 | 2.0 |
| Oclusão | olhos | 98.0 | 0.640 | 98.0 | 0.0 | 4.0 |
| Oclusão | máscara | 96.0 | 0.542 | 94.0 | 0.0 | 2.0 |
| Oclusão | metade lateral | 68.0 | 0.608 | 66.0 | 0.0 | 0.0 |
| Rotação no plano | 0° | 100.0 | 0.754 | 98.0 | 0.0 | 2.0 |
| Rotação no plano | 15° | 100.0 | 0.758 | 100.0 | 0.0 | 4.0 |
| Rotação no plano | 30° | 100.0 | 0.757 | 100.0 | 0.0 | 4.0 |
| Rotação no plano | 45° | 96.0 | 0.768 | 96.0 | 0.0 | 2.0 |
| Rotação no plano | 60° | 86.0 | 0.758 | 86.0 | 0.0 | 6.0 |
| Rotação no plano | 90° | 88.0 | 0.675 | 88.0 | 0.0 | 8.0 |

### Diversidade das imagens de inscrição, com o mesmo nº k por pessoa (teste, protocolo A; 1 pessoa(s) com ≤ 3 imagens de inscrição usam sempre todas)

| k | Diversidade | Índice div. | Amplitude rotação | Sim. própria | DIR (%) | FPIR (%) |
|---|---|---|---|---|---|---|
| 2 | pouca | 0.185 | 0.006 | 0.688 | 100.0 | 4.0 |
| 2 | aleatória | 0.367 | 0.107 | 0.713 | 100.0 | 4.4 |
| 2 | muita | 0.536 | 0.163 | 0.702 | 100.0 | 4.0 |
| 3 | pouca | 0.253 | 0.075 | 0.736 | 100.0 | 4.0 |
| 3 | aleatória | 0.372 | 0.161 | 0.736 | 100.0 | 5.3 |
| 3 | muita | 0.468 | 0.210 | 0.730 | 100.0 | 4.0 |
