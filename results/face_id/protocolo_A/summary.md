### Protocolo A: impostores reais (leave-one-person-out no face-identification). Limiar validado 0.262 (FPIR ≤ 1% na validação); valores em %

| Partição | Genuínos | Impostores | Rank-1 | DIR | FNIR | Troca | FPIR | Rejeição Unknown |
|---|---|---|---|---|---|---|---|---|
| Validação | 25 | 25 | 100.0 | 96.0 | 4.0 | 0.0 | 0.0 | 100.0 |
| Teste | 25 | 25 | 100.0 | 100.0 | 0.0 | 0.0 | 4.0 | 96.0 |

### Protocolo A: sensibilidade ao limiar, no teste (%)

| Limiar | DIR | Troca | FPIR |
|---|---|---|---|
| 0.162 | 100.0 | 0.0 | 64.0 |
| 0.212 | 100.0 | 0.0 | 32.0 |
| 0.262 (validado) | 100.0 | 0.0 | 4.0 |
| 0.312 | 100.0 | 0.0 | 0.0 |
| 0.362 | 100.0 | 0.0 | 0.0 |

### Protocolo A: genuínos por identidade, no teste (%)

| Identidade | n | Rank-1 | DIR |
|---|---|---|---|
| Pessoa A | 2 | 100.0 | 100.0 |
| Pessoa B | 3 | 100.0 | 100.0 |
| Pessoa C | 6 | 100.0 | 100.0 |
| Pessoa D | 6 | 100.0 | 100.0 |
| Pessoa E | 1 | 100.0 | 100.0 |
| Pessoa F | 7 | 100.0 | 100.0 |

### Protocolo A: cada pessoa como desconhecida (galeria sem ela), validação + teste

| Desconhecida | n | Sim. máx. média | Sim. máx. | Aceite como (mais frequente) | FPIR (%) |
|---|---|---|---|---|---|
| Pessoa A | 4 | 0.198 | 0.246 | Pessoa C | 0.0 |
| Pessoa B | 6 | 0.204 | 0.258 | Pessoa A | 0.0 |
| Pessoa C | 12 | 0.236 | 0.309 | Pessoa A | 8.3 |
| Pessoa D | 12 | 0.152 | 0.202 | Pessoa C | 0.0 |
| Pessoa E | 2 | 0.115 | 0.151 | Pessoa B | 0.0 |
| Pessoa F | 14 | 0.142 | 0.194 | Pessoa B | 0.0 |

### Protocolo A: efeito das condições (tercis; genuínos de validação + teste)

| Fator | Tercil | Intervalo | n | Similaridade média | DIR (%) |
|---|---|---|---|---|---|
| Tamanho | baixo | 68.68–315.22 | 17 | 0.677 | 94.1 |
| Tamanho | médio | 318.22–365.09 | 16 | 0.779 | 100.0 |
| Tamanho | alto | 384.12–684.94 | 17 | 0.807 | 100.0 |
| Rotação | baixo | 0.00–0.02 | 17 | 0.810 | 100.0 |
| Rotação | médio | 0.02–0.23 | 16 | 0.756 | 93.8 |
| Rotação | alto | 0.25–0.29 | 17 | 0.696 | 100.0 |
| Brilho | baixo | 87.13–110.60 | 17 | 0.727 | 94.1 |
| Brilho | médio | 112.26–118.83 | 16 | 0.741 | 100.0 |
| Brilho | alto | 118.89–138.66 | 17 | 0.793 | 100.0 |

### Protocolo A: efeito do número de imagens de inscrição (teste, média de 30 sorteios; %)

| k | Rank-1 | DIR | FPIR |
|---|---|---|---|
| 1 | 100.0 | 100.0 | 0.4 |
| 2 | 100.0 | 100.0 | 5.3 |
| 3 | 100.0 | 100.0 | 4.4 |
| 4 | 100.0 | 100.0 | 5.5 |
| 5 | 100.0 | 100.0 | 4.1 |
| 6 | 100.0 | 100.0 | 4.7 |
| 7 | 100.0 | 100.0 | 4.5 |
| 8 | 100.0 | 100.0 | 4.1 |
| 9 | 100.0 | 100.0 | 4.7 |
| 10 | 100.0 | 100.0 | 4.0 |
| 11 | 100.0 | 100.0 | 4.0 |
