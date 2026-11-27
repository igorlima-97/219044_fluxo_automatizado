# Relatório comparativo de desempenho dos modelos

**Dataset:** UCS Oil and Gas Well  
**Variável-alvo:** UCS (Mpa)  
**Amostras / atributos:** 195 / 5  
**Validação:** 5-fold repetida 5 vezes; sementes: `[42, 43, 44, 45, 46]`  
**Arquivo de entrada:** `run_models_results.json`  
**Gerado em (UTC):** 2026-11-27 14:27:34

## Resumo executivo

O índice composto, definido como média igualmente ponderada de utilidades para R², RMSE e MAPE, classificou **Random Forest** em primeiro lugar na média dos folds. A tabela apresenta também as métricas originais; R² é melhor quanto maior, enquanto RMSE e MAPE são melhores quanto menores. A classificação composta é relativa aos modelos e folds avaliados e não deve ser interpretada como uma medida absoluta ou universal de qualidade.

## Modelos avaliados

- **KNN (k=5)**: StandardScaler + KNeighborsRegressor(n_neighbors=5, weights=distance)
- **Regressão linear**: sklearn LinearRegression
- **Random Forest**: RandomForestRegressor(n_estimators=300)
- **SVR (RBF)**: StandardScaler + SVR(RBF, C=1.0, epsilon=0.1); regression equivalent of SVC

Para um alvo contínuo, o modelo de máquinas de vetores de suporte foi avaliado como **SVR** (regressão), e não SVC de classificação.

## Desempenho por modelo

Valores reportados como média ± desvio-padrão dos 25 resultados de fold por modelo. Os folds são reutilizados entre repetições; portanto, estes desvios são descritivos, não erros-padrão de observações independentes.

| Modelo           | R² (média ± DP)   | RMSE (média ± DP)   | MAPE % (média ± DP)   | Índice composto /100 (média ± DP)   |   Folds |
|:-----------------|:------------------|:--------------------|:----------------------|:------------------------------------|--------:|
| KNN (k=5)        | 0.7184 ± 0.0701   | 1.8371 ± 0.1621     | 5.187 ± 0.683         | 86.30 ± 4.90                        |      25 |
| Regressão linear | 0.7333 ± 0.0554   | 1.7952 ± 0.1497     | 5.198 ± 0.537         | 87.37 ± 4.17                        |      25 |
| Random Forest    | 0.7311 ± 0.0632   | 1.7993 ± 0.1782     | 5.108 ± 0.590         | 87.84 ± 4.35                        |      25 |
| SVR (RBF)        | 0.7100 ± 0.0576   | 1.8741 ± 0.1533     | 5.309 ± 0.590         | 84.62 ± 4.11                        |      25 |

### Intervalo bootstrap do índice composto

IC percentil de 95% calculado por bootstrap pareado sobre as médias por repetição (5,000 reamostragens; semente 2026). Com apenas 5 repetições, os intervalos devem ser interpretados com cautela.

| Modelo           |   Média | IC bootstrap 95%   |
|:-----------------|--------:|:-------------------|
| KNN (k=5)        |   86.3  | [84.39, 88.21]     |
| Regressão linear |   87.37 | [86.30, 88.23]     |
| Random Forest    |   87.84 | [87.42, 88.21]     |
| SVR (RBF)        |   84.62 | [84.06, 85.21]     |

## Comparações estatísticas

O teste omnibus de Friedman foi aplicado às médias dos folds dentro de cada repetição, de modo que as cinco repetições — e não os 25 folds correlacionados — formam os blocos pareados. Nos contrastes pós-hoc, o teste de Wilcoxon pareado bilateral foi aplicado às médias por repetição; os p-valores foram corrigidos pelo método de Holm **separadamente para cada métrica**.

| Métrica         | Teste       |   Estatística |   p-valor |   n (repetições) | Observação   |
|:----------------|:------------|--------------:|----------:|-----------------:|:-------------|
| R²              | Friedman χ² |          7.8  |     0,050 |                5 |              |
| RMSE            | Friedman χ² |          8.28 |     0,041 |                5 |              |
| MAPE (%)        | Friedman χ² |          6.12 |     0,106 |                5 |              |
| Índice composto | Friedman χ² |          6.36 |     0,095 |                5 |              |

### Contrastes pós-hoc (Wilcoxon pareado; Holm)

| Métrica         | Comparação pareada                 |   Diferença média A−B |     p |   p Holm | Significativo (α=0,05)   |
|:----------------|:-----------------------------------|----------------------:|------:|---------:|:-------------------------|
| R²              | KNN (k=5) vs. Regressão linear     |               -0.0149 | 0,125 |    0,500 | Não                      |
| R²              | KNN (k=5) vs. Random Forest        |               -0.0128 | 0,312 |    0,938 | Não                      |
| R²              | KNN (k=5) vs. SVR (RBF)            |                0.0083 | 0,312 |    0,938 | Não                      |
| R²              | Regressão linear vs. Random Forest |                0.0022 | 0,438 |    0,938 | Não                      |
| R²              | Regressão linear vs. SVR (RBF)     |                0.0233 | 0,062 |    0,375 | Não                      |
| R²              | Random Forest vs. SVR (RBF)        |                0.0211 | 0,062 |    0,375 | Não                      |
| RMSE            | KNN (k=5) vs. Regressão linear     |                0.042  | 0,188 |    0,750 | Não                      |
| RMSE            | KNN (k=5) vs. Random Forest        |                0.0378 | 0,188 |    0,750 | Não                      |
| RMSE            | KNN (k=5) vs. SVR (RBF)            |               -0.037  | 0,312 |    0,750 | Não                      |
| RMSE            | Regressão linear vs. Random Forest |               -0.0041 | 0,812 |    0,812 | Não                      |
| RMSE            | Regressão linear vs. SVR (RBF)     |               -0.0789 | 0,062 |    0,375 | Não                      |
| RMSE            | Random Forest vs. SVR (RBF)        |               -0.0748 | 0,062 |    0,375 | Não                      |
| MAPE (%)        | KNN (k=5) vs. Regressão linear     |               -0.011  | 1,000 |    1,000 | Não                      |
| MAPE (%)        | KNN (k=5) vs. Random Forest        |                0.0791 | 0,625 |    1,000 | Não                      |
| MAPE (%)        | KNN (k=5) vs. SVR (RBF)            |               -0.1224 | 0,312 |    0,938 | Não                      |
| MAPE (%)        | Regressão linear vs. Random Forest |                0.0902 | 0,125 |    0,500 | Não                      |
| MAPE (%)        | Regressão linear vs. SVR (RBF)     |               -0.1114 | 0,062 |    0,375 | Não                      |
| MAPE (%)        | Random Forest vs. SVR (RBF)        |               -0.2016 | 0,062 |    0,375 | Não                      |
| Índice composto | KNN (k=5) vs. Regressão linear     |               -1.0683 | 0,625 |    1,000 | Não                      |
| Índice composto | KNN (k=5) vs. Random Forest        |               -1.5333 | 0,312 |    1,000 | Não                      |
| Índice composto | KNN (k=5) vs. SVR (RBF)            |                1.6782 | 0,312 |    1,000 | Não                      |
| Índice composto | Regressão linear vs. Random Forest |               -0.465  | 0,438 |    1,000 | Não                      |
| Índice composto | Regressão linear vs. SVR (RBF)     |                2.7465 | 0,062 |    0,375 | Não                      |
| Índice composto | Random Forest vs. SVR (RBF)        |                3.2115 | 0,062 |    0,375 | Não                      |

**Limitação inferencial:** há somente 5 unidades pareadas (repetições). O baixo número limita o poder estatístico; a ausência de significância não demonstra equivalência. A validação cruzada repetida também não torna os resultados completamente independentes. Interprete os testes como evidência exploratória, junto com os tamanhos e a consistência das diferenças.

## Figuras

![metric distributions](metric_distributions.png)

![composite score](composite_score.png)

![relative performance heatmap](relative_performance_heatmap.png)

## Definição do índice composto

Para cada par repetição-fold, o escore varia de 0 a 100 e combina pesos iguais (1/3 cada):

1. **Utilidade de R²:** R² limitado ao intervalo [0, 1]; valores negativos recebem 0.
2. **Utilidade de RMSE:** menor RMSE observado entre os modelos no mesmo fold dividido pelo RMSE do modelo.
3. **Utilidade de MAPE:** menor MAPE observado entre os modelos no mesmo fold dividido pelo MAPE do modelo.

A fórmula é `100 × média(utilidade_R², utilidade_RMSE, utilidade_MAPE)`. Para erro zero, a utilidade é tratada como perfeita quando todos os modelos têm erro zero naquele fold. O método evita combinar diretamente grandezas em escalas distintas, mas depende do conjunto de modelos comparado. Os pesos iguais são uma escolha analítica explícita, não uma propriedade intrínseca dos algoritmos.

## Reprodutibilidade e escopo

- Entrada JSON lida integralmente; cada registro de fold e cada predição individual são preservados no arquivo de origem.
- Métricas analisadas: R², RMSE e MAPE; sem re-treinamento dos modelos.
- O relatório não altera os resultados nem recalcula previsões: resume os valores armazenados no JSON.
- Resultados baseados em sementes e configuração registrados no JSON de entrada.

---

**Nota editorial:** este relatório foi estruturado para apoiar revisão e edição para artigo. Verifique a descrição metodológica, as escolhas de métrica e as limitações antes de submissão científica.
