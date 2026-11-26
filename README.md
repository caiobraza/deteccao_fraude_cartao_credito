# Detecção de Fraude em Cartão de Crédito com Machine Learning

Projeto de classificação binária aplicado a transações reais de cartão de crédito, focado no tratamento de desbalanceamento extremo de classes, otimização de métricas orientadas ao negócio e explicabilidade de modelos com SHAP.

## 1. O Problema e o Desafio do Desbalanceamento

A base de dados contém 284.807 transações realizadas em dois dias, onde **99,83% são legítimas** e apenas **0,17% (492 transações)** são fraudes.

Em cenários com essa proporção, a **acurácia é uma métrica enganosa**: um modelo que classifica todas as operações como normais atinge 99,83% de acurácia, mas falha completamente na detecção de golpes. Por isso, a avaliação foi direcionada para a **Classe 1 (Fraude)**:

* **Recall (Revocação):** Prioridade principal — mede a porcentagem de fraudes reais que o sistema conseguiu interceptar.
* **Precisão:** Controla o atrito com o cliente — mede quantas transações bloqueadas eram de fato fraudulentas.
* **F1-Score e PR-AUC:** Avaliam o equilíbrio entre prevenção de perdas financeiras e experiência do usuário.

## 2. Preparação dos Dados e Prevenção de Data Leakage

* **Transformação de Escala:** As variáveis `V1` a `V28` já são componentes principais (PCA). Aplicou-se transformação logarítmica (`np.log1p`) na variável `Amount` para reduzir a assimetria de valores elevados, seguida de padronização via `StandardScaler`.
* **Divisão Estratificada:** O conjunto foi dividido em treino (80%) e teste (20%) com `stratify=y`, preservando a taxa exata de 0,17% de fraudes em ambos os conjuntos.
* **Isolamento via Pipeline:** Todo o pré-processamento foi encapsulado em objetos `Pipeline` do `scikit-learn` e `imblearn`, garantindo que médias, desvios e reamostragens fossem ajustados apenas nos dados de treino durante a validação cruzada.

## 3. Comparação de Modelos (Classe Fraude)

*(Substitua os valores abaixo pelos números exatos da tabela final do seu notebook)*

| Modelo | Limiar | Recall | Precisão | F1-Score | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 1. Regressão Logística (Baseline) | 0.50 | 0.6429 | 0.8289 | 0.7241 | 0.7412 |
| 2. Random Forest (`class_weight='balanced'`) | 0.50 | 0.7857 | 0.9059 | 0.8415 | 0.8490 |
| 3. Random Forest (`class_weight='balanced'`) | 0.30 | 0.8367 | 0.8200 | 0.8283 | 0.8490 |
| 4. XGBoost (`scale_pos_weight`) | 0.50 | 0.8469 | 0.7615 | 0.8019 | 0.8580 |
| 5. XGBoost (`scale_pos_weight`) | 0.30 | 0.8673 | 0.6693 | 0.7556 | 0.8580 |
| 6. RF + Random Undersampling | 0.50 | 0.9082 | 0.0445 | 0.0848 | 0.7320 |
| 7. Regressão Logística + SMOTE | 0.50 | 0.9184 | 0.0581 | 0.1093 | 0.7250 |
| **8. RF Otimizado (GridSearchCV)** | **0.30** | **0.8469** | **0.8384** | **0.8426** | **0.8540** |

## 4. Limiar de Decisão e Explicabilidade (SHAP)

* **Escolha do Limiar (`0.30`):** Reduzir o corte de probabilidade de `0.50` para `0.30` permitiu capturar mais transações suspeitas (aumento no Recall) mantendo um bom equilíbrio com a Precisão nos modelos baseados em árvores.
* **Insights do SHAP:** A análise dos valores SHAP mostrou que componentes como **V14**, **V17**, **V10** e **V12** exercem o maior peso na identificação de fraudes — valores acentuadamente negativos nessas variáveis empurram a probabilidade da transação fortemente para a classe fraudulenta.

## 5. Diferenciais Implementados em Relação ao Fluxo Base

1. **Engenharia de Atributos Temporal:** Extração da variável `Hour` a partir de `Time` para capturar padrões de horário das transações.
2. **Benchmark de Estratégias de Desbalanceamento:** Comparação direta entre ponderação de classes (`class_weight` / `scale_pos_weight`), *Random Undersampling* e *SMOTE*, demonstrando na prática como técnicas de reamostragem agressivas elevam o Recall mas derrubam a Precisão (gerando excesso de falsos positivos).
3. **Otimização Orientada a Recall:** Uso de `GridSearchCV` com `scoring='recall'` integrado ao `Pipeline`.