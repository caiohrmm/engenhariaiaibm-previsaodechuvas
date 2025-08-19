## Rainfall Prediction Classifier

Projeto para classificação de ocorrência de chuva usando um pipeline de Machine Learning com validação cruzada e busca em grade (Grid Search). O fluxo contempla exploração e engenharia de atributos, treinamento, otimização de hiperparâmetros e avaliação por métricas e visualizações.

### Objetivos do laboratório
- **Explorar e realizar engenharia de atributos** em um conjunto de dados real
- **Construir um pipeline de classificação** e otimizá-lo com **GridSearchCV**
- **Avaliar o modelo** interpretando métricas e visualizações
- **Trocar o classificador** atualizando o pipeline
- **Usar hiperparâmetros apropriados** para a busca em cada classificador

### Requisitos
- Python 3.8+ e `pip`
- Sistemas testados: Windows, macOS e Linux

### Instalação (ambiente virtual recomendado)
Windows PowerShell:

```bash
python -m venv .venv
./.venv/Scripts/Activate.ps1
pip install -r requirements.txt
```

macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Execução
- Se estiver trabalhando em Notebook (Jupyter):
  - Caso necessário, instale o Jupyter: `pip install jupyter`
  - Inicie: `jupyter notebook`
  - Abra o notebook do laboratório e execute as células na ordem

- Se estiver usando o script Python deste repositório:

```bash
python "Rainfall Prediction Classifier.py"
```

Certifique-se de ajustar, no código/notebook, os caminhos para o dataset conforme sua organização local.

### Sobre o Projeto Final (Notebook → Script)
Este projeto reproduz, em script Python, os passos do notebook de classificação de chuva na Austrália (região de Melbourne):

- **Carga e preparação dos dados**:
  - Download do dataset público (WeatherAUS)
  - Remoção de nulos
  - Renomeio de `RainTomorrow` → `RainToday` (alvo) e `RainToday` → `RainYesterday`
  - Filtro para as localidades `Melbourne`, `MelbourneAirport`, `Watsonia`
  - Engenharia de atributo `Season` a partir de `Date` e remoção de `Date`
- **Divisão treino/teste** com estratificação do alvo
- **Pré-processamento**:
  - `StandardScaler` para numéricos
  - `OneHotEncoder` para categóricos (com `handle_unknown='ignore'`)
  - Composição via `ColumnTransformer`
- **Modelos e validação**:
  - `RandomForestClassifier` com `GridSearchCV` (n_estimators, max_depth, min_samples_split)
  - `LogisticRegression` com `GridSearchCV` (solver, penalty, class_weight)
  - `StratifiedKFold` para validação estratificada
  - Relatórios: `classification_report`, matriz de confusão e acurácia no teste
- **Importância de atributos (RF)**: gráfico com Top N e salvamento em `feature_importances_rf.png`
- **Comparação de modelos**:
  - Acurácia e número de acertos em teste
  - TPR (recall) da classe "Yes" para `LogisticRegression`

Saídas geradas ao rodar o script:
- `confusion_matrix_rf.png`, `confusion_matrix_lr.png` — matrizes de confusão
- `feature_importances_rf.png` — importâncias do RandomForest

### Estrutura do projeto
- `Rainfall Prediction Classifier.py`: script principal do classificador
- `requirements.txt`: dependências do projeto
- `README.md`: instruções e sumário do projeto

### Dicas rápidas de modelagem
- **Pipeline**: combine pré-processamento (por exemplo, `StandardScaler`) com o estimador (por exemplo, `LogisticRegression`, `RandomForestClassifier`, etc.).
- **GridSearchCV**: utilize um dicionário de hiperparâmetros com os nomes qualificados pelo passo do pipeline, por exemplo `clf__C`, `clf__n_estimators`.
- **Métricas**: use `classification_report`, matriz de confusão, e quando aplicável, ROC-AUC.
- **Reprodutibilidade**: defina `random_state=42` (ou similar) em modelos/estratificações que suportam essa opção.

### Dependências
As bibliotecas utilizadas estão listadas em `requirements.txt`:

- numpy
- pandas
- matplotlib
- scikit-learn
- seaborn



