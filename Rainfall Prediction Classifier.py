import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score,
)
import seaborn as sns


# -------------------------------------------------------------
# Funções utilitárias
# -------------------------------------------------------------
def date_to_season(date):
    """Mapeia a data para a estação do ano (hemisfério sul)."""
    month = date.month
    if (month == 12) or (month == 1) or (month == 2):
        return 'Summer'
    elif (month == 3) or (month == 4) or (month == 5):
        return 'Autumn'
    elif (month == 6) or (month == 7) or (month == 8):
        return 'Winter'
    elif (month == 9) or (month == 10) or (month == 11):
        return 'Spring'


def load_and_prepare_data() -> pd.DataFrame:
    """Carrega o dataset, aplica limpeza e engenharia de atributos básicas.

    Passos:
    - Lê os dados de clima da Austrália
    - Remove linhas com valores ausentes (dropna)
    - Renomeia colunas de chuva para evitar confusão (prevemos chuva "hoje")
    - Filtra apenas a região de Melbourne (3 localidades próximas)
    - Cria a coluna categórica 'Season' a partir de 'Date' e remove 'Date'
    """
    url = (
        "https://cf-courses-data.s3.us.cloud-object-storage.appdomain.cloud/_0eYOqji3unP1tDNKWZMjg/weatherAUS-2.csv"
    )
    df_local = pd.read_csv(url)

    # Remove linhas com qualquer NaN
    df_local = df_local.dropna()

    # Renomeia para que o alvo seja 'RainToday' (chuva hoje)
    df_local = df_local.rename(
        columns={
            'RainToday': 'RainYesterday',
            'RainTomorrow': 'RainToday',
        }
    )

    # Filtra localizações próximas de Melbourne
    df_local = df_local[df_local.Location.isin(['Melbourne', 'MelbourneAirport', 'Watsonia'])]

    # Cria estação a partir da data
    df_local['Date'] = pd.to_datetime(df_local['Date'])
    df_local['Season'] = df_local['Date'].apply(date_to_season)
    df_local = df_local.drop(columns=['Date'])

    return df_local


def detect_feature_types(X: pd.DataFrame):
    """Detecta automaticamente colunas numéricas e categóricas."""
    numeric_features = X.select_dtypes(include=['number']).columns.tolist()
    categorical_features = X.select_dtypes(include=['object', 'category']).columns.tolist()
    return numeric_features, categorical_features


def build_preprocessor(numeric_features, categorical_features) -> ColumnTransformer:
    """Cria o pré-processador para numéricos (StandardScaler) e categóricos (OneHot)."""
    numeric_transformer = Pipeline(steps=[('scaler', StandardScaler())])
    categorical_transformer = Pipeline(
        steps=[('onehot', OneHotEncoder(handle_unknown='ignore'))]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features),
        ]
    )
    return preprocessor


def train_random_forest(preprocessor, X_train, y_train, X_test, y_test, cv):
    """Treina RandomForest com GridSearchCV e retorna o modelo e métricas."""
    pipeline = Pipeline(
        steps=[
            ('preprocessor', preprocessor),
            ('classifier', RandomForestClassifier(random_state=42)),
        ]
    )

    param_grid = {
        'classifier__n_estimators': [50, 100],
        'classifier__max_depth': [None, 10, 20],
        'classifier__min_samples_split': [2, 5],
    }

    grid = GridSearchCV(
        pipeline,
        param_grid=param_grid,
        cv=cv,
        scoring='accuracy',
        verbose=2,
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)

    print("\n[RandomForest] Melhores parâmetros:", grid.best_params_)
    print("[RandomForest] Melhor acurácia (CV): {:.2f}".format(grid.best_score_))

    test_score = grid.score(X_test, y_test)
    print("[RandomForest] Acurácia no teste: {:.2f}".format(test_score))

    y_pred = grid.predict(X_test)
    print("\n[RandomForest] Classification Report:\n", classification_report(y_test, y_pred))

    # Matriz de confusão (salva e exibe)
    conf_matrix = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix)
    disp.plot(cmap='Blues')
    plt.title('Matriz de Confusão - RandomForest')
    plt.tight_layout()
    plt.savefig('confusion_matrix_rf.png', dpi=120)
    plt.show()

    return grid, y_pred


def plot_feature_importances_rf(grid, numeric_features, categorical_features):
    """Plota e salva as importâncias de atributos para o melhor RandomForest do grid."""
    # Nomes das features após transformação (numéricos mantêm nome; categóricos viram one-hot)
    cat_names = list(
        grid.best_estimator_['preprocessor']
        .named_transformers_['cat']
        .named_steps['onehot']
        .get_feature_names_out(categorical_features)
    )
    feature_names = numeric_features + cat_names

    importances = grid.best_estimator_['classifier'].feature_importances_

    importance_df = pd.DataFrame(
        {
            'Feature': feature_names,
            'Importance': importances,
        }
    ).sort_values(by='Importance', ascending=False)

    N = 20
    top_features = importance_df.head(N)

    plt.figure(figsize=(10, 6))
    plt.barh(top_features['Feature'], top_features['Importance'], color='skyblue')
    plt.gca().invert_yaxis()
    plt.title(f'Top {N} Atributos mais importantes (RandomForest)')
    plt.xlabel('Score de Importância')
    plt.tight_layout()
    plt.savefig('feature_importances_rf.png', dpi=120)
    plt.show()


def train_logistic_regression(preprocessor, X_train, y_train, X_test, y_test, cv):
    """Treina LogisticRegression com GridSearchCV e retorna o modelo e métricas."""
    pipeline = Pipeline(
        steps=[
            ('preprocessor', preprocessor),
            ('classifier', LogisticRegression(random_state=42, max_iter=1000)),
        ]
    )

    param_grid = {
        'classifier__solver': ['liblinear'],
        'classifier__penalty': ['l1', 'l2'],
        'classifier__class_weight': [None, 'balanced'],
    }

    grid = GridSearchCV(
        pipeline,
        param_grid=param_grid,
        cv=cv,
        scoring='accuracy',
        verbose=2,
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)

    print("\n[LogisticRegression] Melhores parâmetros:", grid.best_params_)
    print("[LogisticRegression] Melhor acurácia (CV): {:.2f}".format(grid.best_score_))

    test_score = grid.score(X_test, y_test)
    print("[LogisticRegression] Acurácia no teste: {:.2f}".format(test_score))

    y_pred = grid.predict(X_test)
    print("\n[LogisticRegression] Classification Report:\n", classification_report(y_test, y_pred))

    # Matriz de confusão (salva e exibe)
    conf_matrix = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix)
    disp.plot(cmap='Blues')
    plt.title('Matriz de Confusão - LogisticRegression')
    plt.tight_layout()
    plt.savefig('confusion_matrix_lr.png', dpi=120)
    plt.show()

    return grid, y_pred


def compute_tpr_yes(y_true, y_pred) -> float:
    """Computa o True Positive Rate (recall) da classe 'Yes'."""
    cm = confusion_matrix(y_true, y_pred, labels=['No', 'Yes'])
    tp = cm[1, 1]
    fn = cm[1, 0]
    return tp / (tp + fn) if (tp + fn) > 0 else float('nan')


def main():
    # 1) Carrega e prepara os dados
    df = load_and_prepare_data()

    # 2) Define X (features) e y (alvo)
    target_col = 'RainToday' if 'RainToday' in df.columns else 'RainTomorrow'
    X = df.drop(columns=[target_col], axis=1)
    y = df[target_col]

    # 3) Split de treino e teste com estratificação
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # 4) Detecta tipos e cria pré-processamento
    numeric_features, categorical_features = detect_feature_types(X_train)
    preprocessor = build_preprocessor(numeric_features, categorical_features)

    # 5) Cross-validation estratificada
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # 6) Treina e avalia RandomForest
    rf_grid, rf_pred = train_random_forest(preprocessor, X_train, y_train, X_test, y_test, cv)
    plot_feature_importances_rf(rf_grid, numeric_features, categorical_features)

    # 7) Treina e avalia LogisticRegression
    lr_grid, lr_pred = train_logistic_regression(preprocessor, X_train, y_train, X_test, y_test, cv)

    # 8) Comparação entre modelos (acurácia, número de acertos, TPR da classe 'Yes' para LR)
    n_test = len(y_test)
    acc_rf = accuracy_score(y_test, rf_pred)
    correct_rf = int((rf_pred == y_test).sum())

    acc_lr = accuracy_score(y_test, lr_pred)
    correct_lr = int((lr_pred == y_test).sum())
    tpr_lr = compute_tpr_yes(y_test, lr_pred)

    print("\nComparação de Modelos:")
    print(
        "- RandomForestClassifier: Accuracy = {:.2%} | Acertos = {}/{}".format(
            acc_rf, correct_rf, n_test
        )
    )
    print(
        "- LogisticRegression:  Accuracy = {:.2%} | Acertos = {}/{} | TPR(Yes) = {:.2%}".format(
            acc_lr, correct_lr, n_test, tpr_lr
        )
    )


if __name__ == "__main__":
    main()