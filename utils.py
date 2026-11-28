# funções compartilhadas pelos notebooks do trabalho (preparação, tentativas e comparação)

import os
import glob
import time

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.feature_selection import VarianceThreshold
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# semente única 
SEED = 42

TARGET = "Cover_Type"
ID = "Id"
METRICA = "accuracy"  # métrica oficial do desafio

NUM_COLS = ["Elevation", "Aspect", "Slope",
            "Horizontal_Distance_To_Hydrology", "Vertical_Distance_To_Hydrology",
            "Horizontal_Distance_To_Roadways",
            "Hillshade_9am", "Hillshade_Noon", "Hillshade_3pm",
            "Horizontal_Distance_To_Fire_Points"]
WILD_COLS = [f"Wilderness_Area{i}" for i in range(1, 5)]
SOIL_COLS = [f"Soil_Type{i}" for i in range(1, 41)]
FEATURES = NUM_COLS + WILD_COLS + SOIL_COLS

# atributos criados pela engenharia de atributos
NOVOS_ATRIBUTOS = ["Aspect_sin", "Aspect_cos", "Distancia_Hidrologia", "Elevacao_Hidrologia"]

# numéricos contínuos depois da engenharia de atributos (Aspect é substituído por seno e cosseno)
NUM_COLS_FE = [c for c in NUM_COLS if c != "Aspect"] + NOVOS_ATRIBUTOS

RESULTADOS_DIR = "resultados"
SUBMISSOES_DIR = "submissoes"

# Dados
def achar_arquivo(nome):
    # procura o arquivo em FOREST_DATA_DIR, /kaggle/input ou data/ (inclusive em subpastas)
    bases = [os.environ.get("FOREST_DATA_DIR", ""), "/kaggle/input", "data"]
    for base in bases:
        if base and os.path.isdir(base):
            achados = glob.glob(os.path.join(base, "**", nome), recursive=True)
            if achados:
                return sorted(achados)[0]
    raise FileNotFoundError(f"{nome} não encontrado em {bases}")


def carregar_dados():
    # retorna X (atributos do treino), y (alvo), X_teste e os Ids do teste
    train = pd.read_csv(achar_arquivo("train.csv"))
    test = pd.read_csv(achar_arquivo("test.csv"))
    X = train[FEATURES]
    y = train[TARGET]
    X_teste = test[FEATURES]
    ids_teste = test[ID]
    return X, y, X_teste, ids_teste

# Preparação
class EngenhariaAtributos(BaseEstimator, TransformerMixin):
    """
    cria os novos atributos definidos a partir da EDA

    - Aspect_sin e Aspect_cos: Aspect é um ângulo (0° = 360°), seno e cosseno removem a
      descontinuidade artificial entre 359° e 0°
    - Distancia_Hidrologia: distância em linha reta até a água, combinando as distâncias
      horizontal e vertical
    - Elevacao_Hidrologia: altitude da fonte de água mais próxima (Elevation menos a distância
      vertical), combina o atributo mais informativo com a posição relativa à água

    todas as contas usam apenas a própria linha, sem nenhuma estatística aprendida dos dados,
    por isso não há risco de vazamento
    """

    def fit(self, X, y=None):
        # nada a aprender, o transformador não depende dos dados de treino
        return self

    def transform(self, X):
        X = X.copy()
        rad = np.deg2rad(X["Aspect"])
        X["Aspect_sin"] = np.sin(rad)
        X["Aspect_cos"] = np.cos(rad)
        X["Distancia_Hidrologia"] = np.hypot(X["Horizontal_Distance_To_Hydrology"],
                                             X["Vertical_Distance_To_Hydrology"])
        X["Elevacao_Hidrologia"] = X["Elevation"] - X["Vertical_Distance_To_Hydrology"]
        return X.drop(columns="Aspect")

    def get_feature_names_out(self, input_features=None):
        base = [c for c in (input_features if input_features is not None else FEATURES) if c != "Aspect"]
        return np.array(base + NOVOS_ATRIBUTOS, dtype=object)


def montar_preprocessador(escalar):
    """
    monta o pré-processamento usado por todas as técnicas

    - escalar=True padroniza os numéricos contínuos (média 0, desvio 1), necessário para modelos
    baseados em distância ou gradiente (regressão logística, k-NN, SVM, redes neurais)
    - escalar=False mantém as escalas originais, suficiente para árvores e ensembles de árvores

    por ficar dentro de um Pipeline, tudo que é aprendido (médias, desvios, colunas constantes)
    é ajustado apenas com os dados de treino de cada fold
    """
    passos = [("engenharia", EngenhariaAtributos())]
    if escalar:
        # padroniza só os contínuos, os binários (one-hot) passam sem alteração
        passos.append(("escala", ColumnTransformer(
            [("num", StandardScaler(), NUM_COLS_FE)],
            remainder="passthrough", verbose_feature_names_out=False)))
    # remove colunas constantes no treino do fold (ex.: tipos de solo sem nenhum exemplo)
    passos.append(("sem_constantes", VarianceThreshold(threshold=0.0)))
    return Pipeline(passos).set_output(transform="pandas")

# Protocolo de avaliação
def criar_cv():
    # validação cruzada estratificada com 5 folds, embaralhada e com semente fixa
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)


def avaliar(modelo, X, y, nome):
    # avalia o modelo com o protocolo único (mesmos folds e mesma métrica para todas as técnicas)
    # retorna um dicionário com acurácia média e desvio no treino e na validação, e o tempo de treino
    
    inicio = time.perf_counter()
    cv = cross_validate(modelo, X, y, cv=criar_cv(), scoring=METRICA,
                        return_train_score=True, n_jobs=-1)
    resultado = {
        "tecnica": nome,
        "acc_treino_media": cv["train_score"].mean(),
        "acc_treino_desvio": cv["train_score"].std(),
        "acc_validacao_media": cv["test_score"].mean(),
        "acc_validacao_desvio": cv["test_score"].std(),
        "tempo_treino_por_fold_s": cv["fit_time"].mean(),
        "tempo_total_cv_s": time.perf_counter() - inicio,
    }
    return resultado


def registrar_resultado(resultado, kaggle_publico=None, kaggle_privado=None):
    """
    grava o resultado em resultados/resultados_cv.csv (uma linha por técnica)
    as pontuações do Kaggle são preenchidas depois da submissão
    se a técnica já existir no arquivo, a linha é substituída
    """
    os.makedirs(RESULTADOS_DIR, exist_ok=True)
    caminho = os.path.join(RESULTADOS_DIR, "resultados_cv.csv")
    linha = dict(resultado, kaggle_publico=kaggle_publico, kaggle_privado=kaggle_privado)
    if os.path.exists(caminho):
        tabela = pd.read_csv(caminho)
        tabela = tabela[tabela["tecnica"] != linha["tecnica"]]
        tabela = pd.concat([tabela, pd.DataFrame([linha])], ignore_index=True)
    else:
        tabela = pd.DataFrame([linha])
    tabela.to_csv(caminho, index=False)
    return tabela


def salvar_submissao(modelo, X, y, X_teste, ids_teste, nome_arquivo):
    """
    treina o modelo com todo o treino, prevê o teste e grava o arquivo no formato do Kaggle
    (colunas Id e Cover_Type)
    """
    os.makedirs(SUBMISSOES_DIR, exist_ok=True)
    modelo.fit(X, y)
    previsao = modelo.predict(X_teste)
    sub = pd.DataFrame({ID: ids_teste, TARGET: previsao.astype(int)})
    caminho = os.path.join(SUBMISSOES_DIR, nome_arquivo)
    sub.to_csv(caminho, index=False)
    print("submissão salva:", caminho, "| linhas:", len(sub))
    return caminho