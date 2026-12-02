# Forest Cover Type Prediction

Trabalho prático de Machine Learning: desafio Kaggle
[Forest Cover Type Prediction](https://www.kaggle.com/competitions/forest-cover-type-prediction)
(classificação multiclasse, 7 classes, métrica oficial: **acurácia**, submissão tardia).

## Estrutura

```
kaggle-forest-cover-type/
├── 01_eda.ipynb            # etapa 1: análise exploratória
├── 02_preparacao.ipynb     # etapa 2: preparação, protocolo de avaliação e baseline
├── 03_tentativas.ipynb     # etapa 3: regressão logística, Random Forest e k-NN
├── 04_comparacao.ipynb     # etapa 4: comparação das técnicas
├── utils.py                # funções compartilhadas pelos notebooks
├── figures/                # figuras geradas pelos notebooks
├── resultados/             # tabelas de resultados (CSV)
├── submissoes/             # arquivos de submissão do Kaggle (não versionado)
├── data/                   # dados do Kaggle (não versionado)
│   ├── train.csv
│   └── test.csv
├── requirements.txt
└── README.md
```

## Dados

Os dados **não** estão no repositório. Para obtê-los:

1. Entrar no Kaggle, abrir a página do desafio e aceitar as regras.
2. Acessar a página do desafio: [Forest Cover Type Prediction](https://www.kaggle.com/competitions/forest-cover-type-prediction).
3. Colocar os arquivos na pasta `data/`, na raiz  e descompactá-los
   Cara usaos arquivos a, defina a variável de ambiente `FOREST_DATA_DIR`.

## Como executar (VS Code)

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate

# Linux/macOS:  
source .venv/bin/activ

pip install -r r
equirements.txt
```

Abra os notebooks em qualquer ambiente compatível com Jupyter e execute todas as células, na ordem da tabela abaixo:

- VS Code: com as extensões Python e Jupyter, escolha o `.venv` como kernel e use **Run All**.
- JupyterLab / Jupyter Notebook: `pip install jupyterlab` e depois `jupyter lab`, na raiz do projeto.
- Linha de comando: `pip install nbconvert` e depois `jupyter nbconvert --to notebook --execute --inplace 01_eda.ipynb`.

O notebook deve ser executado com a raiz do projeto como diretório de trabalho, para que data/ e figures/ sejam encontrados.

## Ordem de execução

| # | Arquivo                 | O que faz                                                   | Saídas                                                                                |
| - | ----------------------- | ----------------------------------------------------------- | -------------------------------------------------------------------------------------- |
| 1 | `01_eda.ipynb`        | Análise exploratória                                      | `figures/01` a `04`, `figures/resumo_eda.csv`                                    |
| 2 | `02_preparacao.ipynb` | Preparação dos dados, protocolo de avaliação e baseline | `resultados/resultados_cv.csv`                                                       |
| 3 | `03_tentativas.ipynb` | Ajuste, avaliação e submissão das três técnicas        | `figures/05` a `07`, `resultados/`, `submissoes/`                              |
| 4 | `04_comparacao.ipynb` | Comparação entre treino, validação e Kaggle             | `figures/08`, `resultados/comparacao.csv`, `resultados/acuracia_reponderada.csv` |

O notebook 03 leva de 10 a 25 minutos, conforme o computador. A etapa mais lenta é a previsão do
k-NN nas cerca de 566 mil linhas do teste.

As pontuações do Kaggle usadas no notebook 04 foram copiadas da página de cada submissão.

Semente fixa em todo o código: `SEED = 42`.
