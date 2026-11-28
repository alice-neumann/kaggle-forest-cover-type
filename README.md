# Forest Cover Type Prediction

Trabalho prático de Machine Learning: desafio Kaggle
[Forest Cover Type Prediction](https://www.kaggle.com/competitions/forest-cover-type-prediction)
(classificação multiclasse, 7 classes, métrica oficial: **acurácia**, submissão tardia).

## Estrutura

```
kaggle-forest-cover-type/
├── 01_eda.ipynb                    # Etapa 1: análise exploratória
├── figures/                        # figuras e resumo gerados pelos notebooks
├── data/                           # dados do Kaggle (não versionado)
├── requirements.txt
└── README.md
```

## Dados

Os dados **não** estão no repositório. Para obtê-los:

1. Entrar no Kaggle, abrir a página do desafio e aceitar as regras.
2. Acessar a página do desafio: [Forest Cover Type Prediction](https://www.kaggle.com/competitions/forest-cover-type-prediction)dos).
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

| # | Arquivo           | O que faz                                          | Saídas                                       |
| - | ----------------- | -------------------------------------------------- | --------------------------------------------- |
| 1 | `01_eda`        | Análise exploratória                             | `figures/*.png`, `figures/resumo_eda.csv` |
| 2 | `02_preparacao` | Preparação, protocolo de avaliação e baseline | `resultados/resultados_csv.csv`             |

Semente fixa em todo o código: `SEED = 42`.
