"""Treina e avalia a árvore de decisão do Credit Risk Dataset."""

import argparse
from fractions import Fraction
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree

#Divisão entre variáveis target, categoricas e numericas
ALVO = "loan_status"
CATEGORICAS = [
    "person_home_ownership",
    "loan_intent",
    "loan_grade",
    "cb_person_default_on_file",
]
NUMERICAS = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
]


def treinar(caminho_dataset: Path, caminho_modelo: Path, profundidade: int) -> None:
    dados = pd.read_csv(caminho_dataset)
    colunas_esperadas = [*CATEGORICAS, *NUMERICAS, ALVO]
    faltantes = [coluna for coluna in colunas_esperadas if coluna not in dados]
    if faltantes:
        raise ValueError(f"Colunas ausentes no CSV: {', '.join(faltantes)}.")

    total = len(dados)
    dados = dados.dropna()
    alvo = dados[ALVO]
    if set(alvo.unique()) != {0, 1}:
        raise ValueError("Após a limpeza, loan_status deve conter as classes 0 e 1.")

    atributos = dados[CATEGORICAS + NUMERICAS].copy()
    atributos[NUMERICAS] = atributos[NUMERICAS].apply(pd.to_numeric)
    if not np.isfinite(atributos[NUMERICAS].to_numpy(dtype=float)).all():
        raise ValueError("Os atributos numéricos do CSV devem ser finitos.")
    renda_positiva = atributos["person_income"] > 0
    pares = atributos.loc[renda_positiva, ["loan_amnt", "person_income"]]
    proporcoes = [
        Fraction(str(valor)) / Fraction(str(renda))
        for valor, renda in pares.itertuples(index=False, name=None)
    ]
    # A árvore recebe a mesma razão usada nas consultas, sem o arredondamento do CSV.
    atributos.loc[renda_positiva, "loan_percent_income"] = list(map(float, proporcoes))
    x_treino, x_teste, y_treino, y_teste = train_test_split(
        atributos, alvo, test_size=0.2, random_state=42, stratify=alvo
    )
    preprocessamento = ColumnTransformer(
        [
            ("categoricas", OneHotEncoder(handle_unknown="ignore"), CATEGORICAS),
            ("numericas", "passthrough", NUMERICAS),
        ]
    )
    arvore = DecisionTreeClassifier(max_depth=profundidade, random_state=42)
    modelo = Pipeline([("preprocessamento", preprocessamento), ("arvore", arvore)])
    modelo.fit(x_treino, y_treino)
    modelo.dominios_categoricos_ = {
        nome: sorted({str(valor) for valor in atributos[nome]}) for nome in CATEGORICAS
    }
    modelo.limites_numericos_ = {
        nome: (0, str(max(0, atributos[nome].max()))) for nome in NUMERICAS
    }
    valor_minimo = atributos.loc[atributos["loan_amnt"] > 0, "loan_amnt"].min()
    if pd.isna(valor_minimo):
        raise ValueError("O CSV deve conter valores de empréstimo positivos.")
    modelo.limites_numericos_["loan_amnt"] = (
        str(valor_minimo), modelo.limites_numericos_["loan_amnt"][1]
    )
    teto_proporcao = Fraction(modelo.limites_numericos_["loan_percent_income"][1])
    teto_proporcao = max(teto_proporcao, max(proporcoes, default=0))
    modelo.limites_numericos_["loan_percent_income"] = (0, str(teto_proporcao))
    previsoes = modelo.predict(x_teste)

    print(f"Registros removidos por valores ausentes: {total - len(dados)}")
    print(f"Registros de treino: {len(x_treino)} | Registros de teste: {len(x_teste)}")
    print(f"Profundidade da árvore: {arvore.get_depth()} (limite: {profundidade})")
    print(f"Acurácia no teste: {accuracy_score(y_teste, previsoes):.2%}")
    print("Matriz de confusão (classes 0 e 1):")
    print(confusion_matrix(y_teste, previsoes, labels=[0, 1]))
    print(classification_report(y_teste, previsoes, labels=[0, 1], zero_division=0))

    joblib.dump(modelo, caminho_modelo)
    print(f"Modelo e pré-processamento salvos em {caminho_modelo}")

    from matplotlib import pyplot as plt

    campos = [
        nome.split("__", 1)[1] for nome in preprocessamento.get_feature_names_out()
    ]
    _, eixo = plt.subplots(figsize=(20, 9), layout="constrained")
    plot_tree(
        arvore,
        feature_names=campos,
        class_names=["Aprovado", "Negado"],
        filled=True,
        rounded=True,
        impurity=False,
        precision=4,
        fontsize=8,
        ax=eixo,
    )
    eixo.set_title("Árvore de decisão de crédito", fontsize=18, pad=16)
    plt.show()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="caminho para o dataset em CSV")
    parser.add_argument(
        "--profundidade", type=int, default=4, help="profundidade máxima (padrão: 4)"
    )
    parser.add_argument(
        "--saida",
        type=Path,
        default=Path("modelo_arvore.joblib"),
        help="caminho para salvar o modelo (padrão: modelo_arvore.joblib)",
    )
    args = parser.parse_args()
    if args.profundidade < 1:
        parser.error("--profundidade deve ser maior ou igual a 1")
    if args.saida.resolve() == args.dataset.resolve():
        parser.error("--saida deve indicar um arquivo diferente do dataset")
    try:
        treinar(args.dataset, args.saida, args.profundidade)
    except (OSError, ValueError) as erro:
        parser.exit(1, f"Erro no treinamento: {erro}\n")


if __name__ == "__main__":
    main()
