"""Converte o modelo treinado em implicações do Z3, uma por folha."""

import argparse
from fractions import Fraction
from pathlib import Path

import joblib
import numpy as np
import z3
from sklearn.tree import _tree


CAMPOS = {
    "person_age": "idade em anos",
    "person_income": "renda anual",
    "person_home_ownership": "situação de moradia",
    "person_emp_length": "tempo de emprego em anos",
    "loan_intent": "finalidade do empréstimo",
    "loan_grade": "grau de risco do empréstimo",
    "loan_amnt": "valor solicitado",
    "loan_int_rate": "taxa de juros em pontos percentuais",
    "loan_percent_income": "proporção do empréstimo sobre a renda (0,25 para 25%)",
    "cb_person_default_on_file": "histórico de inadimplência (Y para sim, N para não)",
    "cb_person_cred_hist_length": "tempo de histórico de crédito em anos",
}


def dominios_modelo(modelo):
    preprocessamento = modelo.named_steps["preprocessamento"]
    _, encoder, categoricas = next(
        item for item in preprocessamento.transformers_ if item[0] == "categoricas"
    )
    _, _, numericas = next(
        item for item in preprocessamento.transformers_ if item[0] == "numericas"
    )
    categorias = getattr(modelo, "dominios_categoricos_", None)
    if categorias is None:
        categorias = {
            nome: [str(valor) for valor in valores]
            for nome, valores in zip(categoricas, encoder.categories_)
        }
    limites = getattr(modelo, "limites_numericos_", None)
    if limites is None:
        # Modelos anteriores não registravam os máximos observados no CSV.
        teto = str(Fraction(float(np.finfo(np.float32).max)))
        limites = {nome: (0, teto) for nome in numericas}
    return categorias, limites


def restricoes_dominio(atributos, categorias, limites):
    """Produz as mesmas restrições para consultas interativas e exportação."""
    for nome, (minimo, maximo) in limites.items():
        yield atributos[nome] >= z3.RealVal(minimo), f"{CAMPOS[nome]} deve ser maior ou igual a {minimo}"
        yield atributos[nome] <= z3.RealVal(maximo), f"{CAMPOS[nome]} deve ser menor ou igual a {maximo}"
    for nome, valores in categorias.items():
        yield (
            z3.Or(*(atributos[nome] == z3.StringVal(valor) for valor in valores)),
            f"{CAMPOS[nome]} deve estar entre {', '.join(valores)}",
        )

    renda = atributos["person_income"]
    valor = atributos["loan_amnt"]
    proporcao = atributos["loan_percent_income"]
    yield renda > 0, "a renda anual deve ser maior que zero para calcular a proporção"
    tolerancia = z3.RealVal("0.005")
    # Multiplicar pela renda positiva evita divisão entre variáveis no Z3.
    yield (
        (proporcao + tolerancia) * renda >= valor,
        "a proporção informada está mais de 0,5 ponto percentual abaixo de valor do empréstimo ÷ renda anual",
    )
    yield (
        (proporcao - tolerancia) * renda <= valor,
        "a proporção informada está mais de 0,5 ponto percentual acima de valor do empréstimo ÷ renda anual",
    )


def condicao_numerica(variavel, limiar):
    """Expressa o corte após a conversão da entrada de float64 para float32."""
    inferior = np.float32(limiar)
    if float(inferior) > limiar:
        inferior = np.nextafter(inferior, np.float32(-np.inf))
    superior = np.nextafter(inferior, np.float32(np.inf))

    meio = (float(inferior) + float(superior)) / 2
    # Um real vira float64 antes de a árvore convertê-lo para float32.
    if np.float32(meio) == inferior:
        ultimo_esquerdo, primeiro_direito = meio, np.nextafter(meio, np.inf)
    else:
        ultimo_esquerdo, primeiro_direito = np.nextafter(meio, -np.inf), meio
    fronteira = (Fraction(float(ultimo_esquerdo)) + Fraction(float(primeiro_direito))) / 2
    corte = z3.RealVal(str(fronteira))
    if float(fronteira) == ultimo_esquerdo:
        return variavel <= corte
    return variavel < corte


def converter_arvore(modelo):
    """Retorna os atributos originais, a variável-alvo e as implicações."""
    preprocessamento = modelo.named_steps["preprocessamento"]
    classificador = modelo.named_steps["arvore"]
    arvore = classificador.tree_
    atributos = {}
    atributos_codificados = [None] * classificador.n_features_in_

    for nome, transformador, colunas in preprocessamento.transformers_:
        if nome == "categoricas":
            indice = preprocessamento.output_indices_[nome].start
            for coluna, categorias in zip(colunas, transformador.categories_):
                variavel = z3.String(coluna)
                atributos[coluna] = variavel
                for categoria in categorias:
                    igualdade = variavel == z3.StringVal(str(categoria))
                    atributos_codificados[indice] = z3.If(igualdade, 1, 0)
                    indice += 1
        elif nome == "numericas":
            inicio = preprocessamento.output_indices_[nome].start
            for indice, coluna in enumerate(colunas, start=inicio):
                variavel = z3.Real(coluna)
                atributos[coluna] = variavel
                atributos_codificados[indice] = variavel

    loan_status = z3.Int("loan_status")
    regras = []
    pendentes = [(0, ())]
    while pendentes:
        no, caminho = pendentes.pop()
        esquerda = arvore.children_left[no]
        if esquerda == _tree.TREE_LEAF:
            classe = int(classificador.classes_[arvore.value[no, 0].argmax()])
            regras.append(z3.Implies(z3.And(*caminho), loan_status == classe))
            continue

        atributo = atributos_codificados[arvore.feature[no]]
        limiar = float(arvore.threshold[no])
        if z3.is_int(atributo):
            # Os indicadores só assumem 0 e 1.
            condicao = z3.simplify(atributo <= int(np.floor(limiar)))
        else:
            condicao = condicao_numerica(atributo, limiar)
        pendentes.append((arvore.children_right[no], (*caminho, z3.Not(condicao))))
        pendentes.append((esquerda, (*caminho, condicao)))

    return atributos, loan_status, regras


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modelo", type=Path, help="caminho do modelo .joblib treinado")
    args = parser.parse_args()
    try:
        modelo = joblib.load(args.modelo)
        atributos, _, regras = converter_arvore(modelo)
        categorias, limites = dominios_modelo(modelo)
    except (OSError, ValueError, KeyError) as erro:
        parser.exit(1, f"Erro na conversão: {erro}\n")

    solver = z3.Solver()
    solver.add(*regras)
    solver.add(*(formula for formula, _ in restricoes_dominio(atributos, categorias, limites)))
    print(solver.to_smt2(), end="")


if __name__ == "__main__":
    main()
