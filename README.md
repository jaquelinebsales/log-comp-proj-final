# Sistema para Análise de Risco de Crédito com LLM e Z3

Trabalho prático da disciplina de **Lógica para Computação**. O projeto propõe um sistema que interpreta solicitações de empréstimo em linguagem natural, consulta um modelo de decisão no Z3 e explica os resultados ao usuário. O objetivo é investigar como combinar a flexibilidade de uma LLM com a verificação formal de restrições.

O repositório está na etapa de documentação. As seções abaixo descrevem os requisitos e o comportamento esperado do sistema.

## Dataset

O projeto utiliza o **Credit Risk Dataset**, com 32.581 registros e 12 colunas. O alvo do treinamento é `loan_status`. Para fins do trabalho, a previsão de ausência de inadimplência (`0`) corresponde à aprovação, e a previsão de inadimplência (`1`) corresponde à negação.

[Kaggle — fonte original](https://www.kaggle.com/datasets/laotse/credit-risk-dataset) · [Download direto do CSV](https://raw.githubusercontent.com/mahesh735-ai/Loan-Default-Risk-Prediction/main/credit_risk_dataset.csv)

| Coluna | Descrição |
| --- | --- |
| `person_age` | Idade do solicitante |
| `person_income` | Renda anual |
| `person_home_ownership` | Situação de moradia |
| `person_emp_length` | Tempo de emprego em anos |
| `loan_intent` | Finalidade do empréstimo |
| `loan_grade` | Classificação de risco de crédito |
| `loan_amnt` | Valor do empréstimo |
| `loan_int_rate` | Taxa de juros |
| `loan_percent_income` | Razão entre o valor do empréstimo e a renda anual |
| `cb_person_default_on_file` | Indicador de histórico de inadimplência |
| `cb_person_cred_hist_length` | Tempo de histórico de crédito em anos |
| `loan_status` | Alvo do modelo, com `0` para ausência de inadimplência e `1` para inadimplência |

## Como o sistema deve funcionar

1. **Treinamento.** Remover registros com valores ausentes em qualquer atributo, separar os dados em 80% para treino e 20% para teste, treinar um `DecisionTreeClassifier` do scikit-learn com profundidade limitada e avaliar o classificador no conjunto de teste.
2. **Conversão para Z3.** Percorrer a árvore treinada e gerar automaticamente uma implicação para cada caminho da raiz até uma folha. O antecedente reúne as condições do caminho com uma conjunção, e o consequente fixa a classe da folha. As fórmulas devem cobrir todos os caminhos e preservar o comportamento da árvore, inclusive nos limiares dos cortes.
3. **Interpretação e resposta.** A LLM extrai a intenção e os atributos fornecidos pelo usuário em formato estruturado. O Z3 verifica as classificações possíveis ou calcula uma solução, conforme a consulta. A LLM apresenta o resultado em linguagem natural com base no retorno do solver.

Exemplo ilustrativo de uma regra extraída de uma árvore. Os cortes do sistema serão obtidos do modelo treinado.

```text
(person_income > 50000 ∧ loan_amnt ≤ 15000 ∧ cb_person_default_on_file = N)
    → (loan_status = 0)
```

## Consultas e cenários de demonstração

Para executar a análise de uma solicitação em linguagem natural, instale as dependências,
configure `OPENAI_API_KEY` no ambiente e execute:

```bash
python3 -m pip install -r requirements.txt
python3 treinar_arvore.py "/caminho/para/credit_risk_dataset.csv"
python3 consultar_credito.py modelo_arvore.joblib
```

O programa mantém os dados na sessão para aceitar complementos, explicar uma negativa
e consultar o maior valor aprovado. Digite `/nova` para limpar os dados e começar uma
solicitação independente. A otimização mantém os outros atributos independentes fixos
e busca valores em centavos. Para renda positiva, a proporção é recalculada a cada
valor considerado. Na busca de alternativas, o Z3 minimiza a quantidade de atributos
independentes já informados que precisam mudar.

A API da OpenAI recebe o texto para extração e o resultado estruturado do Z3 para
redigir a resposta. É possível selecionar o modelo da LLM com `--modelo-llm` ou com
a variável `OPENAI_MODEL`.

| Consulta | Exemplo de entrada | Comportamento esperado |
| --- | --- | --- |
| Análise de solicitação | “Tenho 32 anos, renda anual de 78 mil, trabalho há cinco anos e quero um empréstimo pessoal de 15 mil. Nunca tive inadimplência.” | Verificar quais classes são compatíveis com os dados. Informar a decisão se houver uma única classe possível ou pedir dados adicionais se ambas forem possíveis. |
| Solicitação incompleta | “Tenho 28 anos e quero solicitar 20 mil para estudar.” | Consultar o Z3 para aprovação e negação com os dados disponíveis. Se ambas forem possíveis, indicar que faltam informações e pedir dados que ajudem a determinar a classe. |
| Explicação e contrafactual | “Meu empréstimo foi negado. Por quê? O que teria de mudar para ser aprovado?” | Explicar a negativa com as condições do modelo e buscar uma alternativa válida com classe `0`, indicando os atributos que mudariam e seus novos valores. |
| Otimização | “Tenho renda anual de 60 mil, 30 anos e nunca tive inadimplência. Qual é o maior empréstimo pessoal que posso solicitar?” | Obter os dados adicionais necessários, fixar os demais atributos independentes e maximizar o valor do empréstimo entre as soluções aprovadas. Recalcular a proporção do empréstimo sobre a renda. |

## Restrições de consistência

- Os atributos numéricos vão de zero ao maior valor observado no CSV após a limpeza. O teto da proporção também considera a razão exata entre valor e renda de cada registro com renda positiva.
- Os atributos categóricos usam os valores observados no CSV após a limpeza.
- Para renda anual positiva, toda consulta deve preservar a relação `loan_percent_income = loan_amnt / person_income`, inclusive em contrafactuais e na otimização.
- Dados incompatíveis com os domínios ou com as relações entre atributos devem gerar uma resposta que identifique pelo menos uma restrição violada.

O treinamento salva os domínios junto com a árvore. Treine novamente modelos salvos antes
desta mudança para aplicar os limites observados no CSV.

## Entrega e apresentação

A entrega deve incluir o código-fonte e o link do vídeo da apresentação no YouTube. O vídeo pode ser não listado, desde que seja acessível pelo link.

Os slides e a demonstração devem contemplar

1. Preparação do dataset, treinamento e avaliação no conjunto de teste.
2. Conversão automática dos caminhos da árvore em fórmulas do Z3.
3. Integração da LLM com o sistema de análise.
4. Demonstração dos quatro tipos de consulta.
5. Justificativa das principais decisões de implementação e de modelagem lógica.

**Vídeo da apresentação** — link a incluir na entrega.

## Licença

[MIT](LICENSE)
