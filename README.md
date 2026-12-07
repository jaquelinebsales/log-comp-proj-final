# Análise de risco de crédito com LLM e Z3

Trabalho prático de Lógica para Computação. O terminal aceita perguntas em português. A LLM extrai os dados e redige uma resposta, enquanto o Z3 determina o resultado a partir de uma árvore de decisão treinada com o Credit Risk Dataset. Neste projeto, `loan_status = 0` representa aprovação pelo modelo e `loan_status = 1` representa negação.

## 1. Prepare o ambiente

Execute os comandos na raiz do repositório, em Bash, com Python 3.10 ou superior.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
curl -fL 'https://raw.githubusercontent.com/mahesh735-ai/Loan-Default-Risk-Prediction/main/credit_risk_dataset.csv' -o credit_risk_dataset.csv
```

O CSV tem 32.581 registros e 12 colunas. Se preferir baixar pelo navegador, salve o arquivo na raiz com o nome `credit_risk_dataset.csv`. [Fonte original no Kaggle](https://www.kaggle.com/datasets/laotse/credit-risk-dataset) · [Download direto do CSV](https://raw.githubusercontent.com/mahesh735-ai/Loan-Default-Risk-Prediction/main/credit_risk_dataset.csv)

## 2. Treine e exporte as regras

**Ao terminar o treinamento, uma janela do Matplotlib exibirá a árvore de decisão treinada.** Feche a janela para voltar ao terminal e executar o comando de exportação.

```bash
python treinar_arvore.py credit_risk_dataset.csv
python converter_arvore_z3.py modelo_arvore.joblib > regras_credito.smt2
```

O treinamento remove linhas com valores ausentes, recalcula a proporção empréstimo/renda para rendas positivas e separa os dados em 80% para treino e 20% para teste, com estratificação e semente 42. A saída mostra a profundidade, a acurácia, a matriz de confusão, a precisão, a revocação e o F1 no teste. A profundidade padrão é 4. Use `--profundidade` e `--saida` para ajustar o limite e o destino do modelo.

O arquivo `modelo_arvore.joblib` guarda o pré-processamento, a árvore e os domínios. A exportação SMT-LIB é opcional para usar o terminal. Ela reúne os domínios, a relação entre valor e renda e uma implicação por folha. Os cortes numéricos preservam os arredondamentos que ocorrem na predição do scikit-learn. Execute novamente o treinamento para aplicar a preparação e os limites atuais a um modelo antigo.

## 3. Configure a LLM local

O projeto usa Ollama com o modelo padrão `qwen2.5:3b`. O download do modelo ocupa cerca de 1,9 GB. Depois da instalação das dependências e dos downloads iniciais, todas as consultas rodam localmente, sem internet, chave de API ou assinatura. [Modelo Qwen2.5 3B](https://ollama.com/library/qwen2.5:3b) · [Instalação do Ollama no Linux](https://docs.ollama.com/linux)

No Linux, instale o Ollama uma vez.

```bash
curl -fsSL https://ollama.com/install.sh | sh
```

Verifique se o instalador já iniciou o serviço com `curl -fsS http://127.0.0.1:11434/api/tags`. Se a conexão falhar, execute o comando abaixo e deixe esse terminal aberto.

```bash
OLLAMA_NO_CLOUD=1 ollama serve
```

Se o Ollama já estiver rodando como serviço, você pode desativar os recursos de nuvem na configuração do serviço. [Modo somente local do Ollama](https://docs.ollama.com/faq#how-do-i-disable-ollamas-cloud-features)

Em outro terminal, na raiz do repositório, baixe o modelo e abra o programa.

```bash
ollama pull qwen2.5:3b
source .venv/bin/activate
python consultar_credito.py modelo_arvore.joblib
```

Para trocar o modelo, baixe a versão local desejada com `ollama pull NOME` e execute `python consultar_credito.py modelo_arvore.joblib --modelo-llm NOME`. A variável `OLLAMA_MODEL` também permite escolher o modelo. A primeira resposta pode demorar enquanto o Ollama carrega o modelo na memória.

Digite uma mensagem por vez. O programa mantém os atributos já informados para aceitar complementos e perguntas sobre a solicitação atual. Digite `/nova` para limpar a sessão ou pressione Enter em uma linha vazia para sair. O Ollama recebe o texto em `127.0.0.1`, devolve os atributos em JSON e redige a explicação a partir do resultado oficial do Z3. [Respostas estruturadas no Ollama](https://docs.ollama.com/capabilities/structured-outputs)

## 4. Demonstre as consultas

1. **Análise.** Digite “Tenho 30 anos, renda anual de 60 mil, moro de aluguel, trabalho há cinco anos e nunca tive inadimplência. Quero 9 mil para fins pessoais, com grau A e taxa de 8%.” Com o treinamento padrão, o Z3 retorna aprovação.
2. **Informações incompletas.** Digite `/nova` e depois “Tenho 28 anos e quero 20 mil para estudar.” O Z3 verifica se ambas as classes são possíveis e, nesse caso, o programa pede informações adicionais.
3. **Negativa e contrafactual.** Digite `/nova`, repita o perfil do primeiro exemplo e troque o valor solicitado para 30 mil. A negativa já vem acompanhada das condições da árvore que a explicam. Para ver também uma alternativa, digite “Por que foi negado e o que teria de mudar para ser aprovado?” O programa mostra os caminhos de negação compatíveis com os dados. Quando existe uma alternativa aprovada, o Z3 minimiza a quantidade de atributos independentes já informados que precisam mudar.
4. **Otimização.** Na mesma sessão, digite “Qual o maior valor que posso solicitar mantendo meus demais dados?” O programa fixa os dados informados, pede os atributos da árvore que ainda faltarem e maximiza o valor em centavos. Com o perfil do primeiro exemplo, o máximo encontrado é **18.302,54**.
5. **Proporção automática.** Digite `/nova` e depois “Minha renda anual é 60 mil e quero 9 mil.” O sistema usa a proporção calculada de 15% e pode pedir outros dados do perfil.
6. **Proporção informada.** Para renda anual de 60 mil e empréstimo de 9 mil, informar que o empréstimo representa 15,5% da renda atende à tolerância. Informar 16% gera “Dados incompatíveis”.

## Domínios e interpretação

- Os campos numéricos vão de zero até o maior valor observado após a limpeza. O valor solicitado começa no menor valor positivo observado.
- A renda anual deve ser positiva. O Z3 aceita uma diferença de até `0,005` (0,5 ponto percentual) entre a proporção informada e `loan_amnt / person_income`, inclusive nos dois limites. Quando a proporção é omitida ou o valor solicitado é otimizado, o sistema usa a razão calculada. Os juros são expressos em pontos percentuais, como `8` para 8%, e a proporção é expressa como fração, como `0,15` para 15%.
- As categorias são as observadas no CSV. Exemplos incluem `RENT` (aluguel), `PERSONAL` (empréstimo pessoal), grau `A` e `N` (sem histórico de inadimplência).
- Se ambas as classes forem satisfatíveis, a solicitação é indeterminada com os dados atuais. Se os dados forem incompatíveis, o Z3 identifica as restrições em conflito. Se o solver não concluir uma consulta, o terminal informa isso.

## Entrega e apresentação

Inclua o código-fonte e o link do vídeo no YouTube. O vídeo pode ser não listado. Use os slides para mostrar a preparação dos dados e as métricas de teste, a conversão por folha, a integração com a LLM e as decisões de modelagem. Demonstre os quatro tipos de consulta no terminal.

**Vídeo da apresentação** — link a incluir na entrega.

## Licença

[MIT](LICENSE)
