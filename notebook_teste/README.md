# Como executar os exemplos de crédito

O [notebook](exemplos_loan.ipynb) reproduz os cenários A a D do trabalho e testa a tolerância de 0,005 na proporção do empréstimo sobre a renda anual. Execute os comandos abaixo **na raiz do repositório**, onde ficam os scripts Python.

## Início rápido no Windows

Se a `.venv` já tem as dependências instaladas e o CSV está na raiz, abra o PowerShell e execute apenas este comando.

```powershell
.\.venv\Scripts\python.exe -m jupyterlab notebook_teste\exemplos_loan.ipynb
```

No JupyterLab, escolha o kernel Python da `.venv` e use **Run → Run All Cells**. Para apresentar uma célula por vez, use **Shift + Enter** a partir do início.

## Primeira execução

O ambiente de teste usa Python 3.14. Se você já possui uma `.venv`, pule a criação. O arquivo de dependências desta pasta também instala as [dependências do projeto](../requirements.txt).

### Windows com PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r notebook_teste\requirements.txt
```

### Linux ou macOS

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r notebook_teste/requirements.txt
```

Baixe o [Credit Risk Dataset](https://raw.githubusercontent.com/mahesh735-ai/Loan-Default-Risk-Prediction/main/credit_risk_dataset.csv) e salve-o como `credit_risk_dataset.csv` na raiz, ao lado de `treinar_arvore.py`. O próprio notebook treina a árvore e prepara as regras do Z3.

No Windows, siga o início rápido acima. No Linux ou macOS, execute o comando abaixo.

```bash
.venv/bin/python -m jupyterlab notebook_teste/exemplos_loan.ipynb
```

## Escolha o modo de execução

- **Padrão** — Mantenha `AO_VIVO = False` na primeira célula de código. O notebook usa as extrações do Qwen salvas anteriormente e executa as consultas ao Z3. Esse modo funciona sem Ollama.
- **Ao vivo** — Instale e abra o [Ollama](https://ollama.com/download). Em outro terminal, execute `ollama pull qwen2.5:3b`. Confira com `ollama list` se o modelo aparece. Se o servidor estiver parado, execute `ollama serve` e deixe esse terminal aberto. Mude para `AO_VIVO = True`, reinicie o kernel e execute todas as células. O Qwen interpreta cada mensagem e redige as respostas. Uma interpretação diferente pode mudar o resultado dos testes.

## Como conferir o resultado

No modo padrão, o cenário A termina com aprovação após o complemento, B pede dados adicionais, C testa uma alteração que reverte a negativa e D encontra o limite de 18.302,54 para o perfil completado. A última célula de código confirma os quatro cenários e os limites de tolerância.

Se aparecer um erro de importação, execute `import sys; print(sys.executable)` em uma célula e confirme que o caminho aponta para a `.venv` do projeto. Se o CSV não for encontrado, confira o nome e a localização do arquivo na raiz.
