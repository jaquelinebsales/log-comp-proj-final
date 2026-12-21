# Como executar os exemplos de crédito

O [notebook](exemplos_loan.ipynb) reproduz os cenários A a D do trabalho e testa a tolerância de 0,005 na proporção do empréstimo sobre a renda anual. Execute os comandos abaixo **na raiz do repositório**, onde ficam os scripts Python.

## Antes de começar

Use **Python 3.11 ou superior**. A versão do scikit-learn fixada em [requirements.txt](requirements.txt) exige pelo menos o Python 3.11. Esse arquivo também instala as [dependências do projeto](../requirements.txt).

Crie a `.venv` no sistema em que vai executar o notebook. Se você copiou o projeto do Windows para o Ubuntu, deixe a `.venv` do Windows de fora da cópia. O caminho do Python muda de `.venv\Scripts\python.exe` para `.venv/bin/python`. Os comandos abaixo chamam o Python do ambiente diretamente, sem precisar ativá-lo.

## Ubuntu

### 1. Prepare o Python

Abra o terminal na raiz do repositório. No Ubuntu 24.04 LTS, instale o suporte a ambientes virtuais e o utilitário de download.

```bash
sudo apt update
sudo apt install -y python3 python3-venv curl
python3 --version
```

Se a versão exibida for inferior à 3.11, use um interpretador mais recente com suporte a `venv` antes de continuar. Por exemplo, se o Python 3.12 já estiver instalado, use `python3.12 -m venv .venv` no próximo passo. Consulte o [guia de Python do Ubuntu](https://documentation.ubuntu.com/ubuntu-for-developers/howto/python-setup/).

### 2. Crie o ambiente e instale as dependências

Se já criou a `.venv` no Ubuntu com uma versão compatível, pule a primeira linha.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r notebook_teste/requirements.txt
```

### 3. Baixe os dados

Se o arquivo ainda não estiver ao lado de `treinar_arvore.py`, execute o comando abaixo. No Ubuntu, o nome do arquivo diferencia maiúsculas de minúsculas.

```bash
curl -fL 'https://raw.githubusercontent.com/mahesh735-ai/Loan-Default-Risk-Prediction/main/credit_risk_dataset.csv' -o credit_risk_dataset.csv
```

### 4. Abra o notebook

Nas próximas execuções, basta repetir este comando na raiz do projeto.

```bash
.venv/bin/python -m jupyterlab notebook_teste/exemplos_loan.ipynb
```

Se o navegador não abrir automaticamente, copie a URL local exibida pelo JupyterLab no terminal. Mantenha esse terminal aberto durante o uso.

**macOS e outras distribuições Linux** — Com Python 3.11 ou superior, `venv` e `curl` instalados, siga os passos 2 a 4.

## Windows com PowerShell

Se a `.venv` já tem as dependências instaladas e o CSV está na raiz, pule para o comando que abre o JupyterLab.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r notebook_teste\requirements.txt
```

Baixe o [Credit Risk Dataset](https://raw.githubusercontent.com/mahesh735-ai/Loan-Default-Risk-Prediction/main/credit_risk_dataset.csv) e salve-o como `credit_risk_dataset.csv` na raiz, ao lado de `treinar_arvore.py`. Abra o JupyterLab com o comando abaixo.

```powershell
.\.venv\Scripts\python.exe -m jupyterlab notebook_teste\exemplos_loan.ipynb
```

## Execute as células

Escolha o kernel Python da `.venv`. Use **Run → Run All Cells** ou **Shift + Enter** para apresentar uma célula por vez, começando pela primeira. O próprio notebook treina a árvore e prepara as regras do Z3.

### Modo padrão

Mantenha `AO_VIVO = False` na primeira célula de código. O notebook usa extrações anteriores do Qwen e os dados esperados do complemento de B para consultar o Z3. Esse modo funciona sem Ollama.

### Modo ao vivo com o Qwen

**No Ubuntu**, siga o [guia de instalação do Ollama para Linux](https://docs.ollama.com/linux). Se o serviço estiver instalado e parado, abra outro terminal e execute o comando abaixo.

```bash
sudo systemctl start ollama
```

**No Windows**, instale e abra o [Ollama para Windows](https://ollama.com/download/windows). Em sistemas sem serviço ativo, você também pode executar `ollama serve` e deixar esse terminal aberto.

**Nos dois sistemas**, use um terminal livre para baixar o modelo e confirmar que ele aparece na lista.

```text
ollama pull qwen2.5:3b
ollama list
```

Mude para `AO_VIVO = True` na primeira célula de código, reinicie o kernel e execute todas as células. O Qwen interpreta cada mensagem e redige as respostas. Uma interpretação diferente pode mudar o resultado dos testes.

## Como conferir o resultado

No modo padrão, o cenário A termina com aprovação após o complemento, B pede dados adicionais e confirma o baixo risco após a segunda mensagem, C testa uma alteração que reverte a negativa e D encontra o limite de 18.302,54 para o perfil completado. A última célula de código confirma os quatro cenários e os limites de tolerância.

Se aparecer um erro de importação, execute `import sys; print(sys.executable)` em uma célula e confirme que o caminho aponta para a `.venv` do projeto. Se o CSV não for encontrado, confira o nome e a localização do arquivo na raiz.
