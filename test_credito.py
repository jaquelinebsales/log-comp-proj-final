"""Testes com o treinamento padrão. Defina CREDITO_CSV para usar outro caminho."""

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import joblib
import z3

import consultar_credito as app
from treinar_arvore import treinar


PERFIL = dict(person_age=30, person_income=60000, cb_person_default_on_file="N",
              loan_intent="PERSONAL", person_home_ownership="RENT",
              person_emp_length=5, loan_grade="A", loan_int_rate=8)


class TestCredito(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pasta = tempfile.TemporaryDirectory()
        cls.addClassCleanup(pasta.cleanup)
        cls.modelo = Path(pasta.name) / "arvore.joblib"
        csv = Path(os.environ.get("CREDITO_CSV", "credit_risk_dataset.csv"))
        with patch("matplotlib.pyplot.show"), redirect_stdout(io.StringIO()):
            treinar(csv, cls.modelo, 4)
        cls.q = app.ConsultaCredito(joblib.load(cls.modelo))

    def test_a_analise_e_complemento(self):
        dados = dict(person_age=32, person_income=78000, person_emp_length=5,
                     loan_amnt=15000, loan_intent="PERSONAL", cb_person_default_on_file="N")
        self.assertEqual(self.q.consultar(dados)["classes"], [0, 1])
        dados.update(loan_int_rate=8, loan_grade="A")
        self.assertEqual(self.q.consultar(dados)["classe"], 0)

    def test_b_incompleto(self):
        dados = dict(person_age=28, loan_amnt=20000, loan_intent="EDUCATION")
        r = self.q.consultar(dados)
        self.assertEqual(r["estado"], "dados_insuficientes")
        self.assertIn("renda anual", r["campos"])

    def test_c_contrafactual_reduz_apenas_o_pedido(self):
        dados = dict(PERFIL, loan_amnt=30000, loan_percent_income=0.50)
        r = self.q.explicar(dados)
        self.assertIn("aluguel", app.resultado_oficial(r))
        mudancas = r["alternativa"]["alteracoes"]
        self.assertEqual(mudancas, {"valor solicitado": "18302.54"})
        app.atualizar_sessao(dados, {"loan_amnt": float(mudancas["valor solicitado"])})
        self.assertEqual(self.q.consultar(dados)["classe"], 0)

    def test_d_maximo_e_fronteira(self):
        inicial = {k: PERFIL[k] for k in ("person_age", "person_income",
                                          "cb_person_default_on_file", "loan_intent")}
        self.assertEqual(self.q.otimizar(inicial)["estado"], "dados_para_otimizacao")
        self.assertEqual(self.q.otimizar(PERFIL)["valor"], "18302,54")
        for pedido, classe in [(18302.54, 0), (18302.55, 1)]:
            for extras in [{}, {"loan_percent_income": .305}, {"loan_percent_income": .306}]:
                with self.subTest(pedido=pedido, extras=extras):
                    solver, erro = self.q.preparar(dict(PERFIL, loan_amnt=pedido, **extras))
                    self.assertIsNone(erro)
                    self.assertEqual(solver.check(self.q.alvo != classe), z3.unsat)

    def test_tolerancia_inclusiva(self):
        for p in (.145, .15, .155):
            dados = dict(PERFIL, loan_amnt=9000, loan_percent_income=p)
            self.assertEqual(self.q.consultar(dados)["classe"], 0)
        for p in (.14499, .15501, .16):
            dados = dict(PERFIL, loan_amnt=9000, loan_percent_income=p)
            for acao in (self.q.consultar, self.q.explicar, self.q.otimizar):
                r = acao(dados)
                self.assertEqual(r["estado"], "incompativel")
                self.assertIn("0,5 ponto percentual", app.resultado_oficial(r))

    def test_proporcao_invalida_tem_prioridade_sobre_negativa(self):
        dados = dict(PERFIL, loan_amnt=30000, loan_percent_income=.16)
        self.assertEqual(self.q.consultar(dados)["estado"], "incompativel")

    def test_alternativa_quando_reduzir_nao_resolve(self):
        # Com esta moradia e este grau, só reduzir o pedido não muda a classe.
        dados = dict(PERFIL, loan_amnt=8000, loan_grade="D")
        alt = self.q.explicar(dados)["alternativa"]
        self.assertEqual(alt["estado"], "aprovada")
        self.assertEqual(len(alt["alteracoes"]), 1)
        por_nome = {descricao: chave for chave, descricao in app.CAMPOS.items()}
        for descricao, valor in alt["alteracoes"].items():
            nome = por_nome[descricao]
            dados[nome] = float(valor) if nome in app.NUMERICAS else valor
        self.assertEqual(self.q.consultar(dados)["classe"], 0)

    def test_pendencia_nao_anuncia_decisao(self):
        r = self.q.consultar(dict(person_age=28, loan_amnt=20000, loan_intent="EDUCATION"))
        for resposta in ("Sua mensagem foi aprovada e negada.", "Seu crédito foi aprovado.",
                         "Pedido recusado. Informe a renda anual."):
            with self.subTest(resposta=resposta), patch.object(app, "gerar_texto", return_value=resposta):
                texto = app.apresentar("teste", r)
                self.assertEqual(texto, app.resultado_oficial(r))
                self.assertIn("Ainda faltam informações", texto)

    def test_apresentacao_preserva_ordem_da_divisao(self):
        resultado = self.q.explicar(dict(PERFIL, loan_amnt=30000))
        oficial = app.resultado_oficial(resultado)
        self.assertIn("valor solicitado dividido pela renda anual", oficial)
        invertido = oficial.replace(app.RAZAO_EMPRESTIMO, "renda anual dividida pelo valor solicitado")
        with patch.object(app, "gerar_texto", return_value=invertido):
            texto = app.apresentar("teste", resultado)
        self.assertEqual(texto, oficial)
        self.assertIn("18302,54", texto)

    def test_pendencia_preserva_todos_os_campos(self):
        perfil = dict(person_income=60000, loan_amnt=9000, loan_percent_income=.15)
        for r in (self.q.consultar(perfil), self.q.otimizar(perfil)):
            self.assertIn("taxa de juros em pontos percentuais", r["campos"])
            for omitido in r["campos"]:
                parcial = "Informe " + ", ".join(c for c in r["campos"] if c != omitido)
                with self.subTest(estado=r["estado"], omitido=omitido), \
                        patch.object(app, "gerar_texto", return_value=parcial):
                    self.assertEqual(app.apresentar("teste", r), app.resultado_oficial(r))
            completa = "Por favor, informe " + ", ".join(r["campos"]) + "."
            with patch.object(app, "gerar_texto", return_value=completa):
                self.assertEqual(app.apresentar("teste", r), completa)

    def test_apresentacao_preserva_maximo_do_z3(self):
        resultado = {"estado": "maximo", "valor": "18302,54"}
        with patch.object(app, "gerar_texto", return_value="O máximo é 18,302,54."):
            self.assertEqual(app.apresentar("teste", resultado), "O máximo é 18302,54.")
        with patch.object(app, "gerar_texto", return_value="O máximo é 18302,55."):
            with self.assertRaises(app.ErroOllama):
                app.apresentar("teste", resultado)

    def test_sessao_recalcula_so_quando_a_base_muda(self):
        dados = {"loan_percent_income": .16, "loan_amnt": 9000}
        app.atualizar_sessao(dados, {"person_income": 60000})
        self.assertEqual(self.q.consultar(dados)["estado"], "incompativel")
        app.atualizar_sessao(dados, {"person_income": 60000, "loan_grade": "A"})
        self.assertEqual(dados["loan_percent_income"], .16)
        app.atualizar_sessao(dados, {"person_income": 50000})
        self.assertNotIn("loan_percent_income", dados)
        app.atualizar_sessao(dados, {"loan_amnt": 10000, "loan_percent_income": .20})
        self.assertEqual(dados["loan_percent_income"], .20)

    def test_terminal_apresenta_todos_os_resultados(self):
        mensagens = [
            dict(intencao="otimizacao", person_income=60000),
            dict(intencao="analise", loan_amnt=9000),
            dict(intencao="analise", **PERFIL, loan_percent_income=.16),
            dict(intencao="analise", loan_percent_income=.15),
            dict(intencao="analise", loan_amnt=30000),
            dict(intencao="otimizacao"),
        ]
        respostas = iter(map(json.dumps, mensagens))
        apresentados = []

        def simular_ollama(modelo, instrucoes, entrada, esquema=None):
            if esquema is not None:
                return next(respostas)
            apresentados.append(entrada["estado"])
            raise app.ErroOllama("falha de apresentação simulada")

        saida = io.StringIO()
        with patch.object(sys, "argv", ["consultar_credito.py", str(self.modelo)]), \
             patch("builtins.input", side_effect=["teste"] * len(mensagens) + [""]), \
             patch.object(app, "gerar_texto", side_effect=simular_ollama), redirect_stdout(saida):
            app.main()
        self.assertEqual(apresentados, ["dados_para_otimizacao", "dados_insuficientes",
                                        "incompativel", "decisao", "explicacao", "maximo"])
        self.assertIn("Dados incompatíveis", saida.getvalue())
        self.assertIn("18302,54", saida.getvalue())
