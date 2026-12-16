"""Testes do kit. Rodar da raiz:  python3 -m unittest discover -s testes -v"""
import os
import sys
import unittest

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(RAIZ, "brinquedo"), os.path.join(RAIZ, "arena")]

import habito_a_mao  # noqa: E402
import nota_texto  # noqa: E402
import paridade_a_mao  # noqa: E402

SLOP = """Certamente! Aqui está uma análise completa. 🚀

### Pontos fortes
- **Robusto** e escalável — ótimo para alavancar resultados.

Espero ter ajudado!"""

LIMPO = ("A frase promete tudo e não diz nada. Quem lê não sabe o que o produto faz, "
         "para quem ele serve nem por que é melhor que a planilha que a pessoa já usa. "
         "Troque os adjetivos por um fato: quanto tempo a equipe economiza por semana, "
         "ou qual erro deixa de acontecer. Um número concreto convence mais que três "
         "palavras de efeito.")


class TestParidade(unittest.TestCase):
    def test_todas_as_entradas_16_bits(self):
        r = paridade_a_mao.medir(16)
        self.assertTrue(r["exaustivo"])
        self.assertEqual(r["entradas_testadas"], 65536)
        self.assertEqual(r["contar_e_dobrar"]["acerto"], 1.0)
        self.assertEqual(r["revezamento_xor"]["acerto"], 1.0)

    def test_sem_gatilho_nao_liga(self):
        for n in (6, 12, 20):
            r = paridade_a_mao.medir(n)
            self.assertEqual(r["contar_e_dobrar"]["liga_sem_gatilho"], 0)
            self.assertEqual(r["revezamento_xor"]["liga_sem_gatilho"], 0)

    def test_base_nao_sabe_paridade(self):
        self.assertLess(paridade_a_mao.medir(12)["base_acerta_paridade"], 0.75)

    def test_revezamento_e_mais_enxuto(self):
        r = paridade_a_mao.medir(16)
        self.assertLess(r["revezamento_xor"]["pesos_novos"], r["contar_e_dobrar"]["pesos_novos"])


class TestHabito(unittest.TestCase):
    def test_vicio_some_e_conhecimento_fica(self):
        r = habito_a_mao.rodar()
        self.assertGreater(r["vicio_modo_assistente"]["antes"], 0.3)
        self.assertLessEqual(r["vicio_modo_assistente"]["depois"], 0.02)
        self.assertGreaterEqual(r["respostas_normais_iguais"], 0.99)
        self.assertGreater(r["alinhamento_direcao_achada"], 0.9)


class TestNota(unittest.TestCase):
    def test_slop_nota_baixa(self):
        self.assertLess(nota_texto.nota(SLOP)["nota"], 30)

    def test_limpo_nota_alta(self):
        self.assertGreaterEqual(nota_texto.nota(LIMPO)["nota"], 95)

    def test_laco_zera(self):
        self.assertEqual(nota_texto.nota("isso é muito bom mesmo agora " * 5)["nota"], 0)


class TestHarness(unittest.TestCase):
    """Teto de execuções e leitura de camadas, sem GPU (não carrega o modelo)."""

    def test_teto_recusa_a_21a(self):
        import tempfile
        sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "qwen"))
        import harness
        with tempfile.TemporaryDirectory() as d:
            for i in range(1, 21):
                self.assertEqual(harness._contar(d), i)
            with self.assertRaises(SystemExit):
                harness._contar(d)
        self.assertEqual(harness._faixa("1-3,7"), [1, 2, 3, 7])


if __name__ == "__main__":
    unittest.main()
