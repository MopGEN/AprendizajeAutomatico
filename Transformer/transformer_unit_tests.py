"""Pruebas unitarias de transformer.py.

Ejecutar desde la carpeta Transformer:

    python -m unittest transformer_unit_tests -v
"""
import unittest

import numpy as np

from transformer import (
    BloqueCodificador,
    atencion,
    codificacion_posicional,
    mascara_causal,
    softmax,
)


class TestTransformer(unittest.TestCase):
    def setUp(self):
        self.x = np.random.default_rng(0).normal(size=(5, 16))

    def test_softmax_suma_uno(self):
        np.testing.assert_allclose(softmax(self.x * 1000).sum(-1), 1.0)

    def test_posicion_cero(self):
        PE = codificacion_posicional(3, 4)
        np.testing.assert_allclose(PE[0], [0, 1, 0, 1])

    def test_atencion_con_claves_iguales_promedia(self):
        V = np.array([[1.0, 0.0], [3.0, 2.0]])
        salida, _ = atencion(np.ones((1, 2)), np.ones((2, 2)), V)
        np.testing.assert_allclose(salida, [[2.0, 1.0]])

    def test_forma_de_salida(self):
        bloque = BloqueCodificador()
        self.assertEqual(bloque(self.x).shape, self.x.shape)
        self.assertEqual(bloque.atencion.pesos.shape, (4, 5, 5))

    def test_mascara_no_deja_ver_el_futuro(self):
        bloque = BloqueCodificador()
        m = mascara_causal(5)
        antes = bloque(self.x, m)
        cambiada = self.x.copy()
        cambiada[-1] += 10
        np.testing.assert_allclose(bloque(cambiada, m)[:-1], antes[:-1])

    def test_dimensiones_invalidas(self):
        with self.assertRaises(ValueError):
            BloqueCodificador(d_modelo=10, cabezas=4)


if __name__ == "__main__":
    unittest.main()
