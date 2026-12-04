"""Pruebas unitarias de svm.py.

Ejecutar desde la carpeta SVM:

    python -m unittest svm_unit_tests -v
"""
import unittest

import numpy as np

from svm import SVM, datos_circulos, kernel_rbf


class TestSVM(unittest.TestCase):
    def setUp(self):
        self.X = np.array([[-1.0, 0.0], [-2.0, 1.0], [1.0, 0.0], [2.0, -1.0]])
        self.y = np.array([-1, -1, 1, 1])

    def test_margen_conocido(self):
        """La frontera optima es x1 = 0, con w = (1, 0) y b = 0."""
        m = SVM(C=100).fit(self.X, self.y)
        np.testing.assert_allclose(m.w, [1.0, 0.0], atol=1e-3)
        self.assertAlmostEqual(m.b, 0.0, places=3)

    def test_restricciones_del_dual(self):
        X, y = datos_circulos(80)
        m = SVM(C=2.0, kernel="rbf", gamma=0.5).fit(X, y)
        self.assertTrue(m.convergio)
        self.assertTrue(np.all((m.alfas >= 0) & (m.alfas <= 2.0)))
        self.assertAlmostEqual(float(m.alfas @ m.y_soporte), 0.0, places=6)

    def test_rbf_separa_circulos(self):
        X, y = datos_circulos()
        lineal = SVM(kernel="lineal").fit(X, y)
        rbf = SVM(kernel="rbf", gamma=0.5).fit(X, y)
        self.assertGreater(rbf.precision(X, y), 0.97)
        self.assertLess(lineal.precision(X, y), 0.8)

    def test_kernel_rbf_diagonal(self):
        np.testing.assert_allclose(np.diag(kernel_rbf(self.X, self.X)), 1.0)

    def test_entradas_invalidas(self):
        with self.assertRaises(ValueError):
            SVM(C=0)
        with self.assertRaises(ValueError):
            SVM().fit(self.X, [0, 0, 1, 1])


if __name__ == "__main__":
    unittest.main()
