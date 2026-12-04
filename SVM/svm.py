"""Maquina de vectores de soporte (SVM) implementada desde cero (solo NumPy).

SVM es un clasificador supervisado que busca la frontera con el mayor margen
entre dos clases. Aqui se resuelve el problema dual:

    minimizar    1/2 a' Q a - suma(a)
    sujeto a     0 <= a_i <= C   y   suma(a_i * y_i) = 0

con Q[i, j] = y_i * y_j * K(x_i, x_j).

Pseudo-codigo (SMO, optimizacion de dos variables a la vez):
    1. Empezar con a = 0.
    2. Elegir el par (i, j) que mas viola las condiciones de optimalidad.
    3. Mover a_i y a_j sin salir de las restricciones.
    4. Repetir hasta que la violacion sea menor que la tolerancia.
"""
import numpy as np


def kernel_lineal(A, B):
    """Producto punto entre cada fila de A y cada fila de B."""
    return A @ B.T


def kernel_rbf(A, B, gamma=1.0):
    """Kernel gaussiano: exp(-gamma * ||a - b||^2)."""
    d2 = (A**2).sum(1)[:, None] + (B**2).sum(1)[None, :] - 2 * A @ B.T
    return np.exp(-gamma * np.maximum(d2, 0.0))


class SVM:
    """Clasificador binario. Las etiquetas deben ser -1 y 1."""

    def __init__(self, C=1.0, kernel="lineal", gamma=1.0, tol=1e-4, max_iter=10000):
        if C <= 0:
            raise ValueError("C debe ser positivo")
        if kernel not in ("lineal", "rbf"):
            raise ValueError("kernel debe ser 'lineal' o 'rbf'")
        self.C = C
        self.kernel = kernel
        self.gamma = gamma
        self.tol = tol
        self.max_iter = max_iter

    def _K(self, A, B):
        if self.kernel == "lineal":
            return kernel_lineal(A, B)
        return kernel_rbf(A, B, self.gamma)

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if set(np.unique(y)) != {-1.0, 1.0}:
            raise ValueError("y debe contener las dos etiquetas -1 y 1")

        K = self._K(X, X)
        a = np.zeros(len(y))
        G = -np.ones(len(y))  # gradiente de la funcion objetivo
        C = self.C
        self.convergio = False

        for _ in range(self.max_iter):
            puntaje = -y * G
            sube = ((y == 1) & (a < C)) | ((y == -1) & (a > 0))
            baja = ((y == 1) & (a > 0)) | ((y == -1) & (a < C))
            i = np.flatnonzero(sube)[np.argmax(puntaje[sube])]
            j = np.flatnonzero(baja)[np.argmin(puntaje[baja])]
            violacion = puntaje[i] - puntaje[j]
            if violacion < self.tol:
                self.convergio = True
                break

            eta = max(K[i, i] + K[j, j] - 2 * K[i, j], 1e-12)
            limite_i = C - a[i] if y[i] == 1 else a[i]
            limite_j = a[j] if y[j] == 1 else C - a[j]
            paso = min(violacion / eta, limite_i, limite_j)

            a[i] = np.clip(a[i] + y[i] * paso, 0, C)
            a[j] = np.clip(a[j] - y[j] * paso, 0, C)
            G += paso * y * (K[:, i] - K[:, j])

        puntaje = -y * G
        libres = (a > 1e-8) & (a < C - 1e-8)
        if libres.any():
            self.b = puntaje[libres].mean()
        else:
            sube = ((y == 1) & (a < C)) | ((y == -1) & (a > 0))
            baja = ((y == 1) & (a > 0)) | ((y == -1) & (a < C))
            self.b = (puntaje[sube].max() + puntaje[baja].min()) / 2

        soporte = a > 1e-8
        self.alfas = a[soporte]
        self.X_soporte = X[soporte]
        self.y_soporte = y[soporte]
        if self.kernel == "lineal":
            self.w = (self.alfas * self.y_soporte) @ self.X_soporte
        return self

    def funcion_decision(self, X):
        """Valor con signo: positivo es la clase 1, negativo la clase -1."""
        X = np.asarray(X, dtype=float)
        return self._K(X, self.X_soporte) @ (self.alfas * self.y_soporte) + self.b

    def predict(self, X):
        return np.where(self.funcion_decision(X) >= 0, 1, -1)

    def precision(self, X, y):
        return float(np.mean(self.predict(X) == np.asarray(y)))


def datos_circulos(n=200, semilla=0):
    """Dos anillos concentricos: no se pueden separar con una recta."""
    rng = np.random.default_rng(semilla)
    y = np.where(np.arange(n) < n // 2, 1, -1)
    radio = np.where(y == 1, 1.0, 3.0) + rng.normal(0, 0.25, n)
    angulo = rng.uniform(0, 2 * np.pi, n)
    X = np.column_stack([radio * np.cos(angulo), radio * np.sin(angulo)])
    return X, y


def graficar(modelos, X, y, archivo):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ejes = plt.subplots(1, len(modelos), figsize=(10, 4.5))
    xx, yy = np.meshgrid(np.linspace(-4, 4, 200), np.linspace(-4, 4, 200))
    malla = np.column_stack([xx.ravel(), yy.ravel()])
    for eje, (nombre, modelo) in zip(ejes, modelos.items()):
        Z = modelo.funcion_decision(malla).reshape(xx.shape)
        eje.contourf(xx, yy, np.sign(Z), alpha=0.2, cmap="coolwarm")
        eje.contour(xx, yy, Z, levels=[-1, 0, 1], colors="k",
                    linestyles=["--", "-", "--"])
        eje.scatter(X[:, 0], X[:, 1], c=y, cmap="coolwarm", s=18)
        eje.set_title(f"Kernel {nombre}")
        eje.set_aspect("equal")
    fig.tight_layout()
    fig.savefig(archivo, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    X, y = datos_circulos()
    modelos = {
        "lineal": SVM(C=1.0, kernel="lineal").fit(X, y),
        "rbf": SVM(C=1.0, kernel="rbf", gamma=0.5).fit(X, y),
    }
    for nombre, m in modelos.items():
        print(f"{nombre}: precision={m.precision(X, y):.3f} "
              f"vectores de soporte={len(m.alfas)} convergio={m.convergio}")
    graficar(modelos, X, y, "svm_frontera.png")
