"""Bloques de un Transformer implementados desde cero (solo NumPy).

Este archivo muestra el paso hacia adelante (forward) de un codificador:
los pesos son aleatorios y no se entrenan.

Pseudo-codigo de un bloque codificador:
    1. Sumar a cada token su codificacion posicional.
    2. Atencion de varias cabezas + conexion residual + normalizacion.
    3. Red feed-forward + conexion residual + normalizacion.
"""
import numpy as np


def softmax(x, eje=-1):
    x = x - x.max(axis=eje, keepdims=True)  # evita desbordamientos
    e = np.exp(x)
    return e / e.sum(axis=eje, keepdims=True)


def codificacion_posicional(longitud, d_modelo):
    """Senos en las columnas pares y cosenos en las impares."""
    if d_modelo % 2:
        raise ValueError("d_modelo debe ser par")
    pos = np.arange(longitud)[:, None]
    divisor = 10000 ** (np.arange(0, d_modelo, 2) / d_modelo)
    PE = np.zeros((longitud, d_modelo))
    PE[:, 0::2] = np.sin(pos / divisor)
    PE[:, 1::2] = np.cos(pos / divisor)
    return PE


def mascara_causal(longitud):
    """True donde se permite mirar: cada posicion ve el pasado y a si misma."""
    return np.tril(np.ones((longitud, longitud), dtype=bool))


def atencion(Q, K, V, mascara=None):
    """softmax(Q K' / raiz(d_k)) V. Devuelve la salida y los pesos."""
    puntajes = Q @ np.swapaxes(K, -1, -2) / np.sqrt(Q.shape[-1])
    if mascara is not None:
        puntajes = np.where(mascara, puntajes, -1e9)
    pesos = softmax(puntajes)
    return pesos @ V, pesos


def normalizacion_capa(x, eps=1e-5):
    media = x.mean(axis=-1, keepdims=True)
    varianza = x.var(axis=-1, keepdims=True)
    return (x - media) / np.sqrt(varianza + eps)


class AtencionMultiCabeza:
    def __init__(self, d_modelo, cabezas, rng):
        if d_modelo % cabezas:
            raise ValueError("d_modelo debe ser divisible entre cabezas")
        self.cabezas = cabezas
        escala = 1 / np.sqrt(d_modelo)
        self.Wq, self.Wk, self.Wv, self.Wo = (
            rng.normal(0, escala, (d_modelo, d_modelo)) for _ in range(4)
        )

    def _separar(self, x):
        """(n, d_modelo) -> (cabezas, n, d_modelo / cabezas)."""
        n, d = x.shape
        return x.reshape(n, self.cabezas, d // self.cabezas).transpose(1, 0, 2)

    def __call__(self, x, mascara=None):
        Q = self._separar(x @ self.Wq)
        K = self._separar(x @ self.Wk)
        V = self._separar(x @ self.Wv)
        salida, self.pesos = atencion(Q, K, V, mascara)
        unida = salida.transpose(1, 0, 2).reshape(x.shape)
        return unida @ self.Wo


class BloqueCodificador:
    def __init__(self, d_modelo=16, cabezas=4, d_oculta=64, semilla=0):
        rng = np.random.default_rng(semilla)
        self.atencion = AtencionMultiCabeza(d_modelo, cabezas, rng)
        self.W1 = rng.normal(0, 1 / np.sqrt(d_modelo), (d_modelo, d_oculta))
        self.W2 = rng.normal(0, 1 / np.sqrt(d_oculta), (d_oculta, d_modelo))
        self.b1 = np.zeros(d_oculta)
        self.b2 = np.zeros(d_modelo)

    def feed_forward(self, x):
        return np.maximum(x @ self.W1 + self.b1, 0) @ self.W2 + self.b2

    def __call__(self, x, mascara=None):
        x = normalizacion_capa(x + self.atencion(x, mascara))
        return normalizacion_capa(x + self.feed_forward(x))


def graficar(pesos, tokens, archivo):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ejes = plt.subplots(1, len(pesos), figsize=(3.2 * len(pesos), 3.4))
    for i, (eje, P) in enumerate(zip(ejes, pesos)):
        eje.imshow(P, vmin=0, vmax=1, cmap="viridis")
        eje.set_title(f"Cabeza {i + 1}")
        eje.set_xticks(range(len(tokens)), tokens, rotation=90)
        eje.set_yticks(range(len(tokens)), tokens)
    fig.tight_layout()
    fig.savefig(archivo, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    tokens = ["el", "gato", "come", "pescado", "fresco"]
    d_modelo = 16
    rng = np.random.default_rng(1)
    embeddings = rng.normal(0, 1, (len(tokens), d_modelo))
    x = embeddings + codificacion_posicional(len(tokens), d_modelo)

    bloque = BloqueCodificador(d_modelo=d_modelo, cabezas=4)
    salida = bloque(x, mascara_causal(len(tokens)))
    print("entrada:", x.shape, "salida:", salida.shape)
    print("pesos de la cabeza 1:")
    print(bloque.atencion.pesos[0].round(2))
    graficar(bloque.atencion.pesos, tokens, "atencion.png")
