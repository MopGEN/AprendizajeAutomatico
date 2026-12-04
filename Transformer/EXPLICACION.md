# Redes Transformer

Un **Transformer** es una red neuronal para secuencias que usa **atención** en
lugar de recorrer los elementos uno por uno: cada token puede consultar
directamente a los demás.

## Atención

Cada token genera tres vectores: **consulta** (Q), **clave** (K) y **valor** (V).

```
Atención(Q, K, V) = softmax(Q Kᵀ / √d_k) V
```

1. `Q Kᵀ` mide qué tan relacionada está cada consulta con cada clave.
2. Dividir entre `√d_k` evita que el softmax se sature.
3. El softmax convierte los puntajes en pesos que suman 1.
4. La salida es el promedio ponderado de los valores.

## Piezas del bloque codificador

| Pieza | Para qué sirve |
|---|---|
| Codificación posicional | La atención no conoce el orden; se suman senos y cosenos |
| Varias cabezas | Cada una puede fijarse en relaciones distintas |
| Conexión residual | Suma la entrada a la salida para facilitar el entrenamiento |
| Normalización de capa | Mantiene estable la escala de los valores |
| Feed-forward | Transforma cada posición por separado |

La **máscara causal** impide mirar tokens futuros; se usa al generar texto.

## Ejecutar

```
python transformer.py
python -m unittest transformer_unit_tests -v
```

`transformer.py` procesa una frase corta y guarda los pesos de cada cabeza en
`atencion.png`.

![Pesos de atención](atencion.png)

## Alcance

Esta implementación solo hace el paso hacia adelante con pesos aleatorios. Los
mapas de atención muestran el mecanismo, no relaciones aprendidas entre las
palabras. Faltan el entrenamiento, el decodificador completo y un tokenizador.
