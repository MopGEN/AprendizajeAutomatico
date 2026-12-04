# Máquinas de vectores de soporte (SVM)

Una **SVM** es un clasificador de **aprendizaje supervisado**. Entre todas las
fronteras que separan dos clases, elige la que deja el **margen** más ancho.

## Idea general

La frontera lineal es `w·x + b = 0` y la predicción es el signo de `w·x + b`.
El ancho del margen es `2 / ||w||`, así que maximizarlo equivale a minimizar:

```
1/2 ||w||² + C Σ ξᵢ      con  yᵢ (w·xᵢ + b) ≥ 1 - ξᵢ ,  ξᵢ ≥ 0
```

- `ξᵢ` mide cuánto invade el margen cada punto.
- `C` controla el castigo: un `C` grande tolera menos errores; uno pequeño da un
  margen más ancho.

## Problema dual y vectores de soporte

El código resuelve la forma dual, con una variable `αᵢ` por punto:

```
min 1/2 Σᵢⱼ αᵢ αⱼ yᵢ yⱼ K(xᵢ, xⱼ) - Σᵢ αᵢ      con 0 ≤ αᵢ ≤ C ,  Σ αᵢ yᵢ = 0
```

Solo los puntos con `αᵢ > 0` influyen en la frontera: son los **vectores de
soporte**.

## Kernels

| Kernel | Fórmula | Frontera |
|---|---|---|
| Lineal | `a·b` | Recta o hiperplano |
| RBF | `exp(-γ ||a - b||²)` | Curva |

Un `γ` grande hace que cada punto influya solo muy cerca, con riesgo de
**sobreajuste**.

## Cómo se entrena (SMO)

Como `Σ αᵢ yᵢ = 0`, no se puede mover una sola `α`. En cada paso se eligen las
dos que más violan las condiciones de optimalidad, se calcula el mejor paso y se
recorta para que sigan entre `0` y `C`.

## Ejecutar

```
python svm.py
python -m unittest svm_unit_tests -v
```

`svm.py` compara ambos kernels sobre dos anillos concentricos y guarda la figura
`svm_frontera.png`.

![Fronteras de decisión](svm_frontera.png)

## Límites

- La matriz del kernel crece con `N²`, así que no sirve para conjuntos grandes.
- Es sensible a la escala de las variables: conviene estandarizarlas.
- Esta versión solo clasifica dos clases.
