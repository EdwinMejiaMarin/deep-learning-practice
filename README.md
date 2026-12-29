# Prácticas de Deep Learning

Repositorio de aprendizaje con mis primeros pasos en **Deep Learning** usando **PyTorch** y el dataset **MNIST**. El objetivo es practicar el flujo completo en un caso sencillo: cargar imágenes, normalizarlas, entrenar una red neuronal, evaluarla y guardar el modelo.

## Contenido

- `MNIST/processMNIST.ipynb`: notebook principal. Lee los archivos `.idx` de MNIST con NumPy, normaliza las imágenes, entrena una red fully connected con PyTorch, evalúa en validación/test, guarda el modelo y prueba una predicción con una imagen aleatoria.
- `MNIST/modelMNIST.pth`: pesos de una de las corridas del notebook.
- Archivos `.idx` de MNIST (~55 MB en total): incluidos para poder ejecutar el notebook sin descargas adicionales.
- `requirements.txt`: dependencias para ejecutar el notebook.

## Resultados de las corridas del notebook

| Experimento | Configuración | Resultado |
|---|---|---:|
| Primera red | 784 → 1000 (ReLU) → 10, SGD lr=0.05, 5 epochs | Accuracy test **92.41%** |
| Ajuste de learning rate | Misma arquitectura, SGD lr=0.482, 10 epochs | Accuracy validación **96.03%** / test **95.93%** |
| Experimento con Adam | 784 → 1000 → 1000 → 10, Adam lr=0.01, 5 epochs | Accuracy validación **96.62%** |

> Las celdas de experimentos con Momentum y RMSprop se interrumpieron manualmente, así que no se toman como resultados finales. El repo es de práctica: prioriza claridad sobre optimización.

## Cómo ejecutar

```bash
pip install -r requirements.txt
cd MNIST
jupyter notebook processMNIST.ipynb
```

El notebook detecta automáticamente la carpeta `MNIST` si se abre desde la raíz del repositorio o desde `MNIST/`. El modelo se guarda como `MNIST/modelMNIST.pth`.

## Estructura del repositorio

```text
deep-learning-practice/
├── MNIST/
│   ├── processMNIST.ipynb
│   ├── modelMNIST.pth
│   ├── train-images.idx3-ubyte
│   ├── train-labels.idx1-ubyte
│   ├── t10k-images.idx3-ubyte
│   └── t10k-labels.idx1-ubyte
├── .gitignore
├── requirements.txt
└── README.md
```

## Stack

Python · NumPy · PyTorch · Matplotlib · Jupyter Notebook

## Autor

**Edwin Mejía** — [@EdwinMejiaMarin](https://github.com/EdwinMejiaMarin) · [LinkedIn](https://www.linkedin.com/in/edwin-andres-mejia-marin-6a3646368/)
