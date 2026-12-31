# Prácticas de Deep Learning

Repositorio de aprendizaje con mis primeros pasos en **Deep Learning** usando **PyTorch**. Aquí practico el flujo completo con dos datasets: **MNIST** (redes fully connected) y **CIFAR-10** (MLP, CNN y transfer learning con ResNet18). El objetivo es entender carga de datos, normalización, entrenamiento, evaluación y guardado de modelos.

## Contenido

- `MNIST/processMNIST.ipynb`: notebook principal de MNIST. Lee los archivos `.idx` con NumPy, normaliza las imágenes, entrena una red fully connected con PyTorch, evalúa en validación/test, guarda el modelo y prueba una predicción con una imagen aleatoria.
- `MNIST/modelMNIST.pth`: pesos de una de las corridas del notebook.
- `CIFAR-10/Analysis.ipynb`: compara un MLP baseline contra ResNet18 preentrenada usada como extractor de características (pesos congelados y una capa lineal nueva entrenada encima).
- `CIFAR-10/CNN.ipynb`: pruebas con MLP baseline y varias variantes de CNN (secuencial, clase propia, inicialización Kaiming, BatchNorm y una CNN más profunda).
- Datos de MNIST (`MNIST/*.idx`, ~55 MB) y CIFAR-10 (`CIFAR-10/cifar-10-batches-py/`, ~177 MB): incluidos para ejecutar los notebooks sin descargas adicionales. El archivo `cifar-10-python.tar.gz` no se versiona porque supera el límite de 100 MB por archivo de GitHub.
- `requirements.txt`: dependencias para ejecutar los notebooks.

## Resultados de los notebooks

### MNIST

| Experimento | Configuración | Resultado |
|---|---|---:|
| Primera red | 784 → 1000 (ReLU) → 10, SGD lr=0.05, 5 epochs | Accuracy test **92.41%** |
| Ajuste de learning rate | Misma arquitectura, SGD lr=0.482, 10 epochs | Accuracy validación **96.03%** / test **95.93%** |
| Experimento con Adam | 784 → 1000 → 1000 → 10, Adam lr=0.01, 5 epochs | Accuracy validación **96.62%** |

> Las celdas de experimentos con Momentum y RMSprop se interrumpieron manualmente, así que no se toman como resultados finales.

### CIFAR-10 (`Analysis.ipynb`)

| Experimento | Configuración | Accuracy test |
|---|---|---:|
| MLP baseline | 3072 → 256 (ReLU) → 256 (ReLU) → 10, Adam lr=5e-4, 5 epochs | **51.81%** |
| ResNet18 congelada + capa lineal | ResNet18 preentrenada como extractor de características, Adam lr=3e-4, 5 epochs | **45.83%** |

### CIFAR-10 (`CNN.ipynb`)

| Experimento | Configuración | Accuracy reportada |
|---|---|---:|
| MLP baseline | 3072 → 256 → 256 → 10, Adam lr=1e-4, 5 epochs | 58.85% |
| CNN secuencial | Conv 3→16 → Conv 16→32 → MaxPool → Linear, Adam lr=1e-4, 5 epochs | 60.97% |
| CNN con clase propia (`CNN_class1`) | Misma arquitectura anterior como `nn.Module` | 60.02% |
| CNN + inicialización Kaiming (`CNN_class2`) | Igual que la anterior + Kaiming uniform en la primera convolución | 64.43% |
| Repetición con `CNN_class2` | La celda de entrenamiento instanció `CNN_class2` en lugar de la clase con BatchNorm (`CNN_class3`) | 63.33% |
| CNN profunda (`CNN_class4` con BatchNorm) | Dos bloques conv (16→32 y 64→128) + BatchNorm + capa lineal, Adam lr=0.01, 5 epochs | **76.93%** |

> **Limitación:** en `CNN.ipynb` el sampler de validación usa el mismo rango que el de entrenamiento (`range(50000)`), por lo que esas accuracy corresponden a datos vistos durante el entrenamiento, no a un conjunto de validación separado; además no se calculó accuracy de test. Queda pendiente corregir el split y reentrenar. El repo es de práctica: prioriza claridad y aprendizaje sobre optimización.

## Cómo ejecutar

```bash
pip install -r requirements.txt
jupyter notebook
```

Abre el notebook desde la raíz del repositorio o desde su subcarpeta (`MNIST/` o `CIFAR-10/`). Los notebooks detectan automáticamente su carpeta de datos. Si faltan los archivos de CIFAR-10, `torchvision` los descarga; el modelo de MNIST se guarda como `MNIST/modelMNIST.pth`.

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
├── CIFAR-10/
│   ├── Analysis.ipynb
│   ├── CNN.ipynb
│   └── cifar-10-batches-py/
│       ├── batches.meta
│       ├── data_batch_1
│       ├── data_batch_2
│       ├── data_batch_3
│       ├── data_batch_4
│       ├── data_batch_5
│       └── test_batch
├── .gitignore
├── requirements.txt
└── README.md
```

## Stack

Python · NumPy · PyTorch · torchvision · Matplotlib · Jupyter Notebook

## Autor

**Edwin Mejía** — [@EdwinMejiaMarin](https://github.com/EdwinMejiaMarin) · [LinkedIn](https://www.linkedin.com/in/edwin-andres-mejia-marin-6a3646368/)
