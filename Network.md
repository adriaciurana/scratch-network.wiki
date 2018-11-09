# Network

Es el objeto que encapsula todo el proceso de la red neuronal y ayuda a interaccionar con el usuario.

Ademas implementa las funcionalidades que necesita el usuario para poder crear, entrenar, guardar y cargar la red.

### Creación

Para empezar a crear la red neuronal debemos crear un objeto Network:

```python
net = Network()
```

Para crear capas se debe usar el método ```net.Node```, ```net.add``` o ```net(...)``` (todos equivalentes). Este permite crear un nodo y poder relacionarlo con otros nodos:

```python
node = net.Node(Layer, 'nombre', ...)
node = net.add(Layer, 'nombre', ...)
node = net(Layer, 'nombre', ...)
```

Podemos usar el método ```__call__```, para unir el nodo anterior a siguiente o de lo contrario podemos usar los metodos ```addPrev```, ```addNext```. 

De esta forma podemos crear el grafo que nos interese con bifurcaciones, uniones, etc. Aunque cabe recordar que no pueden existir ciclos propios de los grafos DAG.

Algunos ejemplos de las capas más representativas y como conectarlas:

```python
# Creando nodos y haciendo uso del método __call__
x1 = net.Node(Input, "Input", [28, 28, 1])
x2 = net.Node(Conv2D, "Convolucion", num_filters=32, kernel_size=(3,3))(x1)

# Creando nodos únicamente
x3 = net.Node(ReLU, "ReLU")
x4 = net.Node(Pooling2D, "Pooling2D", 'max', (5, 5), (1, 1), 'valid')

# Creando la relación x2->x3, x3->x4
x3.addPrev(x2).addNext(x4)
```

### Compilación

A diferencia de Tensorflow no se crea un grafo computado, sino que se hace un eager execution. 

```python
net.compile(inputs=[...], outputs=[...], losses=[...], metrics=[...], optimizer=SGD(...))
```

A este método es necesario pasarle las entradas que tendrá la red, las salidas, las funciones de perdida y las métricas y el optimizador que se usarán en el proceso de aprendizaje. Veamos el siguiente ejemplo:

```python
l1 = net.Node(MSE, "MSE")
l2 = net.Node(MSE, "MSE")
m1 = net.Node(Accuracy, "Accuracy")

net.compile(
	inputs=[x], 
	outputs=[y], 
	losses=[l1, l2], 
	metrics=[m1], 
	optimizer=AdaGrad()
)
```



El proceso de compilación se encarga de:

- Inicializar todas las estructuras necesarias para el entrenamiento y pesos.
- Calcular los tamaños de las capas.
- Realizar tests para verificar si existen ciclos, si están las entradas y salidas bien conectadas.



### Entrenamiento

Existen distintas formas de entrenar una red neuronal, podemos:

Implementar por nuestro lado la gestión de las épocas e iteraciones y luego podremos usar ``` net.train_batch(Xbatch, Ybatch)```para enviar esta información a la red.

Usar el metodo ``` net.fit(X, Y, epochs, batch_size, ...)```, este método se encarga de todo este proceso. Los parámetros obligatorios son X, Y, el numero de épocas y el tamaño del batch.

Aunque este método permite muchas más opciones que nos permitirán tener una mejor gestión de lo que sucede en el proceso de aprendizaje:

- Usar Xval y Yval como conjuntos de validación dentro del entrenamiento.
- shuffle: mezcla tanto los datos de training como los de validación.
- iterations: define un máximo de iteraciones.
  - training: máximo de iteraciones para el training.
  - validation: máximo de iteraciones para la validación.
- Usar una lista de callbacks que permitirán realizar distintas operaciones en la red justo antes de realizar el entrenamiento del batch o posterior al entrenamiento. Se destaca el PrettyMonitor como monitor para ver el aprendizaje de la red.

```python
iterations = {
	'training': 1000,
	'validation': 1,
}
callbacks = [PrettyMonitor(PrettyMonitor.TRAINING, 1), PrettyMonitor(PrettyMonitor.VALIDATION)]
net.fit(
	X={'Input': images_train}, 
	Y={'Label': labels_train}, 
	epochs=10, 
	batch_size=128, 
	Xval={'Input': images_train}, 
	Yval={'Label': labels_train}, 
	shuffle=True, 
	iterations=iterations,
	callbacks=callbacks)
```


También se tiene acceso a los métodos ```net.validation_batch(X, Y)``` y ```net.test_batch(X, Y)``` que permitirán ejecutar la red en un modo de no aprendizaje pero que si calcularán tanto las funciones de perdida (losses) como las métricas.

### Predicción

Una vez nuestra red esta entrenada podemos usar el método ```net.predict(X)``` para obtener los valores de la predicción.

### Otras utilidades

Existen otros métodos interesantes dentro de ```Network```:

- ```net.get_losses()``` devuelve el valor de las losses del ultimo forward.
- ```net.get_metrics()``` devuelve el valor de las métricas del ultimo forward.
- ```net.monitoring()``` imprime una simple monitorizacion del ultimo forward.
- ```net.plot(filename)``` permite crear una imagen que representa el grafo de la red.
- ```net.get_weights(label)``` devuelve los pesos a partir del label de un nodo. 
- ```net.set_layer(label, ...)``` permite usar el método set de una capa.
- ```net.save(filename, freeze=True/False)``` guarda la red en un fichero hfd. Permite congelar la red o guardarla completamente junto al optimizador.
- ```net.load(filename)``` carga la red neuronal.

