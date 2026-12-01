# Proyecto modular de ML: precios de vivienda

## 1. Descripción del problema y del conjunto de datos

### Problema

El objetivo es predecir el valor mediano de las viviendas de una zona censal de California a partir de las características de esa zona. Es un problema de **regresión**, porque la variable a predecir es numérica y continua.

Cada fila del conjunto de datos describe una **zona censal**, no una vivienda individual. Por eso una predicción es una estimación del valor mediano de las viviendas de esa zona, no debe interpretarse como el precio de una casa específica.

### Conjunto de datos

Se utiliza `housing.csv`, con 20,640 filas y 10 columnas:

| Columna | Descripción |
|---|---|
| `longitude`, `latitude` | Ubicación geográfica de la zona |
| `housing_median_age` | Edad mediana de las viviendas |
| `total_rooms` | Total de habitaciones en la zona |
| `total_bedrooms` | Total de recámaras en la zona (tiene 207 valores faltantes) |
| `population` | Población de la zona |
| `households` | Número de hogares |
| `median_income` | Ingreso mediano de los hogares |
| `ocean_proximity` | Cercanía al océano (variable categórica) |
| `median_house_value` | **Variable objetivo:** valor mediano de las viviendas, en dólares |

### Preparación de los datos

- Se eliminan las filas con valores faltantes (207 filas, 1% del total), por lo que se trabaja con 20,433 registros.
- Se crean dos variables a partir de las originales: `rooms_per_household` y `bedrooms_per_household`.
- Los datos se dividen en 60% entrenamiento, 20% validación y 20% prueba, con la semilla 42.
- El preprocesamiento (estandarización de las variables numéricas y codificación de `ocean_proximity`) se ajusta únicamente con los datos de entrenamiento.

## 2. Integrantes

| Nombre | Usuario de GitHub | Aporte |
|---|---|---|
| Maria Gabriela Salas Romo | mariasalas0350-design | Datos y preprocesamiento |
| Santiago Olivares Legaspi | santiagoolivares4510-hash | Modelos y evaluación |

## 3. Organización de los archivos

```
Proyecto-moular-de-ML/
├── datos/
│   └── housing.csv            # Conjunto de datos
├── notebooks/
│   └── actividad_01_housing.py  # Notebook original de Marimo (referencia, sin respuestas)
├── src/
│   ├── __init__.py
│   ├── config.py              # Rutas, variables, semilla y proporciones
│   ├── io.py                  # Carga de datos y separación de X / y
│   ├── train_test_split.py    # División en entrenamiento, validación y prueba
│   ├── preprocessor.py        # Variables nuevas y preprocesamiento
│   ├── models.py              # Modelos y pipelines
│   └── evaluation.py          # Métricas, comparación y evaluación final
├── train.py                   # Archivo principal que coordina el flujo
├── requirements.txt           # Dependencias
└── README.md
```

El proyecto parte de la actividad `actividad_01_housing.py` del repositorio del curso (carpeta `01_ml_recap`), cuyo notebook de Marimo se reorganizó en módulos.

## 4. Instalación de dependencias y ubicación de los datos

### Requisitos

- Python 3.11 o superior
- Git

### Instalación

1. Clonar el repositorio en la carpeta donde se guardará el proyecto:

```bash
git clone https://github.com/mariasalas0350-design/Proyecto-modular-de-ML.git
```

2. Crear y activar un entorno virtual: (Opcional pero recomendado) 

```bash
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Mac / Linux
```

3. Instalar las dependencias:

```bash
pip install -r requirements.txt
```

Las dependencias son `pandas` y `scikit-learn`.

### Ubicación de los datos

El conjunto de datos ya está incluido en el repositorio, en `datos/housing.csv`, y no hace falta descargarlo. La ruta se define en `src/config.py`.

Si el archivo faltara, se puede descargar desde el repositorio del curso y colocarlo en la carpeta `datos/` con el nombre `housing.csv`:

https://raw.githubusercontent.com/IvTole/Intro_IA_ML_CUGDL/refs/heads/main/data/housing/housing.csv

## 5. Comandos para ejecutar el proyecto

Con las dependencias instaladas y desde la raíz del repositorio:

```bash
python train.py
```

El script carga `datos/housing.csv`, elimina los nulos, separa X / y, divide los datos en entrenamiento (60%), validación (20%) y prueba (20%) y crea las variables nuevas. Después compara los tres modelos en validación, elige el de menor MAE de validación y lo evalúa una sola vez en prueba. Imprime la tabla de comparación, el modelo elegido y su MAE y RMSE en prueba.

## 6. Modelos utilizados, resultados e interpretación

### Modelos

| Modelo | Configuración |
|---|---|
| Regresión lineal | Valores por defecto |
| Árbol de decisión | `max_depth=6`, `random_state=42` |
| Bosque aleatorio | `n_estimators=100`, `random_state=42` |

Se incluye además una referencia (`DummyRegressor` con la mediana de entrenamiento) para saber si los modelos aportan algo. Cada modelo va dentro de un `Pipeline` junto con el preprocesador, que se ajusta solo con entrenamiento. Todos usan la misma partición y la misma semilla. Las métricas son MAE y RMSE, en dólares.

### Resultados en validación

| Modelo | MAE entrenamiento | MAE validación | RMSE validación |
|---|---|---|---|
| Regresión lineal | 49,195 | 50,384 | 71,859 |
| Árbol de decisión | 45,789 | 48,081 | 68,629 |
| Bosque aleatorio | 12,477 | 33,150 | 50,117 |
| Referencia (mediana) | 88,597 | 86,833 | 117,527 |

Modelo elegido: **Bosque aleatorio**

Resultado en prueba: MAE = 33711.37, RMSE = 51026.94

### Interpretación

Los tres modelos lograron mejorar a la referencia, si siempre se predijera la mediana, el error promedio en validación sería de unos 86,833 dólares, mientras que con la regresión lineal baja a 50,384, con el árbol de decisión a 48,081 y con el bosque aleatorio a 33,150. Esto indica que las variables del conjunto de datos sí ayudan a estimar el valor de las viviendas. La regresión lineal y el árbol tuvieron un error casi igual en entrenamiento y en validación, lo que sugiere que no memorizan los datos, sino que son demasiado simples para captar toda la relación.

El bosque aleatorio fue el que menos se equivocó en validación, por lo que fue el modelo elegido, aunque su error en entrenamiento es mucho menor que en validación, es decir, ajusta muy bien lo que ya vio y le va peor con datos nuevos. Aun así, su resultado en prueba fue muy parecido al de validación, lo que sugiere que la elección del modelo no dependió de una partición en particular y que en promedio, se espera un error de unos 33,700 dólares al estimar el valor mediano de las viviendas de una zona. Por último, el RMSE salió más alto que el MAE en todos los modelos, ya que penaliza más los errores grandes, esto indica que algunas zonas se predicen bastante peor que el resto, lo que podría estar relacionado con los valores extremos que aparecieron en algunas variables.

## 7. Limitaciones y problemas conocidos

- La comparación usa una sola partición; los resultados podrían cambiar con otra semilla o con validación cruzada.
- No se ajustaron hiperparámetros: se usaron los valores fijos del enunciado.
- Solo se usaron MAE y RMSE; no se analizan los errores por zona ni por rango de precio.
- Cada fila es una zona censal, así que las predicciones no representan el precio de una casa individual.
- [Añade cualquier problema que encuentres al ejecutar.]

## 8. Tabla de contribuciones 

| Integrante | Usuario de GitHub | Contribución | Commit | Pull request |
|---|---|---|---|---|
| Maria Gabriela Salas Romo | mariasalas0350-design | config.py, io.py, train_test_split.py, preprocessor.py, README (secciones 1 a 4) | 989d382 | #1 |
| Santiago Olivares Legaspi | santiagoolivares4510-hash | models.py, evaluation.py, train.py, README (secciones 5 a 7) | ea2e6ff | #3 |

## 9. Reflexiones finales

### Santiago Olivares Legaspi:

**¿Qué implementé y qué decisiones técnicas tomé?**
Mi parte del proyecto consistió en trabajar con los archivos src/models.py, src/evaluation.py y train.py.
En models.py hice la función get_models(), donde puse los tres modelos que íbamos a utilizar (regresión lineal, árbol de decisión y bosque aleatorio). También hice construir_pipeline(), que se encarga de juntar el preprocesador con cada modelo.
Decidí incluir el preprocesamiento dentro del Pipeline para evitar que se utilizara información de los datos de validación o prueba al momento de hacer el escalado y la codificación. También me aseguré de que cada vez que se llamara a construir_pipeline() se creara un preprocesador nuevo, ya que no quería que un modelo utilizara el preprocesador que otro ya había ajustado. Algo más sencillo que hice fue utilizar la semilla que estaba en config.py en vez de poner directamente el 42, así, si queremos cambiarla después, solo tenemos que hacerlo en un archivo.
En evaluation.py agregué el DummyRegressor, que utiliza la mediana de los datos de entrenamiento. Lo hice principalmente para tener un punto de comparación y ver si nuestros modelos realmente estaban aprendiendo algo. También agregué el MAE de entrenamiento junto con el de validación para poder identificar si algún modelo estaba teniendo sobreajuste.
Por último, en train.py junté todo lo anterior. Desde ahí se cargan y dividen los datos, se crean las nuevas variables en los tres conjuntos y se comparan los modelos. Se selecciona el que tenga el menor MAE en validación, sin tomar en cuenta el modelo de referencia, y únicamente ese modelo se evalúa una vez con los datos de prueba, utilizando un pipeline nuevo.

**¿Cómo verifiqué mi aportación?**
Para probar que todo funcionara necesitaba también los archivos de mi compañera, ya que mi código dependía de ellos. Lo que hice fue crear una rama aparte y hacer un merge temporal de nuestras ramas para poder ejecutar python train.py y comprobar que funcionara todo el proceso.
Al ejecutarlo, el modelo que salió elegido fue el bosque aleatorio, con un MAE de 33,711.37 y un RMSE de 51,026.94 en los datos de prueba.
Durante el merge tuve un conflicto en train.py porque mi compañera también había modificado ese archivo. Lo solucioné dejando mi versión y revisé que no quedaran marcas del conflicto antes de volver a ejecutar el programa.

**¿Qué observé o aprendí al revisar el trabajo de otra persona?**
Cuando revisé el PR de mi compañera, me di cuenta de que en su descripción mencionaba que había probado la carga y la división de los datos, pero no las funciones crear_variables y build_preprocessor, que considero que son de las que más fácilmente podrían tener algún error.
Algo que aprendí con esto es que no basta con leer el código de otra persona, también es importante probarlo. De hecho, al intentar integrar nuestras partes fue cuando encontré el conflicto en train.py, que era uno de los archivos que originalmente me correspondían a mí.
También encontré un par de detalles en su README, como un comando git clone repetido y una URL a la que le faltaba un guion (modularde). Este último detalle me llamó la atención porque fue el mismo error por el que a mí me aparecía el mensaje "Repository not found" cuando intentaba clonar el repositorio.
Creo que nos habríamos ahorrado algunos problemas si hubiéramos respetado mejor el reparto de los archivos o, por lo menos, si nos hubiéramos avisado antes de modificar un archivo que le correspondía al otro.

**¿Qué mejoraría en la siguiente versión?**
Me gustaría utilizar validación cruzada en vez de hacer una sola división de los datos, ya que los resultados de la comparación podrían variar dependiendo de la semilla que utilicemos.
Probar diferentes hiperparámetros, como la profundidad del árbol o la cantidad de árboles del bosque, utilizando los datos de validación y sin tocar los de prueba.
Agregar algunas pruebas automáticas para comprobar que calcular_metricas funcione correctamente y que los pipelines no reutilicen el estado de otros modelos.
Revisar en qué rangos de precios o zonas se equivoca más el modelo. Me llamó la atención la diferencia entre el RMSE y el MAE, porque podría significar que algunas predicciones tienen errores bastante grandes.
Guardar el modelo que resulte elegido y la tabla de resultados en archivos, para no tener que volver a entrenar todo cada vez que necesite consultarlos.

### Maria Gabriela Salas

**¿Qué implementaste y qué decisión técnica tomaste?**
Yo implementé la parte de datos y preprocesamiento: config.py, io.py, train_test_split.py y preprocessor.py, a partir de mi notebook de Marimo de la actividad anterior. También fuí la encargada de crear el repositorio y de escribír las secciones 1 a 4 del README.

La decisión técnica más importante que tomé fue que build_preprocessor() devuelva el ColumnTransformer sin ajustar para que el ajuste ocurrá dentro del Pipeline, solo con los datos de entrenamiento, y no haya fuga de información hacia validación ni prueba. Otras decisiones fueron dejar la semilla, las proporciones y las listas de columnas en config.py, para que todos los módulos usen los mismos valores, y crear las variables rooms_per_household y bedrooms_per_household con una función aparte. Esa función opera fila por fila y no aprende nada de otros datos, así que se puede aplicar igual a los tres conjuntos. Eliminé las filas con valores nulos antes de dividir, porque era una pérdida pequeña, aunque reconozco que es una simplificación.

**¿Cómo verificaste tu aportación?**
Ejecuté load_data, separar_X_y y split_data desde la raíz del proyecto, cargaron 20,640 filas, se eliminaron 207 y quedaron 20,433 repartidas en 60/20/20, los assert confirman que los conjuntos no comparten filas. En el primer intento falló con un error porque no había guardado train_test_split.py y seguía con el esqueleto, así que aprendí a revisar el guardado antes de probar. Después verifiqué crear_variables, que fueron las dos columnas nuevas que se generan para las 20,433 filas sin nulos, y build_preprocessor. Mi compañero también probó mi rama junto con la suya, y python train.py corrió completo con el modelo de bosque aleatorio.

**¿Qué observaste o aprendiste al revisar el trabajo de otra persona?**
Al revisar el pull request de mi compañero aprendí a leer el código con criterios concretos, no solo a decir "está bien". Revisé, por ejemplo, que construir_pipeline cree un preprocesador nuevo en cada llamada para que los modelos no compartan estado, que crear_variables se aplique a los tres conjuntos antes de los pipelines, que el modelo se elija con el MAE de validación sin incluir la referencia y que prueba se use una sola vez. También detecté detalles que no rompían el código pero convenía mejorar, como que root_mean_squared_error exige scikit-learn 1.4 o más reciente y requirements.txt no fijaba la versión. Aprendí también a revisar bien mis commits y a guardar los cambios que haga antes de subirlos al repositorio, ya que mi compañero tuvo problemas al subir su rama por un descuido que tuve, pero aprendí de ello ya que ahora reviso y guardo los cambios que se van a realizar antes de hacer el pull request.

**¿Qué mejoraría en la siguiente versión?**
- Fijar la versión mínima de scikit-learn en requirements.txt.
- Manejar los valores extremos que aparecieron en las variables nuevas, por ejemplo con otra estrategia de transformación o revisando esos registros.
- Imputar los nulos de total_bedrooms dentro del pipeline en lugar de eliminar filas, para evitar el sesgo de descartarlas.
- Mover los hiperparámetros de los modelos a config.py y agregar pruebas automáticas para cada módulo.

En el flujo de trabajo con Git: comprobar bien la rama, guardar mis cambios y hacer push antes de abrir un pull request. 