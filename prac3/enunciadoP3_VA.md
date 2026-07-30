VISIÓN ARTIFICIAL
Práctica 3: Cálculo de correspondencias entre diferentes vistas

El objetivo de esta práctica es crear una aplicación que se encargue de obtener correspondencias entre personas en diferentes vistas proporcionadas por un sistema multi-cámara. Para probar la aplicación, se utilizarán conjuntos de datos de CMU Panoptic (http://domedb.perception.cs.cmu.edu/). Cada uno de estos conjuntos de datos contiene las secuencias de vídeo, obtenidas por múltiples cámaras, de diferentes escenas en las que aparecen varias personas. Además de estas secuencias, por cada frame, se proporciona información adicional relativa a las posiciones 2D (de cada vista) y 3D (de la escena) de una serie de puntos principales asociados con distintas partes del cuerpo de las personas (cuello, hombro izquierdo, hombro derecho, …). En esta práctica, utilizaremos la secuencia de imágenes de 5 cámaras y las posiciones 2D de los puntos principales de las personas que aparecen en cada frame. La información de cada conjunto de datos estará disponible en un fichero JSON. Todos estos datos pueden descargarse desde la siguiente dirección: https://tinyurl.com/39unmfbr

## Interfaz de usuario

La figura 1 muestra una posible interfaz de usuario de la aplicación. En la parte superior hay 2 visores que permiten mostrar las imágenes de dos vistas para un mismo instante. Debajo de cada visor, hay un selector que permite al usuario seleccionar la cámara asociada al visor. En la parte inferior aparecen otros elementos relacionados con el funcionamiento de la aplicación. El primero de ellos es el botón “Load data”, que se utilizará para que el usuario pueda cargar un determinado conjunto de datos. Al pulsar sobre ese botón, se abrirá un diálogo de navegación de archivos a través del cual se podrá seleccionar un fichero JSON que contendrá la información de la secuencia. Una vez cargada la secuencia, el usuario podrá reproducirla o pausarla mediante el botón play/pause. El progreso de la secuencia se irá reflejado en la barra de desplazamiento situada a la derecha de este botón. Dicha barra de desplazamiento podrá utilizarse también para avanzar o retroceder en la secuencia. Por ultimo, la velocidad a la que avanza la secuencia podrá modificarse a través de la opción “Step”, indicando el tiempo de avance en milisegundos.

[Figura 1: Interfaz de usuario de la aplicación]

Cuando el usuario haya cargado una secuencia, el programa realizará los emparejamientos de las personas que aparezcan en las dos vistas seleccionadas de la escena. El resultado de estos emparejamientos deberá reflejarse en los visores de la interfaz. Por ejemplo, en la figura 1, cada persona se identifica con un color en una de las vistas y se usa ese mismo color para marcar la persona emparejada en la otra vista.

## Formato y organización de los datos

Los datos de una secuencia están compuestos por un fichero JSON y un directorio (data) a partir del cual existen varios directorios que contienen las diferentes imágenes de cada cámara (1 directorio por cámara). El fichero JSON está organizado como una lista de elementos, dónde cada elemento se corresponde con un frame. A su vez, cada frame está representado como un diccionario que almacena la información de las distintas cámaras. Así, en este diccionario, la clave es el nombre la cámara (camera1, camera2, camera3, camera4, camera5) y el valor otro diccionario en el que se almacenan los siguientes campos:

* “file”: ruta relativa al fichero que contiene la imagen actual para la cámara asociada. Esta ruta contiene la secuencia de directorios desde el directorio “data”. Para construir la ruta absoluta al fichero, hay que concatenar la ruta en la que se encuentra el fichero JSON y la ruta especificada en este campo.
* “people”: información sobre las personas detectadas en la escena desde la cámara asociada. Esta información se organiza como una lista en la que cada elemento representa una persona. Los datos de cada persona están estructurados como un diccionario con los siguientes campos:
  - “joints”: diccionario con las posiciones 2D (en la imagen) de los puntos principales de la persona. La clave del diccionario es un identificador numérico en formato texto asociado con cada punto principal. La figura 2 muestra la relación que existe entre estos identificadores y las distintas partes del cuerpo. El valor asociado con cada clave contiene las coordenadas del punto en imagen, representadas como una lista de 2 elementos enteros.
  - “bounding_box”: lista de 4 elementos enteros que representa la región rectangular de la imagen en la que se enmarcan los puntos principales de la persona. El primer y segundo elemento son la columna y fila de la esquina superior izquierda y el tercero y cuarto la columna y fila de la esquina inferior derecha. Los datos de este campo son utilizados para dibujar el rectángulo asociado con cada persona en la figura 1.

Identificadores de puntos principales:
0: cuello
1: nariz
2: centro del cuerpo
3: hombro izquierdo
4: codo izquierdo
5: muñeca izquierda
6: cadera izquierda
7: rodilla izquierda
8: tobillo izquierdo
9: hombro derecho
10: codo derecho
11: muñeca derecha
12: cadera derecha
13: rodilla derecha
14: tobillo derecho
15: ojo izquierdo
16: oreja izquierda
17: ojo derecho
18: oreja derecha

[Figura 2: Relación entre identificadores de puntos principales y partes del cuerpo]

## Desarrollo de una solución

Para realizar la puesta en correspondencia de las personas en las diferentes vistas se utilizarán como puntos característicos los puntos principales indicados en el archivo JSON. Estos puntos, como se ha comentado ya, se corresponden con partes concretas del cuerpo de la persona, por lo que sólo es necesario comparar cada uno de ellos con puntos del mismo tipo en la otra vista. Esta comparación debe llevarse a cabo mediante descriptores que representen el contenido de una ventana de imagen alrededor del punto y que mantengan propiedades de invarianza ante transformaciones relacionadas con cambios en el punto de vista o cambios de iluminación. Los descriptores tratados en el tema 3 de la asignatura (SIFT, SURF, ORB) mantienen estas propiedades, pero no son adecuados para nuestro problema porque requieren que la región de imagen presente un nivel de textura medio/alto y las regiones de nuestros conjuntos de datos tienen en general un grado de textura muy bajo. Esto puede confirmarse en las imágenes de la figura 3, en las que se han marcado las regiones asociadas con los puntos principales de las personas. Como puede observarse en esta figura, en muchos casos el contenido de las regiones se corresponde con una zona uniforme de la imagen.

Como alternativa a los descriptores tratados en el tema 3, utilizaremos histogramas de color de las regiones de imagen. Concretamente, trabajaremos con el espacio de color HSV y calcularemos, por cada punto principal, considerando una ventana centrada en el punto, el histograma de los planos H y S, que son los que contienen la información de color. El hecho de obviar el último plano permite que el descriptor utilizado sea invariante a los cambios de iluminación.

La comparación de personas en las dos vistas se llevará a cabo comparando los histogramas de sus puntos principales y obteniendo el valor medio de similitud entre ellos. De manera más formal, considerando que Hp1 y Hp2 almacenan los histogramas de los distintos puntos principales de dos personas (p1 y p2) en 2 vistas diferentes, la similitud entre estas dos personas se calculará de la siguiente forma:

similitudP(p1, p2) = (∑ similitudH(Hp1[j], Hp2[j])) / nComunes  (para todo j común a p1 y p2)

La expresión anterior indica que el calculo de similitud entre histogramas (similitudH) se realizará entre puntos principales (j) del mismo tipo, siempre que el punto en cuestión esté disponible en las dos personas (condición del sumatorio). Tras sumar los valores de similitud entre histogramas (similitudH), el resultado será normalizado dividiendo entre el número de puntos comunes en las dos personas (nComunes). Esto proporcionará un valor final que indicará el grado de similitud entre las personas p1 y p2 (similitudP).

Para calcular el histograma de cada región se considerará una ventana cuadrada centrada en el punto principal. El tamaño de esta ventana deberá fijarse experimentalmente, aunque se recomienda considerar un rango entre 31 y 41. Por otro lado, el número de valores de los planos H y S (número de bins del histograma – parámetro histSize de calcHist) debe ser reducido, puesto que las ventanas de imagen sobre las que se van a calcular son pequeñas. Así no se recomienda utilizar un número de bins superior a 30, aunque este valor también deberá fijarse experimentalmente.

[Figura 3: Regiones de interés de las personas de las dos vistas]

Una vez comparadas todas las personas de una vista con todas las personas de la otra vista, se obtienen los diferentes valores de similitud que permiten decidir cómo realizar el emparejamiento. Para ello, los valores obtenidos deben organizarse en una matriz (matriz de correspondencias). Cada fila de esta matriz representa una persona de una vista y cada columna una persona de la otra vista. El valor para una fila p1 y columna p2 de esta matriz se corresponde con similitudP(p1, p2). La figura 4 muestra un ejemplo de esta matriz considerando 3 personas en cada vista.

[Figura 4: Matriz de correspondencias entre 2 vistas con 3 personas en cada vista]

Como puede observarse en esta matriz, si se escoge individualmente el mejor candidato en la vista 2 para cada persona de la vista 1 sin hacer un análisis global, una misma persona de una vista puede terminar siendo emparejada con 2 personas distintas de la otra vista. Así, en el ejemplo de la figura 4, a las personas 1 y 2 de la vista 1 les correspondería como mejor candidato la persona 0 de la vista 2 (ver figura 5.a). Como el emparejamiento entre las dos vistas debe ser único, esta solución no es válida.

[Figura 5: Emparejamientos considerando los resultados individuales de cada persona (a) frente a emparejamientos realizando una análisis global de la matriz (b)]

La solución para evitar estos casos es calcular la suma de las similitudes para todas las posibles combinaciones de emparejamientos y escoger aquella que maximiza esa suma. La figura 6 muestra esta idea. Asumiendo que obtenemos la matriz de correspondencias de la figura 4, podemos generar una tabla en la que cada columna se corresponda con una persona de la vista 1 y cada fila con una combinación diferente de personas de la vista 2. El valor total T para cada combinación P de la tabla se calcula como ∑Mc[i][P[i]], para i desde 0 hasta 2, proporcionando los valores que se muestran en la última columna. Como puede observarse, la última combinación es la que proporciona el valor mayor de T, por lo que dicha combinación sería la seleccionada para obtener el emparejamiento final. Así, la persona 0 de la vista 1 se correspondería con la persona 2 de la vista 2, la 1 de la vista 1 con la 1 de la vista 2 y la 2 de la vista 1 con la 0 de la vista 2.

[Figura 6: Tabla de medidas globales de similitud considerando los distintos posibles emparejamientos]

## Ampliaciones

Dentro de las posibles ampliaciones de esta práctica, se propone incluir la posibilidad de detectar qué personas se encuentran ocluidas en las vistas seleccionadas por el usuario. Esta detección permitirá, en algunos casos, evitar emparejamientos erróneos, por lo que debe realizarse antes de obtener las correspondencias entre las 2 vistas. Así, si se detecta que una persona se encuentra ocluida en alguna vista, esta persona no debe tenerse en cuenta en los emparejamientos que se realicen con la otra vista.

Las figuras 7 y 8 muestran los resultados de los emparejamientos sin tener en cuenta las oclusiones (figura 7) y detectando las oclusiones antes de llevar a cabo los emparejamientos (figura 8). Como puede observarse en la figura 7, en la primera vista hay una persona ocluida que, al no ser detectada como tal, provoca emparejamientos erróneos. En la figura 8, sin embargo, al descartar a la persona ocluida de la primera vista, se generan correspondencias correctas para las otras dos personas de la escena.

[Figura 7: Emparejamientos sin detección previa de oclusiones]
[Figura 8: Emparejamientos con detección previa de oclusiones. El rectángulo negro se usa para indicar persona ocluida (camera1) o persona sin emparejamiento (camera2)]

Para detectar si una persona se encuentra ocluida puede utilizarse la región rectangular asociada. Un posible criterio podría ser el siguiente: sea r1 la región rectangular de la persona p1 con área a1 y r2 la región rectangular de la persona p2 con área a2, si el área de intersección entre r1 y r2 es aC, podemos considerar que la persona p1 se encuentra ocluida por la persona p2 si a1 es menor que a2 y aC/a1 es mayor que un valor cercano a 1.
Además de esta ampliación, pueden proponerse otras relacionadas con cualquier mejora de los objetivos de la práctica.

## Utilidades

OpenCV
- calcHist: calcula el histograma de una o varias imágenes sobre los canales especificados.
- compareHist: compara dos histogramas, siguiendo el método indicado por parámetro, y devuelve un valor que indica el grado de similitud entre ellos.

Paquetes adicionales
- json: carga de archivos JSON.
- itertools: se recomienda el uso de este paquete para crear los posibles emparejamientos entre personas de las dos vistas (combinaciones de la tabla de la figura 6).
- shapely: análisis de estructuras geométricas. Puede ser de utilidad para la ampliación propuesta sobre detección de oclusiones.