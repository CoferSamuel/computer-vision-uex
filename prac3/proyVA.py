import os
import json
import sys

# Desactivar la integración OpenGL de XCB antes de importar Qt (evita crasheos)
os.environ['QT_XCB_GL_INTEGRATION'] = 'none'

from PySide6.QtGui import QPainter, QImage, QIcon
from PySide6.QtCore import Qt, QFile, QTimer, QSize
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QFileDialog,
    QLabel, QSlider, QPushButton, QComboBox, QSpinBox
)
from PySide6.QtUiTools import QUiLoader
import cv2
import numpy as np
import itertools

# Resolución estándar a la que se redimensionan las imágenes
ANCHO = 640
ALTO = 480

# Parámetros para descriptores
TAM_VENTANA = 35  # Tamaño de la ventana para el histograma
BINS_HIST = 25    # Número de compartimentos (bins) para H y S

# Colores fijos para los emparejamientos (BGR para OpenCV)
COLORES_FIJOS = [
    (255, 0, 0),    # Azul
    (0, 255, 0),    # Verde
    (0, 0, 255),    # Rojo
    (255, 255, 0),  # Cian
    (255, 0, 255),  # Magenta
    (0, 255, 255)   # Amarillo
]

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        # Cargar la interfaz de usuario
        ruta_ui = os.path.join(os.path.dirname(__file__), "mainwindow.ui") # Ruta al archivo de interfaz de usuario
        archivo_ui = QFile(ruta_ui) # Abrir el archivo .ui para cargar la interfaz
        archivo_ui.open(QFile.ReadOnly) # Abrir el archivo en modo lectura
        cargador = QUiLoader() # Crear un cargador de interfaces
        self.ui = cargador.load(archivo_ui, self) # Cargar la interfaz y asignarla a self.ui
        archivo_ui.close() # Cerrar el archivo después de cargar la interfaz

        self.setCentralWidget(self.ui.centralwidget) # Establecer el widget central de la ventana principal
        self.setStatusBar(self.ui.statusbar) # Establecer la barra de estado para mostrar mensajes al usuario

        # Estado interno de la aplicación
        self.datos_dataset = None             # Guarda la lista parseada del archivo JSON del multi-cámara
        self.dir_base = ""                    # Guarda el directorio base de donde sacamos las fotos
        self.indice_fotograma_actual = 0      # Índice entero del frame temporal actual
        self.esta_reproduciendo = False       # Estado booleano de la reproducción

        # Aquí guardamos las imágenes que vamos a pintar en la interfaz
        self.imagen_izq = np.zeros((ALTO, ANCHO, 3), dtype=np.uint8) # Inicializamos con imágenes negras para evitar errores de tipo al pintar antes de cargar datos
        self.imagen_der = np.zeros((ALTO, ANCHO, 3), dtype=np.uint8) # Lo mismo para la derecha
        self.imagenes_a_mostrar = []          # Lista de tuplas mapeando matrices a sus widgets visuales. Sirve para organizar el proceso de pintado en el método paintEvent.
        
        # Guardaremos aquí los resultados del emparejamiento para dibujar
        self.personas_izq = [] # Lista de diccionarios con datos de cada persona detectada en la cámara izquierda (bounding box, histogramas, etc.)
        self.personas_der = [] # Lo mismo para la derecha
        self.indices_matcheados = {} # Diccionario {indice_izq: indice_der}

        # Conexión dinámica de los widgets

        # Conectar los botones y elementos interactivos a sus respectivos métodos
        self.ui.btnLoadData.clicked.connect(self.cargar_dataset) # Botón para cargar el dataset JSON
        self.ui.btnPlayPause.clicked.connect(self.controlar_reproduccion) # Botón para controlar la reproducción (Play/Pause)
        self.ui.sliderProgress.valueChanged.connect(self.buscar_fotograma) # Slider para buscar un fotograma específico
        self.ui.spinBoxStep.valueChanged.connect(self.cambiar_paso) # SpinBox para cambiar el paso (velocidad) de la reproducción
        
        # Conectar las combox boxes para que repinten cuando cambiamos la cámara en uso
        self.ui.comboBoxLeft.currentIndexChanged.connect(self.actualizar_vistas) # Conectar el cambio de selección en el comboBox izquierdo para actualizar las vistas
        self.ui.comboBoxRight.currentIndexChanged.connect(self.actualizar_vistas) # Conectar el cambio de selección en el comboBox derecho para actualizar las vistas

        # Temporizador para ciclo lógico

        # Controla los tics temporales en base al "Step (ms)" introducido por el usuario.
        self.temporizador = QTimer() # Creamos un temporizador que se encargará de avanzar automáticamente los fotogramas cuando estemos en modo reproducción.
        self.temporizador.setInterval(self.ui.spinBoxStep.value()) # Establecemos el intervalo inicial del temporizador según el valor del SpinBox (en milisegundos)
        self.temporizador.timeout.connect(self.siguiente_fotograma) # Conectamos la señal timeout del temporizador al método siguiente_fotograma, que se encargará de avanzar al siguiente fotograma cada vez que el temporizador se active.

        # Cargar iconos de reproducción

        # Construimos las rutas absolutas para garantizar que se encuentren siempre.
        dir_iconos = os.path.join(os.path.dirname(__file__), "iconos") # Carpeta "iconos" dentro del mismo directorio que el script
        self.icono_reproducir = QIcon(os.path.join(dir_iconos, "play.png")) # Icono para el estado de reproducción (Play)
        self.icono_pausa      = QIcon(os.path.join(dir_iconos, "pause.png")) # Icono para el estado de pausa (Pause)

        # Aplicar icono inicial (Play) al botón y eliminar el texto residual
        self.ui.btnPlayPause.setIcon(self.icono_reproducir) # Establecer el icono de reproducción (Play) como el icono inicial del botón btnPlayPause
        self.ui.btnPlayPause.setText("") # Eliminar cualquier texto que pueda haber en el botón para que solo se vea el icono
        self.ui.btnPlayPause.setIconSize(QSize(24, 24)) # Ajustar el tamaño del icono para que se vea bien en el botón

        # Configuramos dimensión de ventana base según el tamaño preferido por el usuario
        self.resize(900, 450)

    def paintEvent(self, evento):
        """Método que procesa la transformación de matriz Numpy a QImage compatible con el Qt Painter."""
        pintor = QPainter(self) # Creamos un objeto QPainter para dibujar sobre la ventana principal. Este objeto nos permitirá renderizar las imágenes procesadas en los widgets correspondientes.
        
        # Desempaquetar los bloques y repintarlos
        for img, elemento_ui in self.imagenes_a_mostrar: # Iteramos sobre la lista de imágenes a mostrar, donde cada elemento es una tupla que contiene la matriz de la imagen (img) y el widget de la interfaz (elemento_ui) donde se debe mostrar esa imagen.
            if img is None: # Si por alguna razón la imagen es None (lo que no debería pasar porque inicializamos con imágenes negras), simplemente saltamos este ciclo para evitar errores.
                continue # Obviamente, esto es una medida de seguridad para prevenir que el programa intente procesar una imagen inexistente, lo que causaría un error. En condiciones normales, img debería ser siempre una matriz válida (aunque sea negra) debido a la inicialización que hicimos en el constructor.

            rect = elemento_ui.geometry() # Obtenemos las dimensiones y posición del widget de la interfaz donde se va a mostrar la imagen. Esto nos da un rectángulo (rect) que define el área disponible para dibujar la imagen dentro del widget.
            
            # Opción BGR a RGB, OpenCV decodifica BGR por defecto y Qt exige RGB.
            if len(img.shape) == 3 and img.shape[2] == 3: # Si la imagen tiene 3 canales (es decir, es una imagen a color), convertimos de BGR a RGB para que se muestre correctamente en Qt. OpenCV utiliza el formato BGR por defecto, mientras que Qt espera imágenes en formato RGB, por lo que esta conversión es necesaria para evitar que los colores se muestren incorrectamente (por ejemplo, el rojo aparecería como azul y viceversa).
                imagen_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) # Convertimos la imagen de formato BGR a RGB utilizando la función cvtColor de OpenCV. Esto reordena los canales de color para que se ajusten al formato esperado por Qt.
            else:
                imagen_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB) # Si la imagen no tiene 3 canales, asumimos que es una imagen en escala de grises y la convertimos a RGB para que Qt pueda manejarla sin problemas. Esto es útil para evitar errores al intentar mostrar imágenes monocromáticas, ya que Qt requiere un formato de 3 canales incluso para imágenes en blanco

            # Extraer dimensiones originales de la imagen
            img_h, img_w = imagen_rgb.shape[:2] # Obtenemos la altura (img_h) y el ancho (img_w) de la imagen después de la conversión a RGB. Esto es importante para calcular cómo redimensionar la imagen para que se ajuste al área del widget sin distorsionar su aspecto original.
            
            # Calcular el factor de escala garantizando que no se deforme el aspect ratio
            escala = min(rect.width() / img_w, rect.height() / img_h) # Calculamos el factor de escala necesario para ajustar la imagen al área del widget sin distorsionar su relación de aspecto. Tomamos el mínimo entre el factor de escala horizontal (rect.width() / img_w) y el factor de escala vertical (rect.height() / img_h) para asegurarnos de que la imagen se ajuste completamente dentro del widget sin recortarse ni estirarse.
            nuevo_ancho = int(img_w * escala) # Calculamos el nuevo ancho de la imagen después de aplicar el factor de escala. Esto nos da la dimensión horizontal que tendrá la imagen redimensionada para ajustarse al widget.
            nuevo_alto = int(img_h * escala) # Calculamos el nuevo alto de la imagen después de aplicar el factor de escala. Esto nos da la dimensión vertical que tendrá la imagen redimensionada para ajustarse al widget. Al usar el mismo factor de escala para ambos, garantizamos que la imagen mantenga su proporción original sin deformarse.

            # Redimensionar la imagen a las nuevas dimensiones proporcionales
            imagen_rgb = cv2.resize(imagen_rgb, (nuevo_ancho, nuevo_alto)) # Redimensionamos la imagen utilizando la función resize de OpenCV, pasando las nuevas dimensiones calculadas (nuevo_ancho, nuevo_alto). Esto ajusta la imagen para que se muestre correctamente dentro del widget sin distorsionar su aspecto original.
            
            # Nos aseguramos de que los datos estén bien para que Qt no falle
            imagen_rgb = np.ascontiguousarray(imagen_rgb) # Convertimos la matriz de la imagen a un arreglo contiguo en memoria utilizando np.ascontiguousarray. Esto es necesario porque Qt requiere que los datos de la imagen estén almacenados de manera contigua en memoria para poder procesarlos correctamente. Si la matriz no es contigua, Qt podría lanzar un error al intentar crear el QImage.
            bytes_por_linea = imagen_rgb.strides[0] # Calculamos el número de bytes por línea (bytes_por_linea) de la imagen, que es necesario para crear el QImage. Esto se obtiene a partir de los strides de la matriz, donde strides[0] nos da el número de bytes que ocupa cada fila de la imagen en memoria. Este valor es esencial para que Qt pueda interpretar correctamente la estructura de la imagen al crear el objeto QImage.
            
            # Convertimos la matriz de píxeles en una imagen que entienda Qt
            q_img = QImage(
                imagen_rgb.data,
                nuevo_ancho,
                nuevo_alto,
                bytes_por_linea,
                QImage.Format_RGB888
            )
            
            # Determinar coordenadas de dibujado centradas dentro del marco
            desfase_x = rect.x() + (rect.width() - nuevo_ancho) // 2 # Calculamos el desfase horizontal (desfase_x) para centrar la imagen dentro del widget. Esto se hace tomando la posición x del rectángulo del widget (rect.x()) y sumando la mitad de la diferencia entre el ancho del widget (rect.width()) y el nuevo ancho de la imagen (nuevo_ancho). Esto asegura que la imagen se dibuje centrada horizontalmente dentro del área del widget.
            desfase_y = rect.y() + (rect.height() - nuevo_alto) // 2 # Calculamos el desfase vertical (desfase_y) para centrar la imagen dentro del widget. Esto se hace tomando la posición y del rectángulo del widget (rect.y()) y sumando la mitad de la diferencia entre el alto del widget (rect.height()) y el nuevo alto de la imagen (nuevo_alto). Esto asegura que la imagen se dibuje centrada verticalmente dentro del área del widget.

            pintor.drawImage(desfase_x, desfase_y, q_img) # Dibujamos la imagen en la ventana utilizando el método drawImage del QPainter, pasando las coordenadas calculadas (desfase_x, desfase_y) para centrar la imagen dentro del widget, y el objeto QImage (q_img) que contiene la imagen redimensionada y convertida al formato adecuado para Qt.

        pintor.end() # Finalizamos el proceso de dibujo con el QPainter. Esto libera los recursos asociados al pintor y asegura que cualquier dibujo pendiente se complete correctamente.

    def cargar_dataset(self):
        """Abre un diálogo y carga todo el archivo JSON extrayendo las secuencias de imagen multicámara."""
        nombre_archivo, _ = QFileDialog.getOpenFileName(
            self,
            "Cargar Dataset JSON",
            "",
            "JSON Files (*.json);;All Files (*)" # Filtro para mostrar solo archivos JSON en el diálogo de selección, aunque también se puede elegir "All Files" para mostrar todos los archivos. Esto ayuda a guiar al usuario para que seleccione el tipo de archivo correcto, pero no impide completamente la selección de otros tipos de archivos si el usuario lo desea.   
        )

        if nombre_archivo: # Si el usuario seleccionó un archivo (es decir, nombre_archivo no está vacío), procedemos a cargar y procesar el dataset. Si el usuario canceló la selección, nombre_archivo será una cadena vacía y no se realizará ninguna acción.
            try:
                # Se descodifica y almacena el contenido del JSON en un array
                with open(nombre_archivo, 'r') as f: # Abrimos el archivo JSON en modo lectura utilizando un contexto "with" para asegurar que el archivo se cierre automáticamente después de su uso. La variable "f" representa el objeto de archivo abierto.
                    self.datos_dataset = json.load(f) # Utilizamos json.load para leer el contenido del archivo JSON y convertirlo en una estructura de datos de Python (en este caso, una lista de diccionarios). Esta estructura se almacena en la variable "self.datos_dataset" para que pueda ser utilizada posteriormente en la aplicación para acceder a los datos del dataset.
                
                # Se archiva la ruta padre del JSON para concatenarla a las rutas imagen más tarde
                self.dir_base = os.path.dirname(nombre_archivo) # Obtenemos el directorio base del archivo JSON utilizando os.path.dirname, lo que nos da la ruta del directorio que contiene el archivo JSON. Esto es importante porque las rutas de las imágenes dentro del JSON suelen ser relativas a la ubicación del JSON, por lo que necesitamos esta información para construir las rutas absolutas de las imágenes cuando las carguemos más adelante en la aplicación.
                
                # Ajustar el slider en base a la magnitud total de la secuencia
                total_fotogramas = len(self.datos_dataset) # Calculamos el número total de fotogramas en el dataset contando la cantidad de elementos en la lista "self.datos_dataset". Cada elemento de esta lista representa un fotograma temporal con sus respectivas cámaras y datos asociados. Este valor se utiliza para configurar el rango del slider que permite al usuario navegar por los diferentes fotogramas del dataset.
                self.ui.sliderProgress.setMinimum(0) # Establecemos el valor mínimo del slider en 0, lo que corresponde al primer fotograma del dataset. Esto asegura que el usuario no pueda seleccionar un índice de fotograma negativo, lo cual no tendría sentido en este contexto.
                self.ui.sliderProgress.setMaximum(total_fotogramas - 1) # Establecemos el valor máximo del slider en total_fotogramas - 1, lo que corresponde al último fotograma del dataset. Esto asegura que el usuario no pueda seleccionar un índice de fotograma que exceda la cantidad de fotogramas disponibles en el dataset, evitando así errores de índice fuera de rango.
                self.ui.sliderProgress.setValue(0) # Inicializamos el valor del slider en 0 para que comience mostrando el primer fotograma del dataset. Esto también garantiza que la interfaz esté sincronizada con el estado inicial de la aplicación, donde el índice del fotograma actual se establece en 0 y se muestra el primer fotograma al cargar el dataset por primera vez.
                
                # Descubrir e iterar qué cámaras existen observando el primer diccionario temporal
                if total_fotogramas > 0: # Verificamos que el dataset no esté vacío antes de intentar acceder al primer fotograma. Esto es importante para evitar errores de índice si el dataset no contiene ningún fotograma, lo que podría ocurrir si el archivo JSON está mal formado o no tiene datos.
                    datos_primer_fotograma = self.datos_dataset[0] # Accedemos al primer elemento de la lista "self.datos_dataset", que representa el primer fotograma temporal del dataset. Este elemento es un diccionario que contiene las cámaras y sus respectivos datos para ese fotograma específico. Al analizar este primer fotograma, podemos descubrir qué cámaras están presentes en el dataset, lo que nos permitirá configurar los selectores de cámara en la interfaz para que el usuario pueda elegir qué cámaras visualizar.
                    camaras = list(datos_primer_fotograma.keys()) # Obtenemos la lista de cámaras disponibles en el primer fotograma extrayendo las claves del diccionario "datos_primer_fotograma". Cada clave representa el nombre de una cámara, y al convertirlo a una lista, obtenemos una estructura que podemos utilizar para llenar los QComboBox en la interfaz, permitiendo al usuario seleccionar qué cámaras desea visualizar.
                    camaras.sort() # Ordenamos alfabéticamente la lista de cámaras para que se muestren de manera ordenada en los selectores de la interfaz. Esto mejora la experiencia del usuario al facilitar la búsqueda de las cámaras, especialmente si hay muchas disponibles.
                    
                    # Rellenar los enumeradores del QComboBox para visualizar
                    self.ui.comboBoxLeft.clear()
                    self.ui.comboBoxRight.clear()
                    self.ui.comboBoxLeft.addItems(camaras)
                    self.ui.comboBoxRight.addItems(camaras)

                    # Poner cámaras distintas por defecto si hay más de una
                    if len(camaras) >= 2: # Si hay al menos dos cámaras disponibles, configuramos los QComboBox para que muestren cámaras distintas por defecto. Esto permite al usuario ver dos perspectivas diferentes del mismo fotograma sin tener que cambiar manualmente la selección después de cargar el dataset.
                        self.ui.comboBoxRight.setCurrentIndex(1) # Establecemos el índice actual del comboBox derecho en 1, lo que selecciona la segunda cámara de la lista (ya que el índice comienza en 0). Esto asegura que, al cargar el dataset, el usuario vea automáticamente dos cámaras diferentes sin tener que ajustar la selección manualmente, mejorando así la experiencia inicial al explorar el dataset.
                    
                    # Volver al primer frame y pintar las fotos
                    self.indice_fotograma_actual = 0 # Reiniciamos el índice del fotograma actual a 0 para asegurarnos de que la aplicación comience mostrando el primer fotograma del dataset después de cargarlo. Esto es importante para mantener la coherencia entre el estado interno de la aplicación y lo que se muestra en la interfaz, especialmente si el usuario ha navegado previamente a otros fotogramas antes de cargar un nuevo dataset.
                    self.ui.statusbar.showMessage(f"Dataset cargado con éxito. Total fotogramas: {len(self.datos_dataset)}", 3000) # Mostramos un mensaje en la barra de estado indicando que el dataset se ha cargado correctamente y mostrando el número total de fotogramas disponibles. El mensaje se mostrará durante 3000 milisegundos (3 segundos) antes de desaparecer automáticamente, proporcionando retroalimentación al usuario sobre el éxito de la operación de carga del dataset.
                    self.actualizar_vistas() # Forzar dibujado inicial
                    
                    # Insertar esto para ver la estructura de un solo fotograma        
                    print("\n--- ESTRUCTURA DEL PRIMER FOTOGRAMA ---")
                    
                    # Imprimimos solo el primer elemento de la lista con sangría (indent) para que sea legible
                    print(json.dumps(self.datos_dataset[0], indent=4))
                    print("---------------------------------------\n")

            except Exception as e:
                self.ui.statusbar.showMessage(f"Excepción levantada al parsear JSON: {e}", 3000)

    def controlar_reproduccion(self):
        """Función para darle al Play o al Pause."""
        if not self.datos_dataset:
            return  # Prevención: abortar si no hay datos

        self.esta_reproduciendo = not self.esta_reproduciendo
        
        # Interrupción del usuario: intercambiar icono y estado
        if self.esta_reproduciendo:
            self.ui.btnPlayPause.setIcon(self.icono_pausa)
            self.temporizador.start()
        else:
            self.ui.btnPlayPause.setIcon(self.icono_reproducir)
            self.temporizador.stop()

    def cambiar_paso(self, valor):
        """Cambia la velocidad de la reproducción."""
        self.temporizador.setInterval(valor)

    def buscar_fotograma(self, valor):
        """Mueve el slider para buscar un fotograma."""
        if self.datos_dataset:
            self.indice_fotograma_actual = valor
            self.actualizar_vistas()

    def siguiente_fotograma(self):
        """Avanza al siguiente fotograma y vuelve a 0 cuando llega al final."""
        if self.datos_dataset: # Prevención: abortar si no hay datos
            self.indice_fotograma_actual += 1 # Avanzar al siguiente fotograma
            if self.indice_fotograma_actual >= len(self.datos_dataset): # Si llegamos al final, rebobinamos
                self.indice_fotograma_actual = 0  # Rebobinar ciclo de fotogramas
                self.ui.sliderProgress.setValue(0) # Reiniciar slider al inicio
            else: # 
                # Al cambiar el valor del slider se actualiza la foto
                self.ui.sliderProgress.setValue(self.indice_fotograma_actual) # Esto disparará el evento valueChanged y actualizará las vistas

    def cargar_imagen_camara(self, nombre_camara):
        """Carga la imagen de la cámara indicada para el fotograma actual."""
        if not self.datos_dataset or self.indice_fotograma_actual >= len(self.datos_dataset): # Prevención: abortar si no hay datos o si el índice está fuera de rango
            return np.zeros((ALTO, ANCHO, 3), dtype=np.uint8)

        # Acceder al momento deseado
        datos_fotograma = self.datos_dataset[self.indice_fotograma_actual] # Obtenemos el diccionario que representa el fotograma actual, que contiene las cámaras y sus respectivos datos. Este diccionario se utiliza para acceder a la información específica de la cámara que queremos cargar, como la ruta de la imagen y los datos asociados a las personas detectadas en esa cámara para el fotograma actual.
        
        if nombre_camara in datos_fotograma: # Verificar que la cámara solicitada existe en el fotograma actual para evitar errores de clave
            # Juntar las rutas para tener la dirección completa de la imagen
            ruta_relativa = datos_fotograma[nombre_camara].get("file", "") # Obtenemos la ruta relativa de la imagen para la cámara especificada en el fotograma actual. La clave "file" dentro del diccionario de la cámara contiene esta ruta, que es relativa al directorio base del dataset. Si por alguna razón no se encuentra la clave "file", se devuelve una cadena vacía como valor predeterminado para evitar errores posteriores al intentar construir la ruta absoluta.
            ruta_absoluta = os.path.join(self.dir_base, ruta_relativa) # Construimos la ruta absoluta de la imagen combinando el directorio base del dataset (self.dir_base) con la ruta relativa obtenida del JSON (ruta_relativa). Esto nos da la ubicación completa del archivo de imagen en el sistema de archivos, lo que es necesario para cargar la imagen correctamente utilizando OpenCV.
            
            # Cargar la imagen y cambiar su tamaño
            img = cv2.imread(ruta_absoluta) # Intentamos cargar la imagen utilizando cv2.imread, pasando la ruta absoluta que acabamos de construir. Si la imagen se carga correctamente, img contendrá la matriz de píxeles de la imagen; si no se encuentra o hay un error al cargarla, img será None. Por eso es importante verificar si img es None antes de intentar procesarla para evitar errores en el programa.
            if img is not None:
                return cv2.resize(img, (ANCHO, ALTO)) # Si la imagen se cargó correctamente, la redimensionamos a las dimensiones estándar (ANCHO x ALTO) utilizando cv2.resize para asegurarnos de que todas las imágenes se muestren con el mismo tamaño en la interfaz, lo que facilita la comparación visual entre las diferentes cámaras. Luego devolvemos la imagen redimensionada para que pueda ser procesada y mostrada en la interfaz.
                
        # Poner una imagen negra si no se encuentra
        return np.zeros((ALTO, ANCHO, 3), dtype=np.uint8)

    def actualizar_vistas(self):
        """Actualiza las imágenes que se ven en la pantalla."""
        if not self.datos_dataset:
            return

        # Primero miramos qué cámaras hay puestas en los selectores
        cam_izq = self.ui.comboBoxLeft.currentText()
        cam_der = self.ui.comboBoxRight.currentText()

        # Si los selectores están vacíos (al cargar el dataset), no hacemos nada
        if cam_izq == "" or cam_der == "":
            return

        # Cargamos las fotos de esas cámaras
        self.imagen_izq = self.cargar_imagen_camara(cam_izq) # Cargamos la imagen de la cámara seleccionada en el comboBox izquierdo utilizando la función cargar_imagen_camara, que toma el nombre de la cámara como argumento y devuelve la imagen redimensionada correspondiente a esa cámara para el fotograma actual. Esta imagen se almacena en self.imagen_izq para su posterior procesamiento y visualización en la interfaz.
        self.imagen_der = self.cargar_imagen_camara(cam_der) # Cargamos la imagen de la cámara seleccionada en el comboBox derecho utilizando la función cargar_imagen_camara, que toma el nombre de la cámara como argumento y devuelve la imagen redimensionada correspondiente a esa cámara para el fotograma actual. Esta imagen se almacena en self.imagen_der para su posterior procesamiento y visualización en la interfaz.

        # Extraer descriptores y realizar emparejamiento. 
        # Los descriptores se extraen en base a los puntos clave de cada persona detectada en cada cámara        # Llamamos a nuestra función para sacar los datos del frame y luego emparejar
        self.personas_izq = self.extraer_datos_camara(self.imagen_izq, cam_izq)
        self.personas_der = self.extraer_datos_camara(self.imagen_der, cam_der)
        self.hacer_emparejamientos()

        # Dibujar resultados sobre las imágenes (cajas de colores)
        self.dibujar_resultados()

        # Metemos las imágenes en una lista para luego pintarlas
        self.imagenes_a_mostrar = [
            (self.imagen_izq, self.ui.viewportLeft),
            (self.imagen_der, self.ui.viewportRight)
        ]

        # Forzamos que se repinte
        self.update()
    
    def extraer_datos_camara(self, img, cam):
        """Esta función extrae los descriptores de cada persona de la cámara."""
        # Extraer los datos del JSON
        datos_fotograma = self.datos_dataset[self.indice_fotograma_actual] # Obtenemos el diccionario que representa el fotograma actual, que contiene las cámaras y sus respectivos datos. Este diccionario se utiliza para acceder a la información específica de la cámara que queremos procesar, como los datos asociados a las personas detectadas en esa cámara para el fotograma actual.
        personas_data = datos_fotograma[cam].get("people", []) # Accedemos a la lista de personas detectadas en la cámara especificada (cam) dentro del fotograma actual. La clave "people" dentro del diccionario de la cámara contiene esta lista, que es una colección de diccionarios donde cada uno representa a una persona detectada con sus respectivas características (como bounding box, joints, etc.). Si por alguna razón no se encuentra la clave "people", se devuelve una lista vacía como valor predeterminado para evitar errores posteriores al intentar procesar los datos de las personas.
        
        listado = [] # Lista para guardar las personas que vamos encontrando
        for p in personas_data: # Iteramos sobre cada persona detectada en la cámara para extraer sus datos y calcular sus descriptores. Cada elemento "p" en la lista "personas_data" es un diccionario que contiene información sobre una persona específica, como su bounding box, joints, etc.
            pers = {
                "bbox": p["bounding_box"], # Guardamos el bounding box de la persona, que es una lista o tupla con las coordenadas que delimitan el área donde se encuentra la persona en la imagen. Esto nos servirá para dibujar un rectángulo alrededor de la persona en la interfaz y también para calcular los histogramas de los puntos clave dentro de esa área.
                "hists": {}, # Aquí guardaremos los histogramas de cada punto clave (articulación) de la persona, utilizando el ID del punto como clave en este diccionario. Cada valor asociado a un ID de punto será el histograma calculado para esa articulación específica, lo que nos permitirá comparar las personas entre las dos cámaras basándonos en la similitud de sus puntos clave.
                "id_aux": p.get("id", 0) # Guardamos un ID auxiliar que viene en el JSON para tener una referencia de la persona, aunque no lo usaremos directamente para el emparejamiento. Esto es útil para depuración y para entender mejor los datos que estamos procesando, ya que nos permite identificar a cada persona con un número o etiqueta que viene del dataset original, aunque el emparejamiento entre cámaras se hará exclusivamente en base a los histogramas de los puntos clave.
            }
            
            # Sacamos los puntos (articulaciones) y su histograma
            joints = p.get("joints", {}) # Obtenemos el diccionario de joints (articulaciones) para la persona actual. Este diccionario contiene las coordenadas de cada articulación detectada, donde la clave es el ID del joint y el valor es una tupla o lista con las coordenadas (x, y) de esa articulación en la imagen. Si por alguna razón no se encuentra la clave "joints", se devuelve un diccionario vacío como valor predeterminado para evitar errores posteriores al intentar procesar los datos de las articulaciones.
            r = TAM_VENTANA // 2
            
            for j_id, pos in joints.items(): # Iteramos sobre cada articulación de la persona para calcular su histograma. 
                                             # joints.items() devuelve una vista de los pares clave-valor del diccionario de joints, donde cada par consiste en el ID de la articulación (j_id) y sus coordenadas (pos). Al iterar sobre estos pares, podemos acceder a cada articulación de la persona y procesarla individualmente para extraer sus características visuales mediante el cálculo de histogramas, lo que nos permitirá comparar las personas entre las dos cámaras basándonos en la similitud de sus puntos clave. 
                                             # La variable "j_id" representa el ID de la articulación (por ejemplo, 0 para la cabeza, 1 para el cuello, etc.), 
                                             # y "pos" es una tupla o lista con las coordenadas (x, y) de esa articulación en la imagen. Para cada articulación, extraemos una región alrededor de sus coordenadas utilizando un radio definido por "TAM_VENTANA", y luego calculamos el histograma de esa región para usarlo como descriptor en el proceso de emparejamiento entre cámaras.
                # Calculamos el histograma
                px, py = pos # Extraemos las coordenadas (px, py) de la articulación actual para definir el centro de la región que vamos a analizar. Estas coordenadas representan la posición de la articulación en la imagen, y utilizaremos estas coordenadas como punto central para extraer una ventana alrededor de la articulación, dentro de la cual calcularemos el histograma de colores para usarlo como descriptor visual de esa articulación específica.
                y1, y2 = max(0, py - r), min(img.shape[0], py + r) # Calculamos las coordenadas verticales (y1, y2) de la región que rodea la articulación, asegurándonos de que no se salgan de los límites de la imagen. Utilizamos max(0, py - r) para garantizar que y1 no sea negativo (lo que indicaría una posición fuera de la imagen hacia arriba), y min(img.shape[0], py + r) para garantizar que y2 no exceda la altura de la imagen (lo que indicaría una posición fuera de la imagen hacia abajo). Esto nos permite extraer una ventana centrada en la articulación sin correr el riesgo de acceder a píxeles fuera del área válida de la imagen, lo que podría causar errores.
                x1, x2 = max(0, px - r), min(img.shape[1], px + r) # Calculamos las coordenadas horizontales (x1, x2) de la región que rodea la articulación, asegurándonos de que no se salgan de los límites de la imagen. Utilizamos max(0, px - r) para garantizar que x1 no sea negativo (lo que indicaría una posición fuera de la imagen hacia la izquierda), y min(img.shape[1], px + r) para garantizar que x2 no exceda el ancho de la imagen (lo que indicaría una posición fuera de la imagen hacia la derecha). Esto nos permite extraer una ventana centrada en la articulación sin correr el riesgo de acceder a píxeles fuera del área válida de la imagen, lo que podría causar errores.
                roi = img[y1:y2, x1:x2] # Extraemos la región de interés (ROI) de la imagen que rodea la articulación actual utilizando las coordenadas calculadas (y1, y2, x1, x2). Esta ROI es una submatriz de la imagen original que contiene los píxeles dentro de la ventana centrada en la articulación. Esta región se utilizará para calcular el histograma de colores, que servirá como descriptor visual de esa articulación específica para el proceso de emparejamiento entre cámaras. Es importante verificar que esta ROI tenga un tamaño mayor a 0 antes de intentar calcular el histograma para evitar errores en caso de que la articulación esté cerca del borde de la imagen y la ventana se recorte completamente.
                
                if roi.size > 0: # Verificamos que la región de interés (ROI) extraída tenga un tamaño mayor a 0 para asegurarnos de que contiene píxeles válidos antes de intentar calcular el histograma. Esto es importante porque si la articulación está cerca del borde de la imagen, la ventana centrada en ella podría recortarse completamente, resultando en una ROI vacía. Intentar calcular un histograma sobre una ROI vacía causaría errores, por lo que esta verificación nos permite evitar ese problema y garantizar que solo procesamos regiones que contienen datos válidos.
                    try:
                        hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV) # Convertimos la región de interés (ROI) de formato BGR a HSV utilizando cv2.cvtColor. El espacio de color HSV (Hue, Saturation, Value) es a menudo más adecuado para el análisis de colores en tareas de visión por computadora, ya que separa la información de color (Hue) de la intensidad (Value) y la saturación (Saturation), lo que puede mejorar la robustez del descriptor visual frente a cambios de iluminación y sombras. Al convertir la ROI a HSV, podemos calcular histogramas basados en los componentes de color de manera más efectiva para comparar las articulaciones entre las dos cámaras.
                        # Calculamos histograma H-S con 25 bins cada uno. 
                        # Calculamos el histograma de la región de interés (ROI) en el espacio de color HSV utilizando cv2.calcHist. 
                        # Específicamente, calculamos un histograma bidimensional basado en los canales H (Hue) y S (Saturation) de la imagen HSV. 
                        h = cv2.calcHist([hsv_roi], # Lista que contiene la imagen HSV de la ROI, 
                                         [0, 1], # Índices de los canales que queremos usar para el histograma (0 para H y 1 para S),
                                         None, # Máscara (None significa que se usará toda la ROI sin aplicar ninguna máscara),
                                         [BINS_HIST, BINS_HIST], # Número de bins para cada canal (en este caso, 25 bins para H y 25 bins para S, lo que da un total de 625 combinaciones posibles de H-S),
                                         [0, 180, 0, 256]) # Rangos de valores para cada canal (H va de 0 a 180 en OpenCV, y S va de 0 a 256). Esto define el rango de valores que se considerarán para cada canal al calcular el histograma. Al especificar estos rangos, nos aseguramos de que el histograma se calcule correctamente en función de los valores de color presentes en la ROI.
                                                           # 0, 180 para el canal H (Hue) y 0, 256 para el canal S (Saturation) son los rangos estándar en OpenCV para estos canales, lo que garantiza que el histograma capture toda la información de color relevante para la comparación entre articulaciones.
                        
                        # Normalizamos el histograma para que los valores estén entre 0 y 1, lo que facilita la comparación entre histogramas de diferentes tamaños o con diferentes cantidades de píxeles en la ROI. La normalización se realiza utilizando cv2.normalize, donde especificamos el histograma original (h) como entrada, el mismo histograma (h) como salida para sobrescribirlo con los valores normalizados, y los rangos de normalización (0 a 1) junto con el tipo de normalización (cv2.NORM_MINMAX) para escalar los valores del histograma al rango deseado.
                        cv2.normalize(h, # El histograma que queremos normalizar,
                                      h, # El histograma de salida normalizado (en este caso, sobrescribimos el mismo histograma para ahorrar memoria),
                                      0, # El valor mínimo del rango al que queremos normalizar (0 en este caso),
                                      1, # El valor máximo del rango al que queremos normalizar (1 en este caso),   
                                      cv2.NORM_MINMAX) # El tipo de normalización que queremos aplicar (cv2.NORM_MINMAX para escalar los valores del histograma al rango especificado entre 0 y 1). Esto asegura que el histograma resultante tenga valores que representen proporciones o frecuencias relativas de los colores en la ROI, lo que facilita la comparación entre histogramas de diferentes tamaños o con diferentes cantidades de píxeles en la ROI, ya que todos estarán en el mismo rango de valores.
                        
                        pers["hists"][j_id] = h # Guardamos el histograma calculado para la articulación actual (j_id) en el diccionario "hists" de la persona, utilizando el ID de la articulación como clave. 
                                                # Esto nos permite almacenar un descriptor visual para cada articulación de la persona, lo que será fundamental para comparar las personas entre las dos cámaras basándonos en la similitud de sus puntos clave. Al tener estos histogramas organizados por ID de articulación, podemos acceder fácilmente a ellos durante el proceso de emparejamiento para calcular la similitud entre personas en las diferentes vistas.
                    except:
                        print("Error al sacar histograma de un punto")
            
            listado.append(pers) # Lo metemos en nuestra lista
        
        return listado

    def similitud_personas(self, p1, p2):
        """Función para ver cuánto se parecen dos personas comparando sus puntos."""
        
        # Extraemos los histogramas de los puntos clave de la primera persona (p1) del diccionario "hists". Este diccionario contiene los histogramas calculados para cada articulación de la persona, donde las claves son los IDs de las articulaciones y los valores son los histogramas correspondientes. Estos histogramas se utilizarán para comparar la similitud entre esta persona y otra persona (p2) basándonos en la similitud de sus puntos clave.
        h1 = p1["hists"] 
        h2 = p2["hists"]
        
        # Miramos qué puntos tienen en común
        comunes = set(h1.keys()) & set(h2.keys()) # Calculamos el conjunto de puntos clave (articulaciones) que tienen en común las dos personas (p1 y p2) al tomar la intersección de las claves de sus diccionarios de histogramas (h1 y h2). Esto nos da un conjunto de IDs de articulaciones que están presentes en ambas personas, lo que es esencial para comparar sus histogramas de manera justa. Solo compararemos los histogramas de los puntos clave que ambas personas tienen, ya que no tendría sentido comparar puntos que solo una de las personas tiene, lo que podría sesgar la similitud calculada.
        if len(comunes) == 0:
            return 0.0
            
        sim_total = 0.0 # Variable para acumular la similitud total entre las personas, que se calculará sumando las similitudes de los histogramas de los puntos clave comunes. Esta variable se utilizará para almacenar la suma de las similitudes calculadas para cada punto clave común, y luego se dividirá por el número de puntos comunes para obtener una medida promedio de similitud entre las dos personas.
        for j in comunes:
            # Comparamos los histogramas con la función de OpenCV
            res = cv2.compareHist(h1[j], h2[j], cv2.HISTCMP_CORREL) # Utilizamos la función cv2.compareHist para comparar los histogramas de los puntos clave comunes entre las dos personas. Esta función toma dos histogramas (h1[j] y h2[j]) correspondientes al mismo ID de articulación (j) para cada persona, y un método de comparación (cv2.HISTCMP_CORREL en este caso, que calcula la correlación entre los histogramas). El resultado (res) es un valor que representa la similitud entre los dos histogramas, donde valores más cercanos a 1 indican una mayor similitud, valores cercanos a 0 indican poca similitud, y valores negativos indican que los histogramas son inversamente similares. Este valor se utilizará para acumular la similitud total entre las personas basándonos en sus puntos clave comunes.
            if res > 0: # Solo sumamos similitudes positivas para evitar que puntos que no se parecen nada (con valores negativos) reduzcan la similitud total. Esto nos permite enfocarnos en los puntos clave que realmente contribuyen a la similitud entre las personas, y evitar que puntos que son completamente diferentes tengan un impacto negativo en la medida de similitud general.
                sim_total += res
            
        return sim_total / len(comunes) # Hallamos la media de todos los puntos

    def hacer_emparejamientos(self):
        """Aquí se decide quién es quién en las dos cámaras."""
        num1 = len(self.personas_izq) # Contamos cuántas personas tenemos en la vista izquierda para saber el tamaño de la matriz de similitud que vamos a crear. Esto es importante porque necesitamos comparar cada persona de la vista izquierda con cada persona de la vista derecha, lo que nos llevará a crear una matriz de similitud de tamaño num1 x num2, donde num1 es el número de personas en la vista izquierda y num2 es el número de personas en la vista derecha.
        num2 = len(self.personas_der) # Contamos cuántas personas tenemos en la vista derecha para saber el tamaño de la matriz de similitud que vamos a crear. Esto es importante porque necesitamos comparar cada persona de la vista izquierda con cada persona de la vista derecha, lo que nos llevará a crear una matriz de similitud de tamaño num1 x num2, donde num1 es el número de personas en la vista izquierda y num2 es el número de personas en la vista derecha.
        
        if num1 == 0 or num2 == 0: # Si no hay personas en alguna de las vistas, no podemos hacer emparejamientos, así que simplemente inicializamos el diccionario de índices matcheados como vacío y salimos de la función. Esto evita que intentemos crear una matriz de similitud o realizar comparaciones cuando no hay personas para comparar, lo que podría causar errores o resultados incorrectos.
            self.indices_matcheados = {}
            return

        # Rellenamos una matriz con las similitudes
        # Creamos una matriz de similitud de tamaño num1 x num2, donde cada elemento m[i, j] representará la similitud entre la persona i de la vista izquierda y la persona j de la vista derecha. 
        m = np.zeros((num1, num2)) # Inicializamos esta matriz con ceros para luego llenarla con los valores de similitud calculados utilizando la función similitud_personas.
        for i in range(num1):
            for j in range(num2):
                m[i, j] = self.similitud_personas(self.personas_izq[i], self.personas_der[j])

        # Usamos permutaciones para probar todas las combinaciones y quedarnos con la mejor
        mejor_score = -1.0 # Variable para almacenar el mejor score de similitud encontrado entre las personas emparejadas. Inicializamos esta variable con un valor negativo para asegurarnos de que cualquier similitud calculada (que debería ser mayor o igual a 0) pueda superar este valor inicial y actualizar el mejor score.
        mejor_emp = {} # Diccionario para almacenar el mejor emparejamiento encontrado entre las personas de la vista izquierda y la vista derecha. Las claves de este diccionario representarán los índices de las personas en la vista izquierda, y los valores representarán los índices de las personas correspondientes en la vista derecha que se han emparejado con ellas. Este diccionario se actualizará cada vez que encontremos un emparejamiento con un score de similitud mejor que el mejor score actual, lo que nos permitirá mantener un registro del mejor emparejamiento encontrado durante el proceso de comparación.

        indices1 = list(range(num1)) # Creamos una lista de índices para las personas de la vista izquierda, que va desde 0 hasta num1-1. Esta lista se utilizará para generar permutaciones de los índices de las personas en la vista derecha, lo que nos permitirá probar todas las combinaciones posibles de emparejamientos entre las dos vistas.
        indices2 = list(range(num2)) # Creamos una lista de índices para las personas de la vista derecha, que va desde 0 hasta num2-1. Esta lista se utilizará para generar permutaciones de los índices de las personas en la vista derecha, lo que nos permitirá probar todas las combinaciones posibles de emparejamientos entre las dos vistas.

        # El itertools nos ayuda a sacar todas las combinaciones posibles de parejas
        if num1 <= num2: # Si hay menos personas en la vista izquierda que en la vista derecha, generamos permutaciones de los índices de las personas en la vista derecha para emparejarlas con las personas de la vista izquierda. Esto se hace para asegurarnos de que cada persona de la vista izquierda tenga una posible pareja en la vista derecha, y para probar todas las combinaciones posibles de emparejamientos entre las dos vistas.
            for p in itertools.permutations(indices2, num1): # Generamos todas las permutaciones posibles de los índices de las personas en la vista derecha (indices2) tomando num1 elementos a la vez, lo que nos da todas las combinaciones posibles de emparejamientos entre las personas de la vista izquierda y un subconjunto de las personas de la vista derecha. Cada permutación "p" representa una posible asignación de las personas de la vista izquierda a las personas de la vista derecha, y se utilizará para calcular el score de similitud para esa combinación específica.
                score = 0.0
                for idx in range(num1): # Iteramos sobre cada persona de la vista izquierda (utilizando su índice "idx") para calcular el score de similitud para la permutación actual "p". En cada iteración, sumamos la similitud entre la persona de la vista izquierda (índice "idx") y la persona de la vista derecha correspondiente a esa persona según la permutación "p" (índice "p[idx]"). Esto nos permite acumular el score total de similitud para esa combinación específica de emparejamientos entre las dos vistas.
                    score += m[idx, p[idx]]
                    
                if score > mejor_score:
                    mejor_score = score
                    mejor_emp = {idx: p[idx] for idx in range(num1)} # Si el score calculado para la permutación actual es mejor que el mejor score encontrado hasta ahora, actualizamos el mejor score y el mejor emparejamiento. El mejor emparejamiento se almacena en un diccionario donde las claves son los índices de las personas en la vista izquierda (idx) y los valores son los índices de las personas correspondientes en la vista derecha según la permutación "p" (p[idx]). Esto nos permite mantener un registro del mejor emparejamiento encontrado durante el proceso de comparación, lo que se utilizará posteriormente para dibujar los resultados en la interfaz.
        else:
            for p in itertools.permutations(indices1, num2):
                score = 0.0
                for idx in range(num2):
                    score += m[p[idx], idx]
                    
                if score > mejor_score:
                    mejor_score = score
                    mejor_emp = {p[idx]: idx for idx in range(num2)}

        self.indices_matcheados = mejor_emp
        print(f"Emparejamientos listos. Score: {mejor_score:.2f}")

    def dibujar_resultados(self):
        """Función para pintar los cuadrados de colores según los emparejamientos."""
        
        # Primero vista izquierda
        # Iteramos sobre cada persona detectada en la vista izquierda para dibujar un rectángulo alrededor de ella en la imagen, utilizando un color específico si tiene una pareja emparejada en la vista derecha, o un color gris oscuro si no tiene pareja. Para cada persona, verificamos si su índice (i) está presente en el diccionario de índices matcheados (self.indices_matcheados) para determinar si tiene una pareja asignada en la vista derecha. Si tiene una pareja, utilizamos un color específico basado en su índice para dibujar el rectángulo; si no tiene pareja, dibujamos el rectángulo en gris oscuro para indicar que no se ha encontrado una correspondencia para esa persona en la otra vista.
        for i in range(len(self.personas_izq)):
            persona = self.personas_izq[i]
            # Sacamos su ID de pareja si tiene
            id_p = self.indices_matcheados.get(i) # Verificamos si el índice de la persona actual (i) en la vista izquierda tiene una pareja asignada en el diccionario de índices matcheados (self.indices_matcheados) utilizando el método get. Si la persona tiene una pareja asignada, id_p contendrá el índice de la persona correspondiente en la vista derecha; si no tiene pareja, id_p será None. Esta verificación nos permite determinar qué color usar para dibujar el rectángulo alrededor de la persona: un color específico si tiene pareja, o gris oscuro si no tiene pareja.
            
            if id_p is not None: # Si tiene pareja, le ponemos un color específico según su índice para que se vea igual en las dos vistas. Esto se hace utilizando el índice de la persona en la vista izquierda (i) para seleccionar un color de una lista de colores predefinidos (COLORES_FIJOS), asegurándonos de que el mismo índice se use para ambas vistas para mantener la consistencia visual. De esta manera, si una persona en la vista izquierda tiene una pareja asignada en la vista derecha, ambos rectángulos se dibujarán con el mismo color, lo que facilita la identificación visual de las correspondencias entre las dos vistas.
                color = COLORES_FIJOS[i % len(COLORES_FIJOS)]
                # Dibujamos directamente aquí la caja
                b = persona["bbox"]
                cv2.rectangle(self.imagen_izq, (b[0], b[1]), (b[2], b[3]), color, 2) # Dibujamos un rectángulo alrededor de la persona en la imagen de la vista izquierda utilizando cv2.rectangle. Las coordenadas del rectángulo se obtienen del bounding box de la persona (persona["bbox"]), donde b[0] y b[1] representan las coordenadas superiores izquierdas del rectángulo, y b[2] y b[3] representan las coordenadas inferiores derechas. El color del rectángulo se determina por el color específico asignado a esa persona según su índice, y el grosor del rectángulo se establece en 2 píxeles. Esto nos permite visualizar claramente a cada persona en la vista izquierda con un color que corresponde a su pareja en la vista derecha, facilitando la identificación de las correspondencias entre las dos vistas.
            else: # Si no tiene pareja, lo ponemos en gris oscuro para indicar que no se ha encontrado una correspondencia para esa persona en la otra vista. Esto se hace dibujando el rectángulo alrededor de la persona con un color gris oscuro (por ejemplo, (60, 60, 60) en formato BGR) para diferenciar visualmente a las personas que no tienen pareja asignada en la vista derecha, lo que ayuda a identificar rápidamente cuáles personas no han sido emparejadas entre las dos vistas.
                b = persona["bbox"]
                cv2.rectangle(self.imagen_izq, (b[0], b[1]), (b[2], b[3]), (60, 60, 60), 2)

        # Ahora vista derecha
        for j in range(len(self.personas_der)):
            persona = self.personas_der[j]
            # Buscamos quién es su pareja de la otra vista
            id_izq = None
            for idx_i, idx_j in self.indices_matcheados.items():
                if idx_j == j:
                    id_izq = idx_i
                    break
            
            b = persona["bbox"]
            if id_izq is not None:
                # Usamos el mismo color que su pareja
                c = COLORES_FIJOS[id_izq % len(COLORES_FIJOS)]
                cv2.rectangle(self.imagen_der, (b[0], b[1]), (b[2], b[3]), c, 2)
            else:
                # Si no tiene, lo ponemos en gris oscuro
                cv2.rectangle(self.imagen_der, (b[0], b[1]), (b[2], b[3]), (60, 60, 60), 2)

if __name__ == "__main__":
    aplicacion = QApplication(sys.argv) # Creamos la aplicación de PyQt, que es necesaria para ejecutar cualquier programa que utilice esta biblioteca para la interfaz gráfica. QApplication es la clase principal que maneja la configuración y el control de la aplicación, y sys.argv se pasa como argumento para permitir que la aplicación reciba argumentos de línea de comandos si es necesario. Esta línea es esencial para iniciar el entorno de PyQt y preparar la aplicación para mostrar la ventana principal y manejar eventos de usuario.
    aplicacion.setStyle("Fusion") # Establecemos el estilo de la aplicación a "Fusion", que es uno de los estilos predefinidos en PyQt. Este estilo proporciona una apariencia moderna y uniforme para los widgets de la interfaz gráfica, lo que mejora la estética visual de la aplicación. Al establecer el estilo antes de crear la ventana principal, nos aseguramos de que todos los elementos de la interfaz se rendericen con este estilo, lo que contribuye a una experiencia de usuario más agradable y coherente.

    ventana = MainWindow() # Creamos una instancia de la clase MainWindow, que es la ventana principal de nuestra aplicación. Esta clase contiene toda la lógica para cargar el dataset, procesar las imágenes, realizar el emparejamiento entre cámaras y dibujar los resultados en la interfaz. Al crear esta instancia, se inicializa la ventana y se prepara para mostrarla al usuario, lo que nos permite interactuar con la aplicación y visualizar los resultados del procesamiento de las imágenes de las cámaras.
    ventana.show() # Mostramos la ventana principal de la aplicación, lo que hace que la interfaz gráfica sea visible para el usuario. Esta línea es esencial para iniciar el ciclo de eventos de la aplicación y permitir que el usuario interactúe con la ventana, como seleccionar cámaras, avanzar o retroceder en los fotogramas, y ver los resultados del emparejamiento entre las cámaras. Sin esta línea, la ventana no se mostraría y el usuario no podría interactuar con la aplicación.

    sys.exit(aplicacion.exec()) # Iniciamos el ciclo de eventos de la aplicación utilizando aplicacion.exec(), lo que permite que la aplicación responda a eventos de usuario, como clics, selecciones y actualizaciones de la interfaz. La función sys.exit() se utiliza para asegurarse de que la aplicación se cierre correctamente cuando el usuario decida salir, devolviendo el código de salida apropiado al sistema operativo. Esta línea es esencial para mantener la aplicación en ejecución y permitir que el usuario interactúe con ella hasta que decida cerrarla.
