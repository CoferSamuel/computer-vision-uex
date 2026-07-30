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
        ruta_ui = os.path.join(os.path.dirname(__file__), "mainwindow.ui")
        archivo_ui = QFile(ruta_ui)
        archivo_ui.open(QFile.ReadOnly)
        cargador = QUiLoader()
        self.ui = cargador.load(archivo_ui, self)
        archivo_ui.close()

        self.setCentralWidget(self.ui.centralwidget)
        self.setStatusBar(self.ui.statusbar)

        # Estado interno de la aplicación
        self.datos_dataset = None             # Guarda la lista parseada del archivo JSON del multi-cámara
        self.dir_base = ""                    # Guarda el directorio base de donde sacamos las fotos
        self.indice_fotograma_actual = 0      # Índice entero del frame temporal actual
        self.esta_reproduciendo = False       # Estado booleano de la reproducción

        # Aquí guardamos las imágenes que vamos a pintar en la interfaz
        self.imagen_izq = np.zeros((ALTO, ANCHO, 3), dtype=np.uint8)
        self.imagen_der = np.zeros((ALTO, ANCHO, 3), dtype=np.uint8)
        self.imagenes_a_mostrar = []          # Lista de tuplas mapeando matrices a sus widgets visuales
        
        # Guardaremos aquí los resultados del emparejamiento para dibujar
        self.personas_izq = [] 
        self.personas_der = []
        self.indices_matcheados = {} # Diccionario {indice_izq: indice_der}

        # Conexión dinámica de los widgets

        # Conectar los botones y elementos interactivos a sus respectivos métodos
        self.ui.btnLoadData.clicked.connect(self.cargar_dataset)
        self.ui.btnPlayPause.clicked.connect(self.controlar_reproduccion)
        self.ui.sliderProgress.valueChanged.connect(self.buscar_fotograma)
        self.ui.spinBoxStep.valueChanged.connect(self.cambiar_paso)
        
        # Conectar las combox boxes para que repinten cuando cambiamos la cámara en uso
        self.ui.comboBoxLeft.currentIndexChanged.connect(self.actualizar_vistas)
        self.ui.comboBoxRight.currentIndexChanged.connect(self.actualizar_vistas)

        # Temporizador para ciclo lógico

        # Controla los tics temporales en base al "Step (ms)" introducido por el usuario.
        self.temporizador = QTimer()
        self.temporizador.setInterval(self.ui.spinBoxStep.value())
        self.temporizador.timeout.connect(self.siguiente_fotograma)

        # Cargar iconos de reproducción

        # Construimos las rutas absolutas para garantizar que se encuentren siempre.
        dir_iconos = os.path.join(os.path.dirname(__file__), "iconos")
        self.icono_reproducir = QIcon(os.path.join(dir_iconos, "play.png"))
        self.icono_pausa      = QIcon(os.path.join(dir_iconos, "pause.png"))

        # Aplicar icono inicial (Play) al botón y eliminar el texto residual
        self.ui.btnPlayPause.setIcon(self.icono_reproducir)
        self.ui.btnPlayPause.setText("")
        self.ui.btnPlayPause.setIconSize(QSize(24, 24))

        # Configuramos dimensión de ventana base según el tamaño preferido por el usuario
        self.resize(900, 450)

    def cargar_dataset(self):
        """Abre un diálogo y carga todo el archivo JSON extrayendo las secuencias de imagen multicámara."""
        nombre_archivo, _ = QFileDialog.getOpenFileName(
            self,
            "Cargar Dataset JSON",
            "",
            "JSON Files (*.json);;All Files (*)"
        )

        if nombre_archivo:
            try:
                # Se descodifica y almacena el contenido del JSON en un array
                with open(nombre_archivo, 'r') as f:
                    self.datos_dataset = json.load(f)
                
                # Se archiva la ruta padre del JSON para concatenarla a las rutas imagen más tarde
                self.dir_base = os.path.dirname(nombre_archivo)
                
                # Ajustar el slider en base a la magnitud total de la secuencia
                total_fotogramas = len(self.datos_dataset)
                self.ui.sliderProgress.setMinimum(0)
                self.ui.sliderProgress.setMaximum(total_fotogramas - 1)
                self.ui.sliderProgress.setValue(0)
                
                # Descubrir e iterar qué cámaras existen observando el primer diccionario temporal
                if total_fotogramas > 0:
                    datos_primer_fotograma = self.datos_dataset[0]
                    camaras = list(datos_primer_fotograma.keys())
                    camaras.sort()
                    
                    # Rellenar los enumeradores del QComboBox para visualizar
                    self.ui.comboBoxLeft.clear()
                    self.ui.comboBoxRight.clear()
                    self.ui.comboBoxLeft.addItems(camaras)
                    self.ui.comboBoxRight.addItems(camaras)

                    # Poner cámaras distintas por defecto si hay más de una
                    if len(camaras) >= 2:
                        self.ui.comboBoxRight.setCurrentIndex(1)
                    
                    # Volver al primer frame y pintar las fotos
                    self.indice_fotograma_actual = 0
                    self.ui.statusbar.showMessage(f"Dataset cargado con éxito. Total fotogramas: {len(self.datos_dataset)}", 3000)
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
        if self.datos_dataset:
            self.indice_fotograma_actual += 1
            if self.indice_fotograma_actual >= len(self.datos_dataset):
                self.indice_fotograma_actual = 0  # Rebobinar ciclo de fotogramas
                self.ui.sliderProgress.setValue(0)
            else:
                # Al cambiar el valor del slider se actualiza la foto
                self.ui.sliderProgress.setValue(self.indice_fotograma_actual)

    def cargar_imagen_camara(self, nombre_camara):
        """Carga la imagen de la cámara indicada para el fotograma actual."""
        if not self.datos_dataset or self.indice_fotograma_actual >= len(self.datos_dataset):
            return np.zeros((ALTO, ANCHO, 3), dtype=np.uint8)

        # Acceder al momento deseado
        datos_fotograma = self.datos_dataset[self.indice_fotograma_actual]
        
        if nombre_camara in datos_fotograma:
            # Juntar las rutas para tener la dirección completa de la imagen
            ruta_relativa = datos_fotograma[nombre_camara].get("file", "")
            ruta_absoluta = os.path.join(self.dir_base, ruta_relativa)
            
            # Cargar la imagen y cambiar su tamaño
            img = cv2.imread(ruta_absoluta)
            if img is not None:
                return cv2.resize(img, (ANCHO, ALTO))
                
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
        self.imagen_izq = self.cargar_imagen_camara(cam_izq)
        self.imagen_der = self.cargar_imagen_camara(cam_der)

        # Extraer descriptores y realizar emparejamiento
        # Llamamos a nuestra función para sacar los datos del frame y luego emparejar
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

    def paintEvent(self, evento):
        """Método que procesa la transformación de matriz Numpy a QImage compatible con el Qt Painter."""
        pintor = QPainter(self)
        
        # Desempaquetar los bloques y repintarlos
        for img, elemento_ui in self.imagenes_a_mostrar:
            if img is None:
                continue

            rect = elemento_ui.geometry()
            
            # Opción BGR a RGB, OpenCV decodifica BGR por defecto y Qt exige RGB.
            if len(img.shape) == 3 and img.shape[2] == 3:
                imagen_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            else:
                imagen_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)

            # Extraer dimensiones originales de la imagen
            img_h, img_w = imagen_rgb.shape[:2]
            
            # Calcular el factor de escala garantizando que no se deforme el aspect ratio
            escala = min(rect.width() / img_w, rect.height() / img_h)
            nuevo_ancho = int(img_w * escala)
            nuevo_alto = int(img_h * escala)

            # Redimensionar la imagen a las nuevas dimensiones proporcionales
            imagen_rgb = cv2.resize(imagen_rgb, (nuevo_ancho, nuevo_alto))
            
            # Nos aseguramos de que los datos estén bien para que Qt no falle
            imagen_rgb = np.ascontiguousarray(imagen_rgb)
            bytes_por_linea = imagen_rgb.strides[0]
            
            # Convertimos la matriz de píxeles en una imagen que entienda Qt
            q_img = QImage(
                imagen_rgb.data,
                nuevo_ancho,
                nuevo_alto,
                bytes_por_linea,
                QImage.Format_RGB888
            )
            
            # Determinar coordenadas de dibujado centradas dentro del marco
            desfase_x = rect.x() + (rect.width() - nuevo_ancho) // 2
            desfase_y = rect.y() + (rect.height() - nuevo_alto) // 2

            pintor.drawImage(desfase_x, desfase_y, q_img)

        pintor.end()

        # Crear cuadrado exterior
    
    def extraer_datos_camara(self, img, cam):
        """Esta función extrae los descriptores de cada persona de la cámara."""
        # Extraer los datos del JSON
        datos_fotograma = self.datos_dataset[self.indice_fotograma_actual]
        personas_data = datos_fotograma[cam].get("people", [])
        
        listado = [] # Lista para guardar las personas que vamos encontrando
        for p in personas_data:
            pers = {
                "bbox": p["bounding_box"],
                "hists": {},
                "id_aux": p.get("id", 0)
            }
            
            # Sacamos los puntos (articulaciones) y su histograma
            joints = p.get("joints", {})
            r = TAM_VENTANA // 2
            
            for j_id, pos in joints.items():
                # Calculamos el histograma
                px, py = pos
                y1, y2 = max(0, py - r), min(img.shape[0], py + r)
                x1, x2 = max(0, px - r), min(img.shape[1], px + r)
                roi = img[y1:y2, x1:x2]
                
                if roi.size > 0:
                    try:
                        hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
                        # Calculamos histograma H-S con 25 bins cada uno
                        h = cv2.calcHist([hsv_roi], [0, 1], None, [BINS_HIST, BINS_HIST], [0, 180, 0, 256])
                        cv2.normalize(h, h, 0, 1, cv2.NORM_MINMAX)
                        pers["hists"][j_id] = h
                    except:
                        print("Error al sacar histograma de un punto")
            
            listado.append(pers) # Lo metemos en nuestra lista
        
        return listado

    def similitud_personas(self, p1, p2):
        """Función para ver cuánto se parecen dos personas comparando sus puntos."""
        h1 = p1["hists"]
        h2 = p2["hists"]
        
        # Miramos qué puntos tienen en común
        comunes = set(h1.keys()) & set(h2.keys())
        if len(comunes) == 0:
            return 0.0
            
        sim_total = 0.0
        for j in comunes:
            # Comparamos los histogramas con la función de OpenCV
            res = cv2.compareHist(h1[j], h2[j], cv2.HISTCMP_CORREL)
            if res > 0:
                sim_total += res
            
        return sim_total / len(comunes) # Hallamos la media de todos los puntos

    def hacer_emparejamientos(self):
        """Aquí se decide quién es quién en las dos cámaras."""
        num1 = len(self.personas_izq)
        num2 = len(self.personas_der)
        
        if num1 == 0 or num2 == 0:
            self.indices_matcheados = {}
            return

        # Rellenamos una matriz con las similitudes
        m = np.zeros((num1, num2))
        for i in range(num1):
            for j in range(num2):
                m[i, j] = self.similitud_personas(self.personas_izq[i], self.personas_der[j])

        # Usamos permutaciones para probar todas las combinaciones y quedarnos con la mejor
        mejor_score = -1.0
        mejor_emp = {}

        indices1 = list(range(num1))
        indices2 = list(range(num2))

        # El itertools nos ayuda a sacar todas las combinaciones posibles de parejas
        if num1 <= num2:
            for p in itertools.permutations(indices2, num1):
                score = 0.0
                for idx in range(num1):
                    score += m[idx, p[idx]]
                    
                if score > mejor_score:
                    mejor_score = score
                    mejor_emp = {idx: p[idx] for idx in range(num1)}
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
        for i in range(len(self.personas_izq)):
            persona = self.personas_izq[i]
            # Sacamos su ID de pareja si tiene
            id_p = self.indices_matcheados.get(i)
            
            if id_p is not None:
                color = COLORES_FIJOS[i % len(COLORES_FIJOS)]
                # Dibujamos directamente aquí la caja
                b = persona["bbox"]
                cv2.rectangle(self.imagen_izq, (b[0], b[1]), (b[2], b[3]), color, 2)
            else:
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
    aplicacion = QApplication(sys.argv)
    aplicacion.setStyle("Fusion")

    ventana = MainWindow()
    ventana.show()

    sys.exit(aplicacion.exec())
