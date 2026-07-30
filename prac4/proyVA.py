import os
import sys

# Desactivar la integración OpenGL de XCB antes de importar Qt (evita crasheos)
os.environ['QT_XCB_GL_INTEGRATION'] = 'none'

from PySide6.QtGui import QPainter, QImage, QIcon
from PySide6.QtCore import Qt, QFile, QTimer, QSize
from PySide6.QtWidgets import (
    QApplication, QMainWindow, QFileDialog,
    QLabel, QSlider, QPushButton, QComboBox, QSpinBox,
    QCheckBox, QVBoxLayout, QDialog
)
from PySide6.QtUiTools import QUiLoader
import cv2
import numpy as np

from PySide6.QtWidgets import QFileDialog
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QVBoxLayout

# Resolución estándar a la que se redimensionan las imágenes
ANCHO = 640
ALTO = 480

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
       
        # --- Configuración del Icono y Título ---
        directorio_base = os.path.dirname(os.path.abspath(__file__))
        ruta_icono = os.path.join(directorio_base, "cool.png")
        
        if os.path.exists(ruta_icono):
            icono = QIcon(ruta_icono)
            if not icono.isNull():
                self.setWindowIcon(icono)

        self.setWindowTitle(self.ui.windowTitle())
        
        self.setCentralWidget(self.ui.centralwidget) # Establecer el widget central de la ventana principal 

        # --- Estado de la imagen y visualización ---
        # Aseguramos que los arrays sean válidos desde el principio para evitar errores en paintEvent
        self.imagen_izq = np.zeros((ALTO, ANCHO, 3), dtype=np.uint8)
        self.imagen_der = np.zeros((ALTO, ANCHO, 3), dtype=np.uint8)
        
        # Esta lista contendrá las tuplas (imagen, elemento_UI) para el pintor
        self.imagesToShow = []

        # --- Configuración del temporizador ---
        # El temporizador activa el método 'compute' periódicamente para actualizar la vista
        self.timer = QTimer()
        self.timer.setInterval(33)  # Aproximadamente 30 fotogramas por segundo (FPS)
        self.timer.timeout.connect(self.compute)
        self.timer.start()

        # Configuración de los widgets de la interfaz
        self.ui.comboBoxModel.addItems(["FCN", "ENet"])
        
        # Conexión dinámica de los widgets
        # Conectar los botones y elementos interactivos a sus respectivos métodos
        self.ui.btnLoadImage.clicked.connect(self.load_image)        
        self.ui.btnSegmentation.clicked.connect(self.segmentar_imagen) # Conectar el botón de segmentación para imprimir "OK" (esto se puede reemplazar por la función que realice la segmentación de la imagen y actualice la interfaz con los resultados)
        self.ui.horizontalScrollBarCat.valueChanged.connect(self.actualizar_mezcla) # Conectar el scroll bar horizontal para cambiar de categoría y actualizar la interfaz con los datos correspondientes
        self.ui.btnCat.clicked.connect(self.actualizar_mezcla) # Conectar el cambio de selección en el comboBox de categorías para imprimir "OK" (esto se puede reemplazar por la función que actualice la categoría seleccionada y muestre los datos correspondientes)
        self.ui.btnCat.clicked.connect(self.mostrar_dialogo_categorias)

        # --- Segmentación ---

        # Diccionario para guardar los datos de los modelos
        self.models_data = {
            "ENet": {
                "net": None,
                "classes": [],
                "colors": []
            },
            "FCN": {
                "net": None,
                "classes": [],
                "colors": []
            }
        }

        # Definimos la ruta base para asegurar que las rutas sean absolutas
        directorio_base = os.path.dirname(os.path.abspath(__file__))
        ruta_net_data = os.path.join(directorio_base, "netData")

        self.models_data["ENet"]["net"] = cv2.dnn.readNet(os.path.join(ruta_net_data, "enet-model.net"))
        self.models_data["FCN"]["net"] = cv2.dnn.readNet(os.path.join(ruta_net_data, "fcn.prototxt"), os.path.join(ruta_net_data, "fcn.caffemodel"))

        self.models_data["ENet"]["colors"] = self.load_colors(os.path.join(ruta_net_data, "enet-colors.txt"))
        self.models_data["FCN"]["colors"] = self.load_colors(os.path.join(ruta_net_data, "fcn-colors.txt"))

        self.models_data["ENet"]["classes"] = self.load_classes(os.path.join(ruta_net_data, "enet-classes.txt"))
        self.models_data["FCN"]["classes"] = self.load_classes(os.path.join(ruta_net_data, "fcn-classes.txt"))
    
    def compute(self):
        self.imagesToShow = [
            (self.imagen_izq, self.ui.viewportLeft),
            (self.imagen_der, self.ui.viewportRight)
        ]
        self.update()

    def load_colors(self, path):
        with open(path, "r") as f:
            # Divide por comas y convierte a enteros para cada línea
            return [tuple(map(int, line.strip().split(','))) for line in f]

    def load_classes(self, path):
        with open(path, "r") as f:
            # Lee cada línea y quita los espacios en blanco
            return [line.strip() for line in f]

    def load_image(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "Open Image", "", "Images (*.png *.jpg *.jpeg *.bmp)")
        if file_path:
            # Cargamos la imagen usando OpenCV (Formato BGR) -> Usamos cv2.imread que es más rápido y directo
            img_bgr = cv2.imread(file_path)
            if img_bgr is not None:
                # Redimensionamos la imagen a la resolución estándar (640x480)
                self.imagen_izq = cv2.resize(img_bgr, (ANCHO, ALTO))
                # Hacemos una copia para la imagen derecha
                self.imagen_der = self.imagen_izq.copy()

                # --- Borrar la máscara anterior ---
                if hasattr(self, 'img_mascara_color'):
                    del self.img_mascara_color
                
                # Resetear el scrollbar a 0%
                self.ui.horizontalScrollBarCat.setValue(0)

    def paintEvent(self, event):
        # 1. Inicializar el objeto painter para la ventana principal
        painter = QPainter(self)
        
        for img, ui_elem in self.imagesToShow:
            # 2. Obtener la geometría (coordenadas y tamaño) del frame de la UI
            rect = ui_elem.geometry()
            
            # 3. Alineación de Memoria: Optimizar el ancho para que sea múltiplo de 4
            # Esto evita artefactos visuales y "cizallamiento" en la renderización
            ancho_ajustado = (rect.width() // 4) * 4
            alto_ajustado = rect.height()
            
            # 4. Conversión de Espacio de Color
            # OpenCV usa BGR, pero QImage requiere RGB
            if len(img.shape) == 3 and img.shape[2] == 3:
                img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            else:
                img_rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            
            # 5. Transformación Espacial
            # Redimensionar la imagen para que se ajuste a las dimensiones del viewport de la UI
            img_render = cv2.resize(img_rgb, (ancho_ajustado, alto_ajustado))
            
            # 6. Conversión de Formato
            # Crear una imagen compatible con Qt a partir del buffer de NumPy
            bytes_por_linea = ancho_ajustado * 3  # 3 channels (RGB)
            q_img = QImage(img_render.data, 
                           ancho_ajustado, 
                           alto_ajustado, 
                           bytes_por_linea, 
                           QImage.Format_RGB888)
            
            # 7. Renderizado
            # Dibujar la imagen convertida en las coordenadas exactas del elemento de la UI
            painter.drawImage(rect.x(), rect.y(), q_img)
            
        # 8. Limpieza
        # Liberar los recursos del painter
        painter.end()

    def segmentar_imagen(self):
        # Extraer datos del modelo

        # Saber cual es el modelo a usar
        nombre_modelo = self.ui.comboBoxModel.currentText()

        # Extraer la red neuronal y sus metadatos del diccionario
        datos = self.models_data[nombre_modelo]
        red = datos["net"]
        colores = datos["colors"]
        clases = datos["classes"]

        # Pre-procesamiento

        if nombre_modelo == "ENet":
            blob = cv2.dnn.blobFromImage(self.imagen_izq, 
                                        scalefactor=1.0/255.0, # Factor de escala (normalización de los valores de la imagen a un rango de 0 a 1)
                                        size=(1024, 512), # Tamaño de la imagen (el tamaño al que está entrenada la red)
                                        mean=(0, 0, 0), # Media de los canales B, G y R
                                        swapRB=True, # Intercambiar los canales BGR a RGB
                                        crop=False) # Recortar la imagen
        else: # Para FCN
            # Calcular la media de los canales B, G y R
            media = cv2.mean(self.imagen_izq)[:3]
            blob = cv2.dnn.blobFromImage(self.imagen_izq, 
                                        scalefactor=1.0, # Factor de escala (normalización de los valores de la imagen a un rango de 0 a 1)
                                        size=(500, 330), # Tamaño de la imagen (el tamaño al que está entrenada la red)
                                        mean=media, # Media de los canales B, G y R
                                        swapRB=False, # Intercambiar los canales BGR a RGB
                                        crop=False) # Recortar la imagen

        # Ejecución del modelo
        red.setInput(blob) # Establecer el blob como entrada de la red. 
        predicted = red.forward() # Ejecutar la red y obtener el mapa de clases. (Es un array con la forma (1, num_classes, height, width))

        # Post-procesamiento
        # predicted[0] tiene la forma (num_classes, height, width)
        # axis=0 se refiere a la dimensión 'num_classes'
        mapa_clases = np.argmax(predicted[0], axis=0).astype(np.uint8)

        # Redimensionamos el mapa de clases al tamaño original de la imagen
        # Usamos INTER_NEAREST para evitar el suavizado de bordes
        mapa_clases = cv2.resize(mapa_clases, (ANCHO, ALTO), interpolation=cv2.INTER_NEAREST)

        # 1. Guardamos estos atributos de la clase
        self.ultimo_mapa_clases = mapa_clases
        self.ultimos_colores = colores
        
        # 2. Si es la primera vez que segmentamos, seleccionamos todas las categorías por defecto
        if not hasattr(self, 'indices_seleccionados'):
            self.indices_seleccionados = list(range(len(colores)))

        # Dibujado
        self.dibujar_imagen_segmentada(mapa_clases, colores)

    def dibujar_imagen_segmentada(self, mapa_clases, colores):  
        # Crear una imagen en color completamente negra del mismo tamaño
        self.img_mascara_color = np.zeros((ALTO, ANCHO, 3), dtype=np.uint8)

        # Asignar un color a cada pixel según su categoría
        for i, color in enumerate(colores):
            # Solo usamos el color de la categoría si está seleccionada; en caso contrario, usamos el color 0
            if i in self.indices_seleccionados:
                self.img_mascara_color[mapa_clases == i] = color
            else:
                self.img_mascara_color[mapa_clases == i] = colores[0]
        # Actualizamos la imagen derecha según la transparencia
        self.actualizar_mezcla()
        
    def actualizar_mezcla(self):
        # Solo proceder si se ha creado la máscara
        if hasattr(self, 'img_mascara_color'):
            # Obtenemos el valor del deslizador de transparencia (0.0 a 1.0)
            p = self.ui.horizontalScrollBarCat.value() / 100.0
            
            # Realizamos la suma ponderada
            self.imagen_der = cv2.addWeighted(self.imagen_izq, 1 - p, self.img_mascara_color, p, 0)

    def mostrar_dialogo_categorias(self):
        # 1. Cargar la UI
        loader = QUiLoader()
        dialogo = loader.load(os.path.join(os.path.dirname(__file__), "classes_dialog.ui"), self)
        
        # 2. Configurar el Layout
        layout = QVBoxLayout(dialogo.scrollAreaWidgetContents)
        nombre_modelo = self.ui.comboBoxModel.currentText()
        clases = self.models_data[nombre_modelo]["classes"]
        
        check_boxes = []
        # Usamos enumerate para obtener tanto el índice (i) como el nombre (nombre)
        for i, nombre in enumerate(clases):
            cb = QCheckBox(nombre)
            
            # La lógica es establecer la selección SOLO si estaba en nuestra lista guardada
            if hasattr(self, 'indices_seleccionados'):
                cb.setChecked(i in self.indices_seleccionados)
            else:
                cb.setChecked(True) # Por defecto, todas las categorías están seleccionadas
                
            layout.addWidget(cb)
            check_boxes.append(cb)

        # 3. Mostramos el diálogo
        if dialogo.exec():
            # Guardamos los índices seleccionados
            self.indices_seleccionados = [i for i, cb in enumerate(check_boxes) if cb.isChecked()]
            # Actualizamos la imagen para reflejar el cambio
            self.dibujar_imagen_segmentada(self.ultimo_mapa_clases, self.ultimos_colores)

    # Métodos DEBUG
    def printOK(self):
        button = self.sender()
        print(f"OK {button.objectName()}", flush=True)
    


if __name__ == "__main__":
    aplicacion = QApplication(sys.argv) # Creamos la aplicación de PyQt, que es necesaria para ejecutar cualquier programa que utilice esta biblioteca para la interfaz gráfica. QApplication es la clase principal que maneja la configuración y el control de la aplicación, y sys.argv se pasa como argumento para permitir que la aplicación reciba argumentos de línea de comandos si es necesario. Esta línea es esencial para iniciar el entorno de PyQt y preparar la aplicación para mostrar la ventana principal y manejar eventos de usuario.
    aplicacion.setStyle("Fusion") # Establecemos el estilo de la aplicación a "Fusion", que es uno de los estilos predefinidos en PyQt. Este estilo proporciona una apariencia moderna y uniforme para los widgets de la interfaz gráfica, lo que mejora la estética visual de la aplicación. Al establecer el estilo antes de crear la ventana principal, nos aseguramos de que todos los elementos de la interfaz se rendericen con este estilo, lo que contribuye a una experiencia de usuario más agradable y coherente.

    # Nombre de la aplicación e identificador para el Dock
    aplicacion.setApplicationName("proyVA")
    aplicacion.setDesktopFileName("proyVA")
    
    # Configuración global del icono (esencial para la integración con el dock/barra de tareas)
    ruta_icono_global = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cool.png")
    if os.path.exists(ruta_icono_global):
        icono_global = QIcon(ruta_icono_global)
        if not icono_global.isNull():
            aplicacion.setWindowIcon(icono_global)
    
    ventana = MainWindow() # Creamos una instancia de la clase MainWindow...
    ventana.show() # Mostramos la ventana principal de la aplicación, lo que hace que la interfaz gráfica sea visible para el usuario. Esta línea es esencial para iniciar el ciclo de eventos de la aplicación y permitir que el usuario interactúe con la ventana, como seleccionar cámaras, avanzar o retroceder en los fotogramas, y ver los resultados del emparejamiento entre las cámaras. Sin esta línea, la ventana no se mostraría y el usuario no podría interactuar con la aplicación.

    sys.exit(aplicacion.exec()) # Iniciamos el ciclo de eventos de la aplicación utilizando aplicacion.exec(), lo que permite que la aplicación responda a eventos de usuario, como clics, selecciones y actualizaciones de la interfaz. La función sys.exit() se utiliza para asegurarse de que la aplicación se cierre correctamente cuando el usuario decida salir, devolviendo el código de salida apropiado al sistema operativo. Esta línea es esencial para mantener la aplicación en ejecución y permitir que el usuario interactúe con ella hasta que decida cerrarla.
