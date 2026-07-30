import os
import sys

from PySide6.QtCore import QFile, QTimer, Qt
from PySide6.QtGui import QImage, QPainter
from PySide6.QtUiTools import QUiLoader
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

import cv2
import numpy as np

# Dimensiones internas de las imágenes
ANCHO = 640
ALTO = 480

# Nombres de las operaciones de la interfaz
OPERACIONES = [
    "Transform pixel",
    "Thresholding",
    "Equalize",
    "Gaussian Blur",
    "Median Blur",
    "Linear Filter",
    "Dilate",
    "Erode",
]


class VentanaPrincipal(QMainWindow):
    """Clase de la ventana principal de la aplicación."""

    def __init__(self):
        super().__init__()

        self.dir_base = os.path.dirname(__file__) # Devuelve el directorio donde se encuentra el archivo .py

        # Carga la interfaz diseñada en Qt Creator
        self.interfaz = self.cargar_archivo_ui("mainwindow.ui") # Carga el archivo .ui
        self.setCentralWidget(self.interfaz.centralwidget) # Establece el widget central de la ventana. El widget central es el contenedor principal donde se colocan todos los demás widgets

        # Configuración de la webcam
        self.capturador = cv2.VideoCapture(0) # Crea un objeto VideoCapture que se encarga de capturar imágenes de la webcam. El 0 indica que se debe usar la cámara predeterminada. Si se tiene más de una cámara, se puede cambiar el número
        self.camara_disponible = self.capturador.isOpened() # Devuelve True si la cámara está disponible, False en caso contrario
        self.usando_imagen_cargada = False # Variable que indica si se está usando una imagen cargada desde disco

        # Buffers de imagen de entrada y de salida
        self.procesar_en_color = False # Variable que indica si se está procesando la imagen en color
        self.imagen_color = np.zeros((ALTO, ANCHO, 3), dtype=np.uint8) # Buffer de imagen en color
        self.imagen_gris = np.zeros((ALTO, ANCHO), dtype=np.uint8) # Buffer de imagen en escala de grises
        self.imagen_gris_destino = np.zeros((ALTO, ANCHO), dtype=np.uint8) # Buffer de imagen en escala de grises de salida
        self.imagen_color_destino = np.zeros((ALTO, ANCHO, 3), dtype=np.uint8) # Buffer de imagen en color de salida

        # Variables para histogramas y renderizado
        self.histograma_origen = None # Buffer de histograma de la imagen de origen
        self.histograma_destino = None # Buffer de histograma de la imagen de salida

        self.imagenes_a_mostrar = [] # Lista de imágenes a mostrar (original y procesada), incluye histogramas


        # Parámetros iniciales de los filtros
        self.valor_umbral = 128 # Valor umbral para el filtro de umbralización. 128 es el valor por defecto porque es la media de la escala de grises (0-255)
        self.ancho_kernel = 3 # Tamaño del kernel para los filtros (3x3 es el tamaño por defecto)
        
        # Puntos de control por defecto de la LUT de contraste
        self.puntos_pixel_r = [0, 85, 170, 255] # Puntos de control por defecto de la LUT de contraste
        self.puntos_pixel_s = [0, 85, 170, 255] # Puntos de control por defecto de la LUT de contraste
        self.lut_pixel = self.construir_lut(self.puntos_pixel_r, self.puntos_pixel_s) # Construye la LUT de contraste
        
        # Kernel 3x3 inicial (identidad) para el filtro lineal
        self.kernel_lineal = np.array(
            [[0, 0, 0], [0, 1, 0], [0, 0, 0]]
        )
        self.valor_añadido_lineal = 0
        self.orden_operaciones = ["Transform pixel"] # Lista que guarda el orden de las operaciones
        self.operacion_actual = "Transform pixel" # Operación actualmente seleccionada

        # Conecta los botones de control básicos
        self.configurar_botones()

        self.configurar_temporizador()

        if self.camara_disponible:
            print("Cámara conectada correctamente")
        else:
            self.interfaz.captureButton.setEnabled(False)
            print("No se pudo abrir la cámara. Usa 'Load Image' para cargar imágenes.")

    def cargar_archivo_ui(self, nombre_archivo):
        """Carga dinámicamente un archivo .ui."""
        ruta_ui = os.path.join(self.dir_base, nombre_archivo) # Une el directorio base con el nombre del archivo .ui
        archivo_ui = QFile(ruta_ui) # Crea un objeto QFile con la ruta del archivo .ui
        archivo_ui.open(QFile.ReadOnly) # Abre el archivo .ui en modo solo lectura

        cargador = QUiLoader() # Crea un objeto QUiLoader que se encarga de cargar el archivo .ui
        componente = cargador.load(archivo_ui, self) # Carga el archivo .ui y lo convierte en un objeto Python
        archivo_ui.close() # Cierra el archivo .ui

        return componente # Devuelve el objeto Python creado a partir del archivo .ui

    def configurar_botones(self):
        """Conecta los botones"""
        self.interfaz.captureButton.clicked.connect(self.cambiar_boton_captura)
        self.interfaz.loadImageButton.clicked.connect(self.cargar_imagen)
        self.interfaz.saveImageButton.clicked.connect(self.guardar_imagen)

        self.interfaz.colorButton.clicked.connect(self.cambiar_boton_color)

        # Conecta los eventos de cambio en los parámetros de la interfaz
        self.interfaz.opSelector.currentTextChanged.connect(self.al_cambiar_operacion)
        self.interfaz.kernelWidth.valueChanged.connect(self.al_cambiar_ancho_kernel)
        self.interfaz.thresold.valueChanged.connect(self.al_cambiar_umbral)

        # Botones que abren las ventanas de configuración de filtros
        self.interfaz.pixelTrans.clicked.connect(self.configurar_transformacion_pixel)
        self.interfaz.opOrder.clicked.connect(self.configurar_orden_operaciones)
        self.interfaz.setKernel.clicked.connect(self.configurar_kernel_lineal)

    def cambiar_boton_color(self, activo):
        """Alterna el modo de procesamiento entre color y escala de grises."""
        self.procesar_en_color = activo
        if activo:
            self.interfaz.colorButton.setText("Gray Image")
        else:
            self.interfaz.colorButton.setText("Color Image")

    def configurar_temporizador(self):
        """Inicializa el temporizador de refresco (~30 FPS)."""
        self.temporizador = QTimer()
        self.temporizador.setInterval(33)
        self.temporizador.timeout.connect(self.procesar_imagen)
        self.temporizador.start()

    def al_cambiar_operacion(self, nombre_operacion):
        self.operacion_actual = nombre_operacion

    def al_cambiar_umbral(self, valor):
        self.valor_umbral = int(valor)

    def al_cambiar_ancho_kernel(self, valor):
        # Garantiza que el tamaño del kernel sea siempre impar
        if valor % 2 == 0:
            valor += 1
            self.interfaz.kernelWidth.blockSignals(True) # Bloquea las señales del spinner para evitar que se dispare el evento de cambio de valor mientras se está cambiando
            self.interfaz.kernelWidth.setValue(valor) # Establece el valor del spinner al valor modificado
            self.interfaz.kernelWidth.blockSignals(False) # Desbloquea las señales del spinner
        self.ancho_kernel = int(valor)

    def procesar_imagen(self):
        """Función principal que procesa la imagen actual."""
        # Captura un frame si la cámara está activa y no hay imagen cargada de disco
        if self.camara_disponible and not self.usando_imagen_cargada and self.interfaz.captureButton.isChecked():
            ret, frame = self.capturador.read()
            if ret:
                self.imagen_color = cv2.resize(frame, (ANCHO, ALTO))

        self.imagen_gris = cv2.cvtColor(self.imagen_color, cv2.COLOR_BGR2GRAY) # Convierte la imagen a escala de grises

        # Si se procesa en color, separamos los canales HSV
        if self.procesar_en_color:
            # Procesado en color: filtramos solo el canal V del espacio HSV para no alterar los colores
            hsv = cv2.cvtColor(self.imagen_color, cv2.COLOR_BGR2HSV)
            h, s, v = cv2.split(hsv)

            v_destino = self.aplicar_secuencia_operaciones(v)

            hsv_fusionado = cv2.merge([h, s, v_destino])
            self.imagen_color_destino = cv2.cvtColor(hsv_fusionado, cv2.COLOR_HSV2BGR)

            self.histograma_origen = self.calcular_histograma(v) # Calcula el histograma del canal V original
            self.histograma_destino = self.calcular_histograma(v_destino) # Calcula el histograma del canal V procesado

            geom_origen = self.interfaz.histogramLabelS.geometry() # Obtiene la geometría del label del histograma original
            geom_destino = self.interfaz.histogramLabelD.geometry() # Obtiene la geometría del label del histograma destino
            img_hist_origen = self.dibujar_histograma(self.histograma_origen, geom_origen.width(), geom_origen.height()) # Dibuja el histograma original
            img_hist_destino = self.dibujar_histograma(self.histograma_destino, geom_destino.width(), geom_destino.height())

            self.imagenes_a_mostrar = [
                (self.imagen_color, self.interfaz.imageFrameS),
                (self.imagen_color_destino, self.interfaz.imageFrameD),
                (img_hist_origen, self.interfaz.histogramLabelS),
                (img_hist_destino, self.interfaz.histogramLabelD),
            ]
        else:
            # Procesado estándar en escala de grises
            self.imagen_gris_destino = self.aplicar_secuencia_operaciones(self.imagen_gris)

            self.histograma_origen = self.calcular_histograma(self.imagen_gris)
            self.histograma_destino = self.calcular_histograma(self.imagen_gris_destino)

            geom_origen = self.interfaz.histogramLabelS.geometry()
            geom_destino = self.interfaz.histogramLabelD.geometry()
            img_hist_origen = self.dibujar_histograma(self.histograma_origen, geom_origen.width(), geom_origen.height())
            img_hist_destino = self.dibujar_histograma(self.histograma_destino, geom_destino.width(), geom_destino.height())

            self.imagenes_a_mostrar = [
                (self.imagen_gris, self.interfaz.imageFrameS),
                (self.imagen_gris_destino, self.interfaz.imageFrameD),
                (img_hist_origen, self.interfaz.histogramLabelS),
                (img_hist_destino, self.interfaz.histogramLabelD),
            ]

        self.update()

    def aplicar_secuencia_operaciones(self, imagen_gris_origen):
        """Aplica la operación seleccionada o el conjunto de operaciones en serie."""

        # Si se aplica varias operaciones, se aplica cada una en orden
        if self.operacion_actual == "Apply several":
            resultado = imagen_gris_origen.copy() # Copia la imagen original para no modificarla. Es la imagen en gris y no la de color porque se procesa en gris. Hacer una copia del canal V es en la práctica una imagen en escala de grises.
            for nombre_operacion in self.orden_operaciones:
                resultado = self.aplicar_operacion_unica(resultado, nombre_operacion)
            return resultado

        # Si se aplica una sola operación, se aplica directamente
        return self.aplicar_operacion_unica(imagen_gris_origen, self.operacion_actual)

    def aplicar_operacion_unica(self, imagen_gris_origen, nombre_operacion):
        """Ejecuta una operación individual de visión artificial sobre el canal."""
        if nombre_operacion == "Transform pixel":
            # Transformación de contraste por tramos mediante la Lookup Table
            return cv2.LUT(imagen_gris_origen, self.lut_pixel)

        if nombre_operacion == "Thresholding":
            # Binarización simple con umbral manual
            return self.umbralizar_imagen(imagen_gris_origen)

        if nombre_operacion == "Equalize":
            # Ecualización del histograma global
            return cv2.equalizeHist(imagen_gris_origen)

        if nombre_operacion == "Gaussian Blur":
            # Suavizado gaussiano con sigma calculado como w/5.0
            sigma = float(self.ancho_kernel) / 5.0 # Calcula sigma a partir del ancho del kernel. Sigma es la desviación estándar de la distribución gaussiana que define el kernel
            return cv2.GaussianBlur(imagen_gris_origen, (self.ancho_kernel, self.ancho_kernel), sigmaX=sigma)

        if nombre_operacion == "Median Blur":
            # Filtro de mediana no lineal para quitar ruido
            return cv2.medianBlur(imagen_gris_origen, self.ancho_kernel)

        if nombre_operacion == "Linear Filter":
            # Convolución aplicando el kernel 3x3 y el valor delta de sesgo
            return cv2.filter2D(imagen_gris_origen, ddepth=-1, kernel=self.kernel_lineal, delta=self.valor_añadido_lineal)

        if nombre_operacion == "Dilate":
            # Dilatación: se binariza primero y luego se expanden los blancos
            binaria = self.umbralizar_imagen(imagen_gris_origen)
            elemento_estructurante = np.ones((self.ancho_kernel, self.ancho_kernel), dtype=np.uint8) # Crea una matriz de unos con el tamaño del kernel para usarla como elemento estructurante (kernel morfológico rectangular)
            return cv2.dilate(binaria, elemento_estructurante, iterations=1) # Aplica la dilatación

        if nombre_operacion == "Erode":
            # Erosión: se binariza primero y luego se reducen los blancos
            binaria = self.umbralizar_imagen(imagen_gris_origen)
            elemento_estructurante = np.ones((self.ancho_kernel, self.ancho_kernel), dtype=np.uint8) # Crea una matriz de unos con el tamaño del kernel para usarla como elemento estructurante (kernel morfológico rectangular)
            return cv2.erode(binaria, elemento_estructurante, iterations=1)

        return imagen_gris_origen.copy()

    def umbralizar_imagen(self, imagen_gris_origen):
        """Umbrala la imagen en blanco y negro."""
        _, binaria = cv2.threshold(imagen_gris_origen, self.valor_umbral, 255, cv2.THRESH_BINARY)
        return binaria

    def calcular_histograma(self, imagen_gris):
        """Calcula el histograma de un canal."""
        # Calcula el histograma de la imagen en escala de grises
        histograma = cv2.calcHist([imagen_gris], # Imagen de entrada (lista de imágenes)
         [0], # Índices de los canales (0 para escala de grises, que tiene un solo canal)
         None, # Máscara (None significa que se calcula el histograma de toda la imagen)
         [256], # Número de niveles de intensidad (0-255)
         [0, 256]) # Rango de valores de intensidad
        return histograma.flatten() # Aplana el histograma para que sea un vector unidimensional

    def dibujar_histograma(self, histograma, ancho, alto):
        """Dibuja el histograma en una imagen RGB."""
        imagen_histograma = np.zeros((alto, ancho, 3), dtype=np.uint8) # Crea una imagen en negro (vacía) con el tamaño del histograma
        valor_maximo = np.max(histograma) # Obtiene el valor máximo del histograma (el pico más alto)
        if valor_maximo == 0: # Si el valor máximo es 0, devuelve la imagen vacía, ya que no hay niveles de intensidad
            return imagen_histograma

        for indice in range(256): # Itera sobre los 256 niveles de intensidad del histograma
            x = int((indice * ancho) / 256) # Calcula la posición X de la barra del histograma
            # Normaliza la altura del histograma según el pico más alto
            altura_barra = int((histograma[indice] / valor_maximo) * (alto - 2))
            if altura_barra > 0:
                cv2.line(imagen_histograma, # Imagen en la que se dibuja el histograma
                (x, alto - 1), # Punto inicial de la línea (inferior)
                (x, alto - 1 - altura_barra), # Punto final de la línea (superior)
                (0, 0, 255), # Color de la línea (rojo)
                2) # Grosor de la línea

        return imagen_histograma

    def cargar_imagen(self):
        """Carga una imagen estática desde el disco."""
        nombre_archivo, _ = QFileDialog.getOpenFileName(
            self,
            "Load Image",
            "",
            "Images (*.png *.jpg *.jpeg *.bmp *.tiff *.tif);;All Files (*)",
        )

        if not nombre_archivo:
            return

        imagen_cargada = cv2.imread(nombre_archivo)
        if imagen_cargada is None:
            print("Error al cargar la imagen")
            return

        self.imagen_color = cv2.resize(imagen_cargada, (ANCHO, ALTO))
        self.usando_imagen_cargada = True
        self.interfaz.captureButton.setChecked(False)
        self.cambiar_boton_captura(False)
        print(f"Imagen cargada: {os.path.basename(nombre_archivo)}")

    def guardar_imagen(self):
        """Guarda la imagen destino resultante en el disco."""
        nombre_archivo, _ = QFileDialog.getSaveFileName(
            self,
            "Save Image",
            "",
            "PNG (*.png);;JPEG (*.jpg);;BMP (*.bmp);;All Files (*)",
        )

        if not nombre_archivo:
            return

        # Si el usuario no escribe la extensión, le añadimos .png por defecto
        if not nombre_archivo.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
            nombre_archivo += ".png"

        imagen_a_guardar = self.imagen_color_destino if self.procesar_en_color else self.imagen_gris_destino
        exito = cv2.imwrite(nombre_archivo, imagen_a_guardar)
        if exito:
            print(f"Imagen guardada: {os.path.basename(nombre_archivo)}")
        else:
            print("Error al guardar la imagen")

    def configurar_transformacion_pixel(self):
        """Abre el diálogo para configurar la curva LUT."""
        try:
            dialogo = self.cargar_archivo_ui("pixelTForm.ui")
        except Exception as exc:
            QMessageBox.warning(self, "Error", f"No se pudo abrir pixelTForm.ui\n{exc}")
            return

        tabla = dialogo.grayTransform # TableWidget donde se muestran los puntos de control de la LUT. grayTransform es el nombre del TableWidget
        boton_aceptar = dialogo.okButton # Botón para aceptar los cambios en la LUT. okButton es el nombre del botón

        # Carga los valores actuales en la tabla
        for fila in range(4):
            tabla.setItem(
                fila,  # Índice de la fila (0 a 3)
                0,     # Índice de la columna (0 para la coordenada original R)
                QTableWidgetItem(str(self.puntos_pixel_r[fila]))  # Elemento de celda con el valor R convertido a texto
            )
            tabla.setItem(
                fila,  # Índice de la fila (0 a 3)
                1,     # Índice de la columna (1 para la coordenada transformada S)
                QTableWidgetItem(str(self.puntos_pixel_s[fila]))  # Elemento de celda con el valor S convertido a texto
            )

        def al_pulsar_aceptar():
            valido, valores_r, valores_s, mensaje_error = self.leer_tabla_pixel(tabla)
            if not valido:
                QMessageBox.warning(dialogo, "Datos no válidos", mensaje_error)
                return

            self.puntos_pixel_r = valores_r
            self.puntos_pixel_s = valores_s
            self.lut_pixel = self.construir_lut(self.puntos_pixel_r, self.puntos_pixel_s)
            dialogo.accept()

        boton_aceptar.clicked.connect(al_pulsar_aceptar)

    def leer_tabla_pixel(self, tabla):
        """Lee y valida los valores introducidos para la LUT."""
        valores_r = []
        valores_s = []

        for fila in range(4):
            celda_r = tabla.item(fila, 0)
            celda_s = tabla.item(fila, 1)

            valor_r = int(celda_r.text())
            valor_s = int(celda_s.text())

            valores_r.append(valor_r)
            valores_s.append(valor_s)

        return True, valores_r, valores_s, ""

    def construir_lut(self, valores_r, valores_s):
        """Interpola los puntos para construir la curva LUT de 256 niveles."""
        # Hace la interpolación lineal
        lut = np.interp(np.arange(256), valores_r, valores_s)
        return lut.astype(np.uint8)

    def configurar_kernel_lineal(self):
        """Abre el diálogo para configurar el kernel 3x3 del filtro lineal."""
        try:
            dialogo = self.cargar_archivo_ui("lFilterForm.ui")
        except Exception as exc:
            QMessageBox.warning(self, "Error", f"No se pudo abrir lFilterForm.ui\n{exc}")
            return

        tabla = dialogo.kernelTable
        control_espin_añadido = dialogo.addedVBox
        boton_aceptar = dialogo.okButton

        for fila in range(3):
            for columna in range(3):
                tabla.setItem(fila, columna, QTableWidgetItem(str(float(self.kernel_lineal[fila, columna]))))
        control_espin_añadido.setValue(int(self.valor_añadido_lineal))

        def al_pulsar_aceptar():
            valido, kernel, mensaje_error = self.leer_tabla_kernel_lineal(tabla)
            if not valido:
                QMessageBox.warning(dialogo, "Datos no válidos", mensaje_error)
                return

            self.kernel_lineal = kernel
            self.valor_añadido_lineal = int(control_espin_añadido.value())
            dialogo.accept()

        boton_aceptar.clicked.connect(al_pulsar_aceptar)

    def leer_tabla_kernel_lineal(self, tabla):
        """Lee y valida los coeficientes numéricos del kernel."""
        valores = np.zeros((3, 3))

        for fila in range(3):
            for columna in range(3):
                celda = tabla.item(fila, columna)
                texto = celda.text()
                valores[fila, columna] = float(texto)

        return True, valores, ""

    def configurar_orden_operaciones(self):
        """Abre el diálogo para ordenar y elegir varias operaciones a la vez."""
        try:
            dialogo = self.cargar_archivo_ui("operOrderForm.ui")
        except Exception as exc:
            QMessageBox.warning(self, "Error", f"No se pudo abrir operOrderForm.ui\n{exc}")
            return

        # Obtiene los combos y checks del diálogo
        combos = [
            dialogo.operationComboBox1,
            dialogo.operationComboBox2,
            dialogo.operationComboBox3,
            dialogo.operationComboBox4,
        ]
        checks = [
            dialogo.firstOperCheckBox,
            dialogo.secondOperCheckBox,
            dialogo.thirdOperCheckBox,
            dialogo.fourthOperCheckBox,
        ]
        boton_aceptar = dialogo.okButton

        # Carga la configuración guardada
        for idx in range(4):
            if idx < len(self.orden_operaciones): # Si el índice está dentro de la longitud de la lista de operaciones
                checks[idx].setChecked(True) # Activa el check si la operación está en la lista
                combos[idx].setCurrentText(self.orden_operaciones[idx]) # Establece el combo con la operación correspondiente
            else:
                checks[idx].setChecked(False) # Desactiva el check si la operación no está en la lista

        def refrescar_habilitados():
            dialogo.operationComboBox1.setEnabled(dialogo.firstOperCheckBox.isChecked())
            dialogo.operationComboBox2.setEnabled(dialogo.secondOperCheckBox.isChecked())
            dialogo.operationComboBox3.setEnabled(dialogo.thirdOperCheckBox.isChecked())
            dialogo.operationComboBox4.setEnabled(dialogo.fourthOperCheckBox.isChecked())

        dialogo.firstOperCheckBox.toggled.connect(refrescar_habilitados)
        dialogo.secondOperCheckBox.toggled.connect(refrescar_habilitados)
        dialogo.thirdOperCheckBox.toggled.connect(refrescar_habilitados)
        dialogo.fourthOperCheckBox.toggled.connect(refrescar_habilitados)
        refrescar_habilitados()

        def al_pulsar_aceptar():
            seleccionadas = []
            if dialogo.firstOperCheckBox.isChecked():
                seleccionadas.append(dialogo.operationComboBox1.currentText())
            if dialogo.secondOperCheckBox.isChecked():
                seleccionadas.append(dialogo.operationComboBox2.currentText())
            if dialogo.thirdOperCheckBox.isChecked():
                seleccionadas.append(dialogo.operationComboBox3.currentText())
            if dialogo.fourthOperCheckBox.isChecked():
                seleccionadas.append(dialogo.operationComboBox4.currentText())

            self.orden_operaciones = seleccionadas
            dialogo.accept()

        boton_aceptar.clicked.connect(al_pulsar_aceptar)

    def paintEvent(self, event):
        """Dibuja en pantalla los frames y los histogramas acumulados."""
        painter = QPainter(self)
        for img, elemento_ui in self.imagenes_a_mostrar:
            geom_origen = elemento_ui.geometry()
            if len(img.shape) == 3 and img.shape[2] == 3:
                imagen = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            else:
                imagen = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            imagen = cv2.resize(imagen, ((geom_origen.width() // 4) * 4, geom_origen.height()))
            imagen = QImage(imagen, (geom_origen.width() // 4) * 4, geom_origen.height(), QImage.Format_RGB888)
            painter.drawImage(geom_origen.x(), geom_origen.y(), imagen)
        painter.end()

    def cambiar_boton_captura(self, activo):
        if activo:
            self.interfaz.captureButton.setText("Stop Capture")
            if self.camara_disponible:
                self.usando_imagen_cargada = False
            else:
                print("No hay cámara disponible")
        else:
            self.interfaz.captureButton.setText("Start Capture")

    def closeEvent(self, event):
        if self.capturador is not None and self.capturador.isOpened():
            self.capturador.release()
        super().closeEvent(event)


if __name__ == "__main__":
    app = QApplication(sys.argv)

    window = VentanaPrincipal()
    window.show()

    sys.exit(app.exec())
