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


class VentanaPrincipal(QMainWindow):
    """Clase de la ventana principal de la aplicación."""

    def __init__(self):
        super().__init__()

        self.dir_base = os.path.dirname(__file__)

        # Carga la interfaz diseñada en Qt Creator
        self.interfaz = self.cargar_archivo_ui("mainwindow.ui")
        self.setCentralWidget(self.interfaz.centralwidget)

        # Configuración de la webcam
        self.capturador = cv2.VideoCapture(0)
        self.camara_disponible = self.capturador.isOpened()
        self.usando_imagen_cargada = False

        # Buffers de imagen de entrada y de salida
        self.procesar_en_color = False
        self.imagen_color = np.zeros((ALTO, ANCHO, 3), dtype=np.uint8)
        self.imagen_gris = np.zeros((ALTO, ANCHO), dtype=np.uint8)
        self.imagen_gris_destino = np.zeros((ALTO, ANCHO), dtype=np.uint8)
        self.imagen_color_destino = np.zeros((ALTO, ANCHO, 3), dtype=np.uint8)
        self.imagenes_a_mostrar = []


        # Variables para histogramas y renderizado
        self.histograma_origen = None
        self.histograma_destino = None

        # Parámetros iniciales de ajuste BGR
        self.factor_b = 1.0
        self.factor_g = 1.0
        self.factor_r = 1.0

        # Conecta los botones de control básicos
        self.configurar_botones()

        self.configurar_temporizador()

        if self.camara_disponible:
            print("Cámara conectada correctamente")
        else:
            self.interfaz.captureButton.setEnabled(False)
            print("No se pudo abrir la cámara. Usa 'Load Image' para cargar imágenes.")

    def cargar_archivo_ui(self, nombre_archivo):
        """Carga un archivo .ui."""
        ruta_ui = os.path.join(self.dir_base, nombre_archivo)
        archivo_ui = QFile(ruta_ui)
        archivo_ui.open(QFile.ReadOnly)

        cargador = QUiLoader()
        componente = cargador.load(archivo_ui, self)
        archivo_ui.close()

        return componente

    def configurar_botones(self):
        """Conecta los botones de captura, carga y guardado."""
        self.interfaz.captureButton.clicked.connect(self.cambiar_boton_captura)
        self.interfaz.loadImageButton.clicked.connect(self.cargar_imagen)
        self.interfaz.saveImageButton.clicked.connect(self.guardar_imagen)

        self.interfaz.colorButton.clicked.connect(self.cambiar_boton_color)

        # Conecta el botón de ajuste BGR
        self.interfaz.adjustBGRButton.clicked.connect(self.configurar_ajuste_bgr)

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

    def procesar_imagen(self):
        """Función principal que procesa la imagen actual."""
        # Captura un frame si la cámara está activa y no hay imagen cargada de disco
        if self.camara_disponible and not self.usando_imagen_cargada and self.interfaz.captureButton.isChecked():
            ret, frame = self.capturador.read()
            if ret:
                self.imagen_color = cv2.resize(frame, (ANCHO, ALTO))

        self.imagen_gris = cv2.cvtColor(self.imagen_color, cv2.COLOR_BGR2GRAY)

        if self.procesar_en_color:
            # Procesado en color: aplicamos el ajuste BGR
            b, g, r = cv2.split(self.imagen_color)
            b = cv2.convertScaleAbs(b, alpha=self.factor_b)
            g = cv2.convertScaleAbs(g, alpha=self.factor_g)
            r = cv2.convertScaleAbs(r, alpha=self.factor_r)
            self.imagen_color_destino = cv2.merge([b, g, r])

            # Histogramas del canal V para imágenes a color
            hsv_origen = cv2.cvtColor(self.imagen_color, cv2.COLOR_BGR2HSV)
            _, _, v_origen = cv2.split(hsv_origen)
            hsv_destino = cv2.cvtColor(self.imagen_color_destino, cv2.COLOR_BGR2HSV)
            _, _, v_destino = cv2.split(hsv_destino)

            self.histograma_origen = self.calcular_histograma(v_origen)
            self.histograma_destino = self.calcular_histograma(v_destino)

            geom_origen = self.interfaz.histogramLabelS.geometry()
            geom_destino = self.interfaz.histogramLabelD.geometry()
            img_hist_origen = self.dibujar_histograma(self.histograma_origen, geom_origen.width(), geom_origen.height())
            img_hist_destino = self.dibujar_histograma(self.histograma_destino, geom_destino.width(), geom_destino.height())

            self.imagenes_a_mostrar = [
                (self.imagen_color, self.interfaz.imageFrameS),
                (self.imagen_color_destino, self.interfaz.imageFrameD),
                (img_hist_origen, self.interfaz.histogramLabelS),
                (img_hist_destino, self.interfaz.histogramLabelD),
            ]
        else:
            # En escala de grises simplemente copiamos la imagen
            self.imagen_gris_destino = self.imagen_gris.copy()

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

    def calcular_histograma(self, imagen_gris):
        """Calcula el histograma de un canal."""
        histograma = cv2.calcHist([imagen_gris], [0], None, [256], [0, 256])
        return histograma.flatten()

    def dibujar_histograma(self, histograma, ancho, alto):
        """Dibuja el histograma en una imagen RGB."""
        imagen_histograma = np.zeros((alto, ancho, 3), dtype=np.uint8)
        valor_maximo = np.max(histograma)
        if valor_maximo == 0:
            return imagen_histograma

        for indice in range(256):
            x = int((indice * ancho) / 256)
            # Normaliza la altura del histograma según el pico más alto
            altura_barra = int((histograma[indice] / valor_maximo) * (alto - 2))
            if altura_barra > 0:
                cv2.line(imagen_histograma, (x, alto - 1), (x, alto - 1 - altura_barra), (0, 0, 255), 2)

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

    def configurar_ajuste_bgr(self):
        """Abre el diálogo para ajustar el peso de los canales B, G y R."""
        try:
            dialogo = self.cargar_archivo_ui("adjustBgrForm.ui")
        except Exception as exc:
            QMessageBox.warning(self, "Error", f"No se pudo abrir adjustBgrForm.ui\n{exc}")
            return

        # Establecer los valores actuales
        dialogo.sliderB.setValue(int(self.factor_b * 100))
        dialogo.sliderG.setValue(int(self.factor_g * 100))
        dialogo.sliderR.setValue(int(self.factor_r * 100))

        if dialogo.exec() == QDialog.Accepted:
            self.factor_b = dialogo.sliderB.value() / 100.0
            self.factor_g = dialogo.sliderG.value() / 100.0
            self.factor_r = dialogo.sliderR.value() / 100.0
            print(f"Factores BGR actualizados: B={self.factor_b}, G={self.factor_g}, R={self.factor_r}")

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
