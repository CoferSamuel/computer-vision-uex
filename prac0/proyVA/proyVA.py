from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMainWindow
from PySide6.QtUiTools import QUiLoader
from PySide6.QtCore import QFile, QTimer
from PySide6.QtGui import QPainter, QImage
import cv2
import numpy as np
import sys
import os
import copy

WIDTH = 640
HEIGHT = 480

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()

        # Cargar el archivo UI
        ui_path = os.path.join(os.path.dirname(__file__),"mainwindow.ui")
        ui_file = QFile(ui_path)
        ui_file.open(QFile.ReadOnly)

        loader = QUiLoader()
        self.ui = loader.load(ui_file, self)
        ui_file.close()

        self.capturer = cv2.VideoCapture(0)
        self.colorImage = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.destColorImage = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        self.grayImage = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)
        self.destGrayImage = np.zeros((HEIGHT, WIDTH), dtype=np.uint8)

        self.imagesToShow = []

        self.ui.captureButton.clicked.connect(self.changeCaptureButton)  
        self.ui.colorButton.clicked.connect(self.changeColorButton)  

        self.timer = QTimer()
        self.timer.setInterval(33)
        self.timer.timeout.connect(self.compute)
        self.timer.start()

        self.ui.show()
        self.resize(self.ui.geometry().width(), self.ui.geometry().height())

    def compute(self):
        ret, image = self.capturer.read()
        if ret and self.ui.captureButton.isChecked():
            self.colorImage = cv2.resize(image, (WIDTH, HEIGHT))
            self.grayImage = cv2.cvtColor(self.colorImage, cv2.COLOR_BGR2GRAY)
            self.destColorImage = copy.deepcopy(self.colorImage)
            self.destGrayImage = copy.deepcopy(self.grayImage)

        
        self.imagesToShow = []
        if self.ui.colorButton.isChecked():
            self.imagesToShow.append((self.colorImage, self.ui.imageFrameS))
            self.imagesToShow.append((self.destColorImage, self.ui.imageFrameD))
        else:
            self.imagesToShow.append((self.grayImage, self.ui.imageFrameS))
            self.imagesToShow.append((self.destGrayImage, self.ui.imageFrameD))

        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        for img, uiElem in self.imagesToShow:
            pSrcImage = uiElem.geometry()
            if len(img.shape)==3 and img.shape[2]==3:
                image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            else:
                image = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
            image = cv2.resize(image, ((pSrcImage.width()//4)*4, pSrcImage.height()))
            image = QImage(image, (pSrcImage.width()//4)*4, pSrcImage.height(), QImage.Format_RGB888)
            painter.drawImage(pSrcImage.x(), pSrcImage.y(), image)
        painter.end()


    def changeCaptureButton(self, active):
        if active:
            self.ui.captureButton.setText('Stop Capture')
        else:
            self.ui.captureButton.setText('Start Capture')

    def changeColorButton(self, active):
        if active:
            self.ui.colorButton.setText('Gray Image')
        else:
            self.ui.colorButton.setText('Color Image')
        

if __name__ == "__main__":
    QApplication.setAttribute(Qt.AA_ShareOpenGLContexts)

    app = QApplication(sys.argv)

    # Crear y mostrar la ventana principal
    window = MainWindow()
    window.setWindowTitle('Proyecto de Visión Artificial')
    window.show()  

    sys.exit(app.exec())
