#!/bin/bash
# Script para ejecutar proyVA con el entorno correcto

# Deshabilitar el sitio de usuario para evitar conflictos de versiones Qt
export PYTHONNOUSERSITE=1

# Deshabilitar integración OpenGL para evitar warnings
export QT_XCB_GL_INTEGRATION=none
export QT_LOGGING_RULES="qt.qpa.xcb.glintegration=false"

# Ejecutar la aplicación con el entorno conda va
/home/cofer/anaconda3/envs/va/bin/python src/proyVA.py 2>&1 | grep -v "QXcbIntegration: Cannot create platform OpenGL context"
