# 📡 Gemelo Digital de Gabinete de Telecomunicaciones (ML + Ciberseguridad)

Simulación ciberfísica de un gabinete *outdoor* de telecomunicaciones desarrollada en Python, diseñada para predecir estados críticos mediante Machine Learning e implementar controles de ciberseguridad a nivel de telemetría.

## 🎯 Descripción del Proyecto
El sistema modela **8 sensores con ruido** (temperatura, humedad, voltaje, corriente, estado de puerta, etc.), **3 actuadores** (ventilador, aire acondicionado y alarma) con reglas de control automático y **4 tipos de fallas inyectadas** a lo largo de **120 días simulados** (34.560 registros).

### 🧠 Inteligencia Artificial y Predicción
* **Modelo:** Random Forest Classifier (`scikit-learn`).
* **Objetivo:** Predecir con **60 minutos de anticipación** si el gabinete entrará en estado crítico.
* **Resultados en prueba:** 
  * **Recall:** 86,8 % (frente al 51,7 % de una alarma tradicional por umbral fijo).
  * **F2-Score:** 0,743.
  * Análisis de *trade-off* entre detección temprana y falsas alarmas.

### 🔒 Capa de Ciberseguridad
* **Confidencialidad e Integridad:** Cifrado **AES-256-GCM**, hashing **SHA-256** y códigos **HMAC**.
* **Autenticación y Control:** Derivación de claves con **PBKDF2** y control de acceso basado en roles (RBAC).
* **No Repudio:** Bitácora de eventos firmada digitalmente con **Ed25519**.
* **Resiliencia:** Sensores redundantes con votación por mediana y modo seguro (logrando un **96 % de detección** frente a inyección de datos falsos, comparado con 0 % usando un solo sensor).
* **Pruebas:** 14 pruebas automatizadas de sistema y 16 pruebas de seguridad (incluyendo *fuzzing*).

## 🛠️ Tecnologías Utilizadas
* **Lenguaje:** Python 3
* **Ciencia de Datos y ML:** `pandas`, `NumPy`, `scikit-learn`, `matplotlib`
* **Ciberseguridad:** `cryptography` (AES-GCM, HMAC, Ed25519, PBKDF2)
* **Entorno:** Google Colab

## 🚀 Cómo ejecutar el proyecto
1. Clona este repositorio:
   ```bash
   git clone https://github.com/MauriRap1/gemelo-digital-telecom-ml.git
   ```
2. Instala las dependencias:
   ```bash
   pip install -r requirements.txt
   ```
3. Ejecuta el cuaderno principal o script de simulación en la carpeta correspondiente.
