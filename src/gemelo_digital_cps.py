# -*- coding: utf-8 -*-
"""
GEMELO DIGITAL DE UN GABINETE DE TELECOMUNICACIONES / REDES (CPS)
Asignatura: Sistemas Ciberfísicos - INACAP

Escenario:
    Gabinete (shelter) outdoor con equipos de red (switch/router/OLT), alimentado por
    red eléctrica con respaldo de baterías (UPS 48 V). Un gemelo digital simula el
    comportamiento físico del gabinete, los sensores, los actuadores y las reglas de
    control. Con los datos generados, un modelo Random Forest predice si el gabinete
    entrará en estado CRÍTICO en la próxima hora.

Estructura (cada bloque "# %%" es una celda en Google Colab):
    1. Parámetros y clase del gemelo digital (sensores, actuadores, reglas, fallas)
    2. Simulación y almacenamiento de datos
    3. Gráficos de las variables del sistema
    4. Preparación de datos para Machine Learning
    5. Entrenamiento del modelo (Random Forest)
    6. Evaluación: matriz de confusión, Accuracy, Precision, Recall, F2-Score
    7. Aporte del modelo al CPS (comparación contra la alarma por reglas)
    8. Pruebas automáticas del gemelo digital y del modelo
    9. Ciberseguridad: AES-GCM, SHA-256/HMAC, canal seguro, autenticación y roles, firmas y
       bitácora de auditoría, disponibilidad (sensores redundantes, modo seguro, respaldo),
       ofuscación de código, fuzzing y pruebas de seguridad (S1-S16)
"""

# %% [1] Librerías
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (confusion_matrix, accuracy_score, precision_score,
                             recall_score, fbeta_score)

SEED = 42
rng = np.random.default_rng(SEED)

# %% [2] Parámetros generales
DT_MIN = 5                       # cada paso de simulación = 5 minutos
STEPS_DIA = 24 * 60 // DT_MIN    # 288 pasos por día
DIAS = 120                       # días simulados
HORIZONTE = 12                   # predecir falla en los próximos 12 pasos = 60 min

T_CRITICA = 38.0                 # °C: sobre esto los equipos de red se apagan/dañan
V_BAT_CRITICA = 46.0             # V: bajo esto el respaldo se agota (UPS 48 V)

# Reglas de funcionamiento del controlador (umbrales)
T_FAN_INICIO = 27.0              # el ventilador parte sobre esta temperatura
T_AC_ON, T_AC_OFF = 32.0, 29.0   # histéresis del aire acondicionado
T_ALARMA = 35.0                  # alarma por temperatura alta
V_BAT_ALARMA = 48.0              # alarma por batería baja

# Tipos de falla que el gemelo puede inyectar
FALLAS = ["degradacion_ventilador", "falla_aire_acond", "corte_electrico", "sobrecarga_trafico"]


# %% [3] Clase del gemelo digital
class GabineteTelecomDigitalTwin:
    """Gemelo digital: modela la física del gabinete, sensores, actuadores y reglas."""

    def __init__(self, rng):
        self.rng = rng
        # --- Estado físico real (variables ocultas, no se miden directamente) ---
        self.T = 27.0              # temperatura interna real (°C)
        self.v_bat = 54.0          # voltaje de batería (V)
        self.puerta_left = 0       # pasos restantes con puerta abierta
        # --- Estado de actuadores ---
        self.fan_pct = 0.0         # ventilador 0-100 %
        self.ac_on = False         # aire acondicionado
        self.alarma = False        # alarma
        # --- Fallas ---
        self.falla = "ninguna"
        self.falla_dur = 0
        self.falla_left = 0
        # --- Última medición (el controlador decide con lo que "ve") ---
        self.T_med = 27.0
        self.v_bat_med = 54.0

    # ---------- Fallas ----------
    def _actualizar_falla(self):
        if self.falla_left > 0:
            self.falla_left -= 1
            if self.falla_left == 0:
                self.falla = "ninguna"
        elif self.rng.random() < 0.0050:      # probabilidad de que parta una falla
            self.falla = self.rng.choice(FALLAS)
            self.falla_dur = int(self.rng.integers(24, 72))   # 2 a 6 horas
            self.falla_left = self.falla_dur

    # ---------- Paso de simulación ----------
    def step(self, k, T_amb_extra_dia):
        hora = (k * DT_MIN / 60) % 24

        # Ambiente exterior y carga de red (tráfico) con ciclo diario
        T_amb = 22 + 8 * np.sin(2 * np.pi * (hora - 9) / 24) + T_amb_extra_dia + self.rng.normal(0, 0.8)
        carga = 50 + 22 * np.sin(2 * np.pi * (hora - 15) / 24) + self.rng.normal(0, 4)

        # Efecto de la falla activa
        self._actualizar_falla()
        fan_eff, ac_eff, red_ok = 1.0, 1.0, True
        if self.falla == "degradacion_ventilador":
            progreso = 1 - self.falla_left / self.falla_dur
            fan_eff = 1 - 0.8 * min(1.0, progreso * 2)       # cae hasta 20 % de eficiencia
            ac_eff = fan_eff                                  # el ventilador del condensador también se degrada
        elif self.falla == "falla_aire_acond":
            ac_eff = 0.0
        elif self.falla == "corte_electrico":
            red_ok = False
        elif self.falla == "sobrecarga_trafico":
            carga = self.rng.uniform(88, 100)
        carga = float(np.clip(carga, 5, 100))

        # ---------- REGLAS DE CONTROL (usan la medición anterior) ----------
        self.fan_pct = float(np.clip((self.T_med - T_FAN_INICIO) * 12, 0, 100))
        if red_ok:
            if self.T_med >= T_AC_ON:
                self.ac_on = True
            elif self.T_med <= T_AC_OFF:
                self.ac_on = False
        else:
            self.ac_on = False            # sin red, el aire no funciona (solo UPS para equipos)
        self.alarma = (self.T_med >= T_ALARMA) or (self.v_bat_med < V_BAT_ALARMA)

        # ---------- FÍSICA ----------
        calor = 0.033 * carga                                    # calor de los equipos
        k_perdida = 0.06 + 0.10 * (self.fan_pct / 100) * fan_eff # intercambio con el exterior
        enfriamiento_ac = 0.0
        if self.ac_on and self.T > 24:
            enfriamiento_ac = ac_eff * min(2.8, 0.6 * (self.T - 24))

        # Evento aleatorio: puerta abierta (falsa alarma típica)
        if self.puerta_left == 0 and self.rng.random() < 0.004:
            self.puerta_left = 2
        puerta = self.puerta_left > 0
        if puerta:
            self.puerta_left -= 1

        self.T += k_perdida * (T_amb - self.T) + calor - enfriamiento_ac + self.rng.normal(0, 0.15)
        if puerta:
            self.T += 1.5

        # Batería: se carga con red, se descarga en corte
        if red_ok:
            self.v_bat = min(54.0, self.v_bat + 0.5) + self.rng.normal(0, 0.03)
        else:
            self.v_bat -= 0.006 * carga + 0.02 * self.fan_pct / 100
            self.v_bat = max(self.v_bat, 40.0)       # corte por bajo voltaje de la batería

        # ---------- SENSORES (con ruido) ----------
        T_med = self.T + self.rng.normal(0, 0.4)
        humedad = np.clip(55 - 0.9 * (self.T - 28) + (10 if puerta else 0) + self.rng.normal(0, 3), 10, 95)
        corriente = (6 + 0.07 * carga + 3 * self.fan_pct / 100
                     + (14 if (self.ac_on and ac_eff > 0) else (3 if self.ac_on else 0))
                     + self.rng.normal(0, 0.3))
        if self.fan_pct > 0:
            vibracion = 1.0 + 2.0 * self.fan_pct / 100 + 6 * (1 - fan_eff) + self.rng.normal(0, 0.25)
        else:
            vibracion = 0.3 + self.rng.normal(0, 0.1)
        v_med = self.v_bat + self.rng.normal(0, 0.08)
        v_red = (220 + self.rng.normal(0, 2)) if red_ok else abs(self.rng.normal(0, 2))

        self.T_med, self.v_bat_med = T_med, v_med

        critico = (self.T >= T_CRITICA) or (self.v_bat < V_BAT_CRITICA)
        return {
            "paso": k, "hora": hora,
            # Sensores
            "temp_ext": T_amb, "carga_red": carga, "temp_int": T_med, "humedad": humedad,
            "corriente": corriente, "vibracion": vibracion, "v_bateria": v_med, "v_red": v_red,
            # Actuadores
            "ventilador_pct": self.fan_pct, "aire_acond": int(self.ac_on), "alarma": int(self.alarma),
            # Variables ocultas (solo para análisis, NO se usan como entrada del modelo)
            "falla_real": self.falla, "critico": int(critico),
        }


# %% [4] Simulación y almacenamiento de datos
def simular(dias=DIAS):
    twin = GabineteTelecomDigitalTwin(rng)
    # Días de ola de calor (+4 °C sobre la temperatura exterior)
    extra_dia = np.where(rng.random(dias) < 0.08, 4.0, 0.0)
    filas = [twin.step(k, extra_dia[k // STEPS_DIA]) for k in range(dias * STEPS_DIA)]
    return pd.DataFrame(filas)

df = simular()
df.to_csv("datos_gemelo_digital.csv", index=False)
print(f"Datos generados: {len(df)} registros ({DIAS} días, 1 registro cada {DT_MIN} min)")
print(df.head())
print("\nPasos en estado crítico:", int(df['critico'].sum()), f"({df['critico'].mean()*100:.1f} %)")
print("\nDistribución de fallas (en pasos):")
print(df["falla_real"].value_counts())


# %% [5] Gráficos de las variables del sistema (una semana)
sem = df.iloc[7 * STEPS_DIA: 14 * STEPS_DIA]
x = np.arange(len(sem)) * DT_MIN / 60 / 24

with plt.rc_context({"font.size": 14}):
    fig, ax = plt.subplots(3, 1, figsize=(12, 6.4), sharex=True)
    ax[0].plot(x, sem["temp_ext"], color="#9aa5b1", label="Temp. exterior", lw=1.2)
    ax[0].plot(x, sem["temp_int"], color="#d1495b", label="Temp. interna", lw=1.3)
    ax[0].axhline(T_CRITICA, color="black", ls="--", lw=1.2, label=f"Crítica {T_CRITICA:.0f} °C")
    ax[0].set_ylabel("°C"); ax[0].set_ylim(10, 52); ax[0].legend(loc="upper right", ncol=3, fontsize=11)
    ax[0].set_title("Gemelo digital del gabinete: una semana simulada")

    ax[1].plot(x, sem["v_bateria"], color="#7b2cbf", lw=1.5, label="Batería (V)")
    ax[1].axhline(V_BAT_CRITICA, color="black", ls="--", lw=1.2, label=f"Crítico {V_BAT_CRITICA:.0f} V")
    ax[1].set_ylabel("V"); ax[1].legend(loc="lower right", fontsize=11)

    ax[2].plot(x, sem["ventilador_pct"], color="#2e86ab", lw=1, label="Ventilador (%)")
    ax[2].fill_between(x, 0, sem["aire_acond"] * 100, color="#6a994e", alpha=0.35, label="Aire acond. ON")
    ax[2].fill_between(x, 0, sem["alarma"] * 100, color="#d1495b", alpha=0.5, label="Alarma")
    ax[2].set_ylim(0, 140); ax[2].legend(loc="upper right", fontsize=11, ncol=3); ax[2].set_ylabel("Actuadores"); ax[2].set_xlabel("Día")
    plt.tight_layout(); plt.savefig("fig1_variables_sistema.png", dpi=150); plt.show()

# Gráfico: carga de red y corriente (una semana)
fig, ax = plt.subplots(figsize=(12, 3.5))
ax.plot(x, sem["carga_red"], color="#2e86ab", lw=1, label="Carga de red (%)")
ax.plot(x, sem["corriente"], color="#6a994e", lw=1, label="Corriente (A)")
ax.set_xlabel("Día"); ax.legend(loc="upper right"); ax.set_title("Carga de red y corriente consumida")
plt.tight_layout(); plt.savefig("fig1b_carga_corriente.png", dpi=150); plt.show()


# %% [6] Preparación de datos para Machine Learning
d = df.copy()

# Variables derivadas (tendencias): el modelo "ve" cómo viene cambiando el sistema
d["dtemp_15min"] = d["temp_int"].diff(3)
d["temp_media_30min"] = d["temp_int"].rolling(6).mean()
d["vib_media_30min"] = d["vibracion"].rolling(6).mean()
d["dbat_30min"] = d["v_bateria"].diff(6)
d["ventilador_media_30min"] = d["ventilador_pct"].rolling(6).mean()
# Vibración en exceso respecto a la esperada para esa velocidad de ventilador (señal de desgaste)
d["vib_exceso"] = np.where(d["ventilador_pct"] > 0, d["vibracion"] - (1.0 + 2.0 * d["ventilador_pct"] / 100), 0.0)
d["vib_exceso_media_30min"] = d["vib_exceso"].rolling(6).mean()

# Etiqueta: 1 si el gabinete estará en estado CRÍTICO en alguno de los próximos 60 min
futuro = pd.concat([d["critico"].shift(-i) for i in range(1, HORIZONTE + 1)], axis=1)
d["y"] = (futuro.max(axis=1) > 0).astype(float)
d.loc[futuro.isna().any(axis=1), "y"] = np.nan

# Se descartan: filas sin historial, filas del final, y filas que YA están en estado crítico
d = d.dropna()
d = d[d["critico"] == 0].reset_index(drop=True)
d["y"] = d["y"].astype(int)

FEATURES = ["temp_int", "temp_ext", "humedad", "corriente", "vibracion", "v_bateria", "v_red",
            "carga_red", "ventilador_pct", "aire_acond",
            "dtemp_15min", "temp_media_30min", "vib_media_30min", "dbat_30min", "ventilador_media_30min",
            "vib_exceso_media_30min"]

print(f"\nDataset ML: {len(d)} filas | Positivos (riesgo): {d['y'].sum()} ({d['y'].mean()*100:.1f} %)")

# División cronológica (no aleatoria): 75 % primeros días para entrenar, 25 % final para probar
corte = int(len(d) * 0.75)
train, test = d.iloc[:corte], d.iloc[corte:]
X_train, y_train = train[FEATURES], train["y"]
X_test, y_test = test[FEATURES], test["y"]
print(f"Entrenamiento: {len(train)} filas ({y_train.mean()*100:.1f} % riesgo) | "
      f"Prueba: {len(test)} filas ({y_test.mean()*100:.1f} % riesgo)")


# %% [7] Entrenamiento: Random Forest
def crear_modelo():
    return RandomForestClassifier(
        n_estimators=300, max_depth=10, min_samples_leaf=5,
        class_weight="balanced",      # compensa que las fallas son pocas
        random_state=SEED, n_jobs=-1,
    )

# Umbral de decisión: como importa más el Recall (F2), se elige el umbral que maximiza F2
# en un bloque de VALIDACIÓN (último 25 % cronológico del entrenamiento), sin mirar la prueba
corte_val = int(len(train) * 0.75)
m_val = crear_modelo().fit(X_train.iloc[:corte_val], y_train.iloc[:corte_val])
p_val = m_val.predict_proba(X_train.iloc[corte_val:])[:, 1]
umbrales = np.arange(0.10, 0.91, 0.05)
f2_por_umbral = [fbeta_score(y_train.iloc[corte_val:], (p_val >= u).astype(int), beta=2, zero_division=0)
                 for u in umbrales]
UMBRAL = float(umbrales[int(np.argmax(f2_por_umbral))])
print(f"\nUmbral elegido (máx. F2 en validación): {UMBRAL:.2f}")

# Modelo final: se entrena con todo el conjunto de entrenamiento
modelo = crear_modelo().fit(X_train, y_train)


# %% [8] Evaluación del modelo
p_test = modelo.predict_proba(X_test)[:, 1]
y_pred = (p_test >= UMBRAL).astype(int)

tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred, zero_division=0)
rec = recall_score(y_test, y_pred, zero_division=0)
f2 = fbeta_score(y_test, y_pred, beta=2, zero_division=0)

print("\n========== MATRIZ DE CONFUSIÓN (conjunto de prueba) ==========")
print(f"Verdaderos Positivos (TP): {tp}")
print(f"Verdaderos Negativos (TN): {tn}")
print(f"Falsos Positivos (FP):     {fp}")
print(f"Falsos Negativos (FN):     {fn}")
print("\n========== MÉTRICAS ==========")
print(f"Accuracy : {acc:.3f}")
print(f"Precision: {prec:.3f}")
print(f"Recall   : {rec:.3f}")
print(f"F2-Score : {f2:.3f}")

# Gráfico: matriz de confusión
fig, ax = plt.subplots(figsize=(5.2, 4.6))
cm = np.array([[tn, fp], [fn, tp]])
ax.imshow(cm, cmap="Blues")
etiquetas = [["TN", "FP"], ["FN", "TP"]]
for i in range(2):
    for j in range(2):
        ax.text(j, i, f"{etiquetas[i][j]}\n{cm[i, j]}", ha="center", va="center", fontsize=15,
                color="white" if cm[i, j] > cm.max() / 2 else "black")
ax.set_xticks([0, 1]); ax.set_xticklabels(["Normal", "Riesgo"])
ax.set_yticks([0, 1]); ax.set_yticklabels(["Normal", "Riesgo"])
ax.set_xlabel("Predicción del modelo"); ax.set_ylabel("Realidad")
ax.set_title("Matriz de confusión")
plt.tight_layout(); plt.savefig("fig3_matriz_confusion.png", dpi=150); plt.show()

# Gráfico: importancia de variables
imp = pd.Series(modelo.feature_importances_, index=FEATURES).sort_values()
fig, ax = plt.subplots(figsize=(7, 5))
imp.tail(10).plot.barh(ax=ax, color="#2e86ab")
ax.set_title("Variables más importantes del modelo"); ax.set_xlabel("Importancia")
plt.tight_layout(); plt.savefig("fig4_importancia_variables.png", dpi=150); plt.show()


# %% [9] Aporte del modelo al CPS: comparación contra la alarma por reglas
# La alarma por reglas (temp >= 36 °C o batería < 48 V) reacciona cuando el problema ya ocurre.
y_regla = test["alarma"].values
tn_r, fp_r, fn_r, tp_r = confusion_matrix(y_test, y_regla).ravel()
rec_r = recall_score(y_test, y_regla, zero_division=0)
prec_r = precision_score(y_test, y_regla, zero_division=0)
f2_r = fbeta_score(y_test, y_regla, beta=2, zero_division=0)

print("\n========== COMPARACIÓN: ALARMA POR REGLAS vs MODELO ML ==========")
print(f"{'':22s}{'Recall':>8s}{'Precision':>11s}{'F2':>8s}{'FN':>6s}{'FP':>6s}")
print(f"{'Alarma por reglas':22s}{rec_r:8.3f}{prec_r:11.3f}{f2_r:8.3f}{fn_r:6d}{fp_r:6d}")
print(f"{'Random Forest':22s}{rec:8.3f}{prec:11.3f}{f2:8.3f}{fn:6d}{fp:6d}")

# Guardar resultados para el informe / PPT
resultados = {
    "registros": int(len(df)), "dias": DIAS, "paso_min": DT_MIN, "horizonte_min": HORIZONTE * DT_MIN,
    "filas_ml": int(len(d)), "positivos_pct": float(d["y"].mean() * 100),
    "train": int(len(train)), "test": int(len(test)), "umbral": UMBRAL,
    "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
    "accuracy": float(acc), "precision": float(prec), "recall": float(rec), "f2": float(f2),
    "regla": {"recall": float(rec_r), "precision": float(prec_r), "f2": float(f2_r),
              "FN": int(fn_r), "FP": int(fp_r)},
    "importancias": imp.sort_values(ascending=False).head(6).round(3).to_dict(),
    "fallas_pasos": df["falla_real"].value_counts().to_dict(),
}
with open("resultados.json", "w", encoding="utf-8") as f:
    json.dump(resultados, f, ensure_ascii=False, indent=2)
print("\nListo. Archivos generados: datos_gemelo_digital.csv, fig1, fig1b, fig3, fig4 (.png), resultados.json")


# %% [10] Pruebas automáticas del gemelo digital y del modelo
# Cada prueba verifica una propiedad que el sistema debe cumplir y deja evidencia en pantalla.
print("\n========== PRUEBAS AUTOMÁTICAS ==========")
pruebas = []

def prueba(nombre, condicion, detalle=""):
    estado = "OK" if bool(condicion) else "FALLA"
    pruebas.append(estado)
    print(f"[{estado}] {nombre}" + (f" | {detalle}" if detalle else ""))

# P1. Los datos están completos y dentro de rangos físicos plausibles
prueba("P1 Sin valores nulos", df.isna().sum().sum() == 0, f"{len(df)} registros")
prueba("P2 Rangos físicos plausibles",
       df["humedad"].between(10, 95).all() and df["carga_red"].between(5, 100).all()
       and df["temp_int"].between(15, 60).all() and df["v_bateria"].between(39, 55).all(),
       f"temp. interna {df['temp_int'].min():.1f}-{df['temp_int'].max():.1f} °C, "
       f"batería {df['v_bateria'].min():.1f}-{df['v_bateria'].max():.1f} V")

# P3-P5. Los actuadores obedecen las reglas de control (deciden con la medición del paso anterior)
ant = df.shift(1).iloc[1:]
act = df.iloc[1:]
vent_esperado = np.clip((ant["temp_int"] - T_FAN_INICIO) * 12, 0, 100)
prueba("P3 Ventilador sigue la regla proporcional", np.allclose(act["ventilador_pct"], vent_esperado),
       f"error máximo {np.abs(act['ventilador_pct'] - vent_esperado).max():.2e} %")
alarma_esperada = ((ant["temp_int"] >= T_ALARMA) | (ant["v_bateria"] < V_BAT_ALARMA)).astype(int)
prueba("P4 Alarma sigue la regla de temperatura y batería", (act["alarma"] == alarma_esperada).all(),
       f"{int(act['alarma'].sum())} pasos con alarma")
ac_debe_estar_on = (ant["temp_int"] >= T_AC_ON) & (act["v_red"] > 100)
ac_debe_estar_off = ant["temp_int"] <= T_AC_OFF
prueba("P5 Aire acondicionado respeta la histéresis (ON ≥ 32 °C, OFF ≤ 29 °C)",
       (act.loc[ac_debe_estar_on, "aire_acond"] == 1).all() and (act.loc[ac_debe_estar_off, "aire_acond"] == 0).all(),
       f"{int(ac_debe_estar_on.sum())} pasos que exigen ON y {int(ac_debe_estar_off.sum())} que exigen OFF")

# P6-P9. Cada falla produce el efecto físico esperado
normal = df[df["falla_real"] == "ninguna"]
f_ac = df[df["falla_real"] == "falla_aire_acond"]
f_vent = df[df["falla_real"] == "degradacion_ventilador"]
f_red = df[df["falla_real"] == "corte_electrico"]
f_carga = df[df["falla_real"] == "sobrecarga_trafico"]
prueba("P6 Falla del A/C eleva la temperatura interna", f_ac["temp_int"].mean() > normal["temp_int"].mean() + 1,
       f"{f_ac['temp_int'].mean():.1f} °C con falla vs {normal['temp_int'].mean():.1f} °C sin falla")
prueba("P7 Ventilador degradado aumenta la vibración", f_vent["vibracion"].mean() > normal["vibracion"].mean(),
       f"{f_vent['vibracion'].mean():.2f} mm/s con falla vs {normal['vibracion'].mean():.2f} mm/s sin falla")
prueba("P8 Corte eléctrico descarga la batería", f_red["v_bateria"].min() < V_BAT_CRITICA and f_red["v_red"].mean() < 10,
       f"batería mínima {f_red['v_bateria'].min():.1f} V")
prueba("P9 Sobrecarga de tráfico fija la carga entre 88 % y 100 %", f_carga["carga_red"].between(88, 100).all(),
       f"carga media {f_carga['carga_red'].mean():.1f} %")

# P10-P12. El modelo está bien planteado y no hay fuga de información
prohibidas = {"falla_real", "critico", "alarma", "y"}
prueba("P10 El modelo no usa la falla real ni el estado crítico como entrada", prohibidas.isdisjoint(FEATURES),
       f"{len(FEATURES)} variables de entrada")
prueba("P11 División cronológica: todo el entrenamiento es anterior a la prueba", train["paso"].max() < test["paso"].min(),
       f"entrenamiento hasta el paso {int(train['paso'].max())}, prueba desde el {int(test['paso'].min())}")
crit = df["critico"].values
acum = np.concatenate([[0], np.cumsum(crit)])
p0 = d["paso"].values.astype(int)
hay_critico_futuro = (acum[p0 + HORIZONTE + 1] - acum[p0 + 1]) > 0
prueba("P12 La etiqueta coincide con el futuro real (próximos 60 min)", (hay_critico_futuro == d["y"].values.astype(bool)).all(),
       f"{len(d)} filas revisadas")

# P13. Las métricas calculadas a mano coinciden con las de scikit-learn
prec_m, rec_m = tp / (tp + fp), tp / (tp + fn)
prueba("P13 Métricas coinciden con la matriz de confusión",
       abs(acc - (tp + tn) / (tp + tn + fp + fn)) < 1e-9 and abs(prec - prec_m) < 1e-9
       and abs(rec - rec_m) < 1e-9 and abs(f2 - 5 * prec_m * rec_m / (4 * prec_m + rec_m)) < 1e-9,
       f"Accuracy {acc:.3f}, Precision {prec:.3f}, Recall {rec:.3f}, F2 {f2:.3f}")

# P14. Reproducibilidad: la misma semilla genera los mismos datos
rng_t = np.random.default_rng(SEED)
twin_t = GabineteTelecomDigitalTwin(rng_t)
extra_t = np.where(rng_t.random(DIAS) < 0.08, 4.0, 0.0)
rep = pd.DataFrame([twin_t.step(k, extra_t[k // STEPS_DIA]) for k in range(1000)])
prueba("P14 Reproducibilidad con la misma semilla", np.allclose(rep["temp_int"], df["temp_int"].iloc[:1000]),
       "primeros 1000 pasos idénticos")

print(f"\nResultado: {pruebas.count('OK')} de {len(pruebas)} pruebas aprobadas")


# %% [11] Ciberseguridad: librerías y gestión de claves
# =====================================================================================
#  CIBERSEGURIDAD DEL CPS (Sección 9 de la actividad)
#  Cada celda protege una propiedad: confidencialidad, integridad, autenticación,
#  no repudio, disponibilidad, ofuscación y pruebas de fuzzing.
# =====================================================================================

import hashlib, hmac, secrets, os, base64, zlib, ast, time, datetime, math, random, shutil
try:
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.exceptions import InvalidSignature, InvalidTag
except ImportError:                       # en un Colab sin la librería
    import subprocess, sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "cryptography"])
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.exceptions import InvalidSignature, InvalidTag


class BovedaClaves:
    """Administra las claves del CPS.
    - Las claves NUNCA se escriben en el código ni se guardan junto a los datos que protegen.
    - Cada propósito usa su propia clave (datos, telemetría, integridad, sesiones).
    - En producción se leen desde una variable de entorno o un gestor de secretos
      (en Colab: google.colab.userdata); aquí, si no existen, se generan al azar en memoria.
    - rotar() cambia una clave: lo cifrado con la clave anterior debe re-cifrarse."""

    def __init__(self):
        self._claves = {}

    def obtener(self, nombre, nbytes=32):
        if nombre not in self._claves:
            env = os.environ.get("CPS_CLAVE_" + nombre.upper())
            self._claves[nombre] = bytes.fromhex(env) if env else secrets.token_bytes(nbytes)
        return self._claves[nombre]

    def rotar(self, nombre, nbytes=32):
        self._claves[nombre] = secrets.token_bytes(nbytes)
        return self._claves[nombre]


BOVEDA = BovedaClaves()
FIRMA_PRIV = Ed25519PrivateKey.generate()     # clave privada de firma (solo el servidor del gemelo)
FIRMA_PUB = FIRMA_PRIV.public_key()           # clave pública: cualquiera puede verificar, nadie puede falsificar
print("Bóveda de claves lista: claves de datos, telemetría, integridad y sesión (AES-256 / HMAC-SHA256) y par Ed25519 de firma.")


# %% [12] Confidencialidad e integridad: cifrado AES-256-GCM, SHA-256 y HMAC
# ---- Confidencialidad en reposo: el CSV de sensores se guarda cifrado con AES-256-GCM ----
def cifrar_archivo(ruta, ruta_salida, clave):
    """AES-GCM cifra y autentica a la vez. Nonce aleatorio de 12 bytes por cada cifrado
    (nunca se reutiliza con la misma clave). El nombre del archivo va como dato asociado (AAD)."""
    nonce = secrets.token_bytes(12)
    with open(ruta, "rb") as f:
        claro = f.read()
    with open(ruta_salida, "wb") as f:
        f.write(nonce + AESGCM(clave).encrypt(nonce, claro, os.path.basename(ruta).encode()))

def descifrar_archivo(ruta_cifrada, clave, nombre_original):
    with open(ruta_cifrada, "rb") as f:
        blob = f.read()
    return AESGCM(clave).decrypt(blob[:12], blob[12:], nombre_original.encode())   # InvalidTag si se alteró

# ---- Integridad: SHA-256 de cada archivo + HMAC del manifiesto (autenticidad) ----
def sha256_archivo(ruta):
    h = hashlib.sha256()
    with open(ruta, "rb") as f:
        for bloque in iter(lambda: f.read(65536), b""):
            h.update(bloque)
    return h.hexdigest()

def crear_manifiesto(rutas, ruta_manifiesto="manifiesto.json"):
    """Lista de hashes SHA-256. Un hash por sí solo NO prueba quién lo generó (un atacante puede
    recalcularlo), por eso el manifiesto lleva además un HMAC-SHA256 con una clave secreta."""
    cuerpo = {r: sha256_archivo(r) for r in rutas}
    texto = json.dumps(cuerpo, sort_keys=True)
    tag = hmac.new(BOVEDA.obtener("integridad"), texto.encode(), hashlib.sha256).hexdigest()
    with open(ruta_manifiesto, "w") as f:
        json.dump({"hashes": cuerpo, "hmac": tag}, f, indent=2)
    return cuerpo

def verificar_manifiesto(ruta_manifiesto="manifiesto.json"):
    """Devuelve (ok, lista_de_archivos_alterados)."""
    with open(ruta_manifiesto) as f:
        m = json.load(f)
    tag = hmac.new(BOVEDA.obtener("integridad"), json.dumps(m["hashes"], sort_keys=True).encode(),
                   hashlib.sha256).hexdigest()
    if not hmac.compare_digest(tag, m["hmac"]):
        return False, ["<manifiesto alterado>"]
    malos = [r for r, h in m["hashes"].items() if not os.path.exists(r) or sha256_archivo(r) != h]
    return (len(malos) == 0), malos

# Aplicación: proteger los datos que generó el gemelo
cifrar_archivo("datos_gemelo_digital.csv", "datos_gemelo_digital.csv.enc", BOVEDA.obtener("datos"))
manifiesto = crear_manifiesto(["datos_gemelo_digital.csv", "datos_gemelo_digital.csv.enc"])
print("Confidencialidad: datos_gemelo_digital.csv.enc (AES-256-GCM)")
print("Integridad (SHA-256):", {k: v[:16] + "…" for k, v in manifiesto.items()})
print("Verificación del manifiesto:", verificar_manifiesto())


# %% [13] Canal de telemetría seguro (sensor → gemelo): cifrado + autenticación de dispositivo
class CanalTelemetria:
    """Simula el tramo sensor → gemelo digital. En un despliegue real este tramo viaja por TLS
    (p. ej., MQTT sobre TLS desde un ESP32); aquí se reproducen sus garantías dentro de Python:
      * Confidencialidad: AES-256-GCM.
      * Autenticación del dispositivo: HMAC-SHA256 con una clave distinta por sensor.
      * Integridad: cualquier bit alterado invalida el paquete.
      * Anti-repetición (replay): número de secuencia creciente y marca de tiempo reciente.
    Formato del paquete: [largo_id][id][nonce 12][cifrado][HMAC 32]"""

    def __init__(self, boveda, reloj=time.time, ventana_s=60):
        self.aes = AESGCM(boveda.obtener("telemetria"))
        self.maestra = boveda.obtener("integridad")
        self.reloj, self.ventana_s = reloj, ventana_s
        self.dispositivos, self.ultima_seq = set(), {}

    def _clave_dispositivo(self, dev_id):
        return hmac.new(self.maestra, b"dispositivo:" + dev_id.encode(), hashlib.sha256).digest()

    def registrar_dispositivo(self, dev_id):
        self.dispositivos.add(dev_id)

    def empaquetar(self, dev_id, seq, lectura):
        cab = bytes([len(dev_id)]) + dev_id.encode()
        nonce = secrets.token_bytes(12)
        msg = json.dumps({"seq": seq, "ts": self.reloj(), "lectura": lectura}).encode()
        cifrado = self.aes.encrypt(nonce, msg, cab)
        tag = hmac.new(self._clave_dispositivo(dev_id), cab + nonce + cifrado, hashlib.sha256).digest()
        return cab + nonce + cifrado + tag

    def recibir(self, paquete):
        """Nunca lanza excepciones: devuelve (lectura, None) si es válido o (None, motivo) si se rechaza."""
        try:
            if not isinstance(paquete, (bytes, bytearray)) or len(paquete) < 1 + 1 + 12 + 16 + 32:
                return None, "paquete malformado"
            n = paquete[0]
            cab = bytes(paquete[:1 + n])
            dev_id = cab[1:].decode("ascii")
            if dev_id not in self.dispositivos:
                return None, "dispositivo no registrado"
            cuerpo, tag = bytes(paquete[:-32]), bytes(paquete[-32:])
            esperado = hmac.new(self._clave_dispositivo(dev_id), cuerpo, hashlib.sha256).digest()
            if not hmac.compare_digest(tag, esperado):
                return None, "autenticación fallida (HMAC)"
            nonce, cifrado = cuerpo[1 + n:1 + n + 12], cuerpo[1 + n + 12:]
            msg = json.loads(self.aes.decrypt(nonce, cifrado, cab))
            if msg["seq"] <= self.ultima_seq.get(dev_id, -1):
                return None, "repetición (replay)"
            if abs(self.reloj() - msg["ts"]) > self.ventana_s:
                return None, "marca de tiempo fuera de ventana"
            self.ultima_seq[dev_id] = msg["seq"]
            return msg["lectura"], None
        except Exception:
            return None, "paquete malformado"


canal = CanalTelemetria(BOVEDA)
canal.registrar_dispositivo("sensor-temp-01")
ejemplo = canal.empaquetar("sensor-temp-01", 1, {"temp_int": 31.4, "v_bateria": 53.8})
print("Paquete cifrado (hex):", ejemplo.hex()[:60] + "…")
print("Recepción legítima  :", canal.recibir(ejemplo))
print("Repetición del mismo paquete:", canal.recibir(ejemplo))


# %% [14] Autenticación, control de acceso por roles, no repudio (firmas) y límite de tasa
ROLES = {                                   # control de acceso por roles (RBAC): mínimo privilegio
    "operador": {"ver_estado", "reconocer_alarma"},
    "tecnico":  {"ver_estado", "reconocer_alarma", "fijar_ventilador"},
    "admin":    {"ver_estado", "reconocer_alarma", "fijar_ventilador", "cambiar_umbral"},
}
LIMITES_UMBRAL = {"T_ALARMA": (30.0, 37.0), "T_AC_ON": (28.0, 36.0)}   # rangos seguros que se pueden configurar


def es_numero(x, lo, hi):
    """True solo para int o float reales (no bool, no NaN, no infinito) dentro de [lo, hi]."""
    if type(x) is int:
        return lo <= x <= hi
    if type(x) is float:
        return math.isfinite(x) and lo <= x <= hi
    return False


class Autenticador:
    """Autentica usuarios con contraseña (PBKDF2-HMAC-SHA256, sal única, 200 000 iteraciones),
    bloquea la cuenta tras 3 fallos seguidos y entrega tokens firmados con HMAC que caducan."""
    ITER = 200_000

    def __init__(self, boveda, reloj=time.time, vida_token_s=900, max_fallos=3):
        self.clave_sesion = boveda.obtener("sesion")
        self.reloj, self.vida, self.max_fallos = reloj, vida_token_s, max_fallos
        self.usuarios, self.fallos = {}, {}

    def registrar(self, usuario, password, rol):
        if rol not in ROLES or len(password) < 12:
            raise ValueError("rol inválido o contraseña menor a 12 caracteres")
        sal = secrets.token_bytes(16)
        self.usuarios[usuario] = (sal, hashlib.pbkdf2_hmac("sha256", password.encode(), sal, self.ITER), rol)

    def login(self, usuario, password):
        """Devuelve (token, None) o (None, motivo)."""
        if self.fallos.get(usuario, 0) >= self.max_fallos:
            return None, "cuenta bloqueada"
        sal, hash_ok, rol = self.usuarios.get(usuario, (b"\0" * 16, b"\0" * 32, None))
        hash_in = hashlib.pbkdf2_hmac("sha256", str(password).encode(), sal, self.ITER)  # mismo costo exista o no el usuario
        if rol is None or not hmac.compare_digest(hash_in, hash_ok):
            self.fallos[usuario] = self.fallos.get(usuario, 0) + 1
            return None, "credenciales inválidas"
        self.fallos[usuario] = 0
        carga = base64.urlsafe_b64encode(json.dumps(
            {"u": usuario, "r": rol, "exp": int(self.reloj()) + self.vida}).encode()).decode()
        firma = hmac.new(self.clave_sesion, carga.encode(), hashlib.sha256).hexdigest()
        return carga + "." + firma, None

    def validar_token(self, token):
        """Devuelve {'u','r','exp'} o None. Nunca lanza excepciones."""
        try:
            if not isinstance(token, str) or token.count(".") != 1:
                return None
            carga, firma = token.split(".")
            esperado = hmac.new(self.clave_sesion, carga.encode(), hashlib.sha256).hexdigest()
            if not hmac.compare_digest(firma, esperado):
                return None
            datos = json.loads(base64.urlsafe_b64decode(carga.encode()))
            if datos["exp"] < self.reloj() or datos["r"] not in ROLES:
                return None
            return datos
        except Exception:
            return None


class BitacoraAuditoria:
    """No repudio: cada acción queda registrada con fecha/hora UTC, usuario y rol, encadenada con
    el hash de la entrada anterior y FIRMADA con Ed25519. Alterar, borrar o reordenar una entrada
    rompe la cadena o la firma, y el autor no puede negar una acción firmada por el sistema."""

    def __init__(self, clave_privada):
        self.priv, self.entradas, self.prev = clave_privada, [], "0" * 64

    def registrar(self, usuario, rol, accion, params, resultado):
        e = {"n": len(self.entradas),
             "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
             "usuario": str(usuario), "rol": str(rol), "accion": str(accion)[:40],
             "params": repr(params)[:60], "resultado": str(resultado), "prev": self.prev}
        cuerpo = json.dumps(e, sort_keys=True).encode()
        e["hash"] = hashlib.sha256(cuerpo).hexdigest()
        e["firma"] = self.priv.sign(cuerpo).hex()
        self.prev = e["hash"]
        self.entradas.append(e)

    @staticmethod
    def verificar(entradas, clave_publica):
        """Devuelve (ok, índice_de_la_primera_entrada_alterada o None)."""
        prev = "0" * 64
        for i, e in enumerate(entradas):
            cuerpo_dict = {k: v for k, v in e.items() if k not in ("hash", "firma")}
            cuerpo = json.dumps(cuerpo_dict, sort_keys=True).encode()
            try:
                if (e["prev"] != prev or hashlib.sha256(cuerpo).hexdigest() != e["hash"]):
                    return False, i
                clave_publica.verify(bytes.fromhex(e["firma"]), cuerpo)
            except (InvalidSignature, ValueError, KeyError, TypeError):
                return False, i
            prev = e["hash"]
        return True, None


class LimitadorTasa:
    """Disponibilidad ante saturación (DoS): máximo N órdenes por ventana de tiempo y por usuario."""
    def __init__(self, maximo=10, ventana_s=60, reloj=time.time):
        self.maximo, self.ventana, self.reloj, self.eventos = maximo, ventana_s, reloj, {}

    def permitir(self, clave):
        ahora = self.reloj()
        cola = [t for t in self.eventos.get(clave, []) if ahora - t < self.ventana]
        if len(cola) >= self.maximo:
            self.eventos[clave] = cola
            return False
        cola.append(ahora)
        self.eventos[clave] = cola
        return True


class ControlSeguro:
    """Única puerta hacia los actuadores. Cada orden pasa por: 1) autenticación (token válido),
    2) límite de tasa, 3) autorización por rol, 4) validación del valor, 5) registro firmado."""

    def __init__(self, auth, bitacora, limitador):
        self.auth, self.bitacora, self.limitador = auth, bitacora, limitador
        self.estado = {"ventilador_manual": None, "T_ALARMA": T_ALARMA, "T_AC_ON": T_AC_ON, "alarma_reconocida": False}

    def ejecutar(self, token, accion, valor=None):
        p = self.auth.validar_token(token)
        if p is None:
            self.bitacora.registrar("?", "?", accion, valor, "DENEGADO: token inválido o vencido")
            return False, "token inválido o vencido"
        usuario, rol = p["u"], p["r"]
        if not self.limitador.permitir(usuario):
            self.bitacora.registrar(usuario, rol, accion, valor, "DENEGADO: límite de tasa")
            return False, "demasiadas órdenes (límite de tasa)"
        if not isinstance(accion, str) or accion not in ROLES[rol]:
            self.bitacora.registrar(usuario, rol, accion, valor, "DENEGADO: sin permiso")
            return False, "sin permiso para esa acción"
        if accion == "fijar_ventilador":
            if not es_numero(valor, 0, 100):
                self.bitacora.registrar(usuario, rol, accion, valor, "RECHAZADO: valor inválido")
                return False, "valor fuera de rango (0-100 %)"
            self.estado["ventilador_manual"] = float(valor)
        elif accion == "cambiar_umbral":
            ok = (isinstance(valor, tuple) and len(valor) == 2 and isinstance(valor[0], str) and valor[0] in LIMITES_UMBRAL
                  and es_numero(valor[1], *LIMITES_UMBRAL[valor[0]]))
            if not ok:
                self.bitacora.registrar(usuario, rol, accion, valor, "RECHAZADO: umbral inválido")
                return False, "umbral inválido"
            self.estado[valor[0]] = float(valor[1])
        elif accion == "reconocer_alarma":
            self.estado["alarma_reconocida"] = True
        self.bitacora.registrar(usuario, rol, accion, valor, "OK")
        return True, "ok"


# Demostración: usuarios con contraseñas aleatorias (solo para la demo; nunca van escritas en el código)
CRED = {u: secrets.token_urlsafe(12) for u in ("ana_operadora", "luis_tecnico", "admin_cps")}
auth = Autenticador(BOVEDA)
auth.registrar("ana_operadora", CRED["ana_operadora"], "operador")
auth.registrar("luis_tecnico", CRED["luis_tecnico"], "tecnico")
auth.registrar("admin_cps", CRED["admin_cps"], "admin")
bitacora = BitacoraAuditoria(FIRMA_PRIV)
control = ControlSeguro(auth, bitacora, LimitadorTasa(10, 60))

tok_op, _ = auth.login("ana_operadora", CRED["ana_operadora"])
tok_tec, _ = auth.login("luis_tecnico", CRED["luis_tecnico"])
tok_adm, _ = auth.login("admin_cps", CRED["admin_cps"])
print("Login con contraseña incorrecta:", auth.login("luis_tecnico", "contraseña-equivocada")[1])
print("Operador intenta fijar ventilador:", control.ejecutar(tok_op, "fijar_ventilador", 80))
print("Técnico fija ventilador a 80 %   :", control.ejecutar(tok_tec, "fijar_ventilador", 80))
print("Técnico envía 500 %              :", control.ejecutar(tok_tec, "fijar_ventilador", 500))
print("Admin sube alarma a 36 °C        :", control.ejecutar(tok_adm, "cambiar_umbral", ("T_ALARMA", 36.0)))
print("Verificación de la bitácora firmada:", BitacoraAuditoria.verificar(bitacora.entradas, FIRMA_PUB))
print("\nÚltimas entradas de la bitácora de auditoría:")
for e in bitacora.entradas[-4:]:
    print(f"  #{e['n']} {e['ts']} {e['usuario']}({e['rol']}) {e['accion']} {e['params']} -> {e['resultado']}")


# %% [15] Disponibilidad (sensores redundantes, modo seguro, respaldo) y ofuscación de código
class SupervisorSensores:
    """Mantiene el CPS operando aunque un sensor falle o sea manipulado:
      * Valida cada lectura (tipo, finitud y rango físico).
      * Redundancia: con 3 sensores usa la MEDIANA, que ignora un valor falso.
      * Si quedan menos de 2 lecturas válidas, retiene el último valor bueno (modo DEGRADADO).
      * Tras 3 pasos seguidos sin lecturas válidas entra en MODO SEGURO: ventilador 100 %,
        aire acondicionado encendido y alarma activa (la salida más segura para los equipos)."""

    def __init__(self, lim=(-20.0, 80.0), pasos_max=3):
        self.lim, self.pasos_max, self.ultimo, self.sin_datos = lim, pasos_max, None, 0

    def temperatura(self, lecturas):
        validas = [x for x in lecturas if es_numero(x, *self.lim)]
        if len(validas) >= 2:
            self.sin_datos, self.ultimo = 0, float(np.median(validas))
            return self.ultimo, "NORMAL"
        if len(validas) == 1:
            self.sin_datos, self.ultimo = 0, float(validas[0])
            return self.ultimo, "DEGRADADO"
        self.sin_datos += 1
        return self.ultimo, ("SEGURO" if self.sin_datos >= self.pasos_max else "DEGRADADO")

    @staticmethod
    def acciones_modo_seguro():
        return {"ventilador_pct": 100.0, "aire_acond": 1, "alarma": 1}


def experimento_sensor_comprometido(df, semilla=SEED):
    """Un atacante manipula el sensor 1 para que siempre informe 24 °C y así ocultar un sobrecalentamiento.
    Se compara el controlador con un único sensor contra la votación por mediana de tres sensores."""
    r = np.random.default_rng(semilla)
    real = df["temp_int"].values
    s1 = np.full(len(real), 24.0)                              # sensor comprometido
    s2, s3 = real + r.normal(0, 0.4, len(real)), real + r.normal(0, 0.4, len(real))
    evento = real >= T_ALARMA
    alarma_unico = s1 >= T_ALARMA
    alarma_votada = np.median(np.vstack([s1, s2, s3]), axis=0) >= T_ALARMA
    return {"pasos_con_temperatura_alta": int(evento.sum()),
            "detectados_sensor_unico": int((alarma_unico & evento).sum()),
            "detectados_con_votacion": int((alarma_votada & evento).sum())}

sup = SupervisorSensores()
print("Sensores 31.2 / 30.9 / NaN         ->", sup.temperatura([31.2, 30.9, float("nan")]))
print("Un solo sensor válido (31.0)      ->", sup.temperatura([31.0, None, 9999]))
print("Sin lecturas válidas, paso 1 y 2  ->", sup.temperatura([None, None, "x"]), sup.temperatura([None, None, "x"]))
print("Sin lecturas válidas, paso 3      ->", sup.temperatura([None, None, "x"]), "->", SupervisorSensores.acciones_modo_seguro())
exp_spoof = experimento_sensor_comprometido(df)
print("Sensor comprometido:", exp_spoof)

# ---- Respaldo y recuperación ----
def respaldar(archivos, carpeta="respaldo_cps"):
    os.makedirs(carpeta, exist_ok=True)
    for a in archivos:
        shutil.copy2(a, os.path.join(carpeta, os.path.basename(a)))

def restaurar(archivo, carpeta="respaldo_cps", ruta_manifiesto="manifiesto.json"):
    """Restaura desde el respaldo solo si su SHA-256 coincide con el manifiesto firmado."""
    with open(ruta_manifiesto) as f:
        esperado = json.load(f)["hashes"][archivo]
    copia = os.path.join(carpeta, os.path.basename(archivo))
    if sha256_archivo(copia) != esperado:
        return False
    shutil.copy2(copia, archivo)
    return True

respaldar(["datos_gemelo_digital.csv.enc", "manifiesto.json"])
print("Respaldo creado en respaldo_cps/ (archivo cifrado + manifiesto)")

# ---- Ofuscación básica de un módulo distribuido ----
MODULO_REGLAS = '''
def decidir_actuadores(temperatura_medida, voltaje_bateria, hay_red):
    # Reglas de control del gabinete (propiedad intelectual del módulo)
    ventilador = min(100.0, max(0.0, (temperatura_medida - 27.0) * 12))
    aire = bool(hay_red and temperatura_medida >= 32.0)
    alarma = temperatura_medida >= 35.0 or voltaje_bateria < 48.0
    return ventilador, aire, alarma
'''

class _Renombrar(ast.NodeTransformer):
    def __init__(self, mapa):
        self.mapa = mapa
    def visit_arg(self, nodo):
        nodo.arg = self.mapa.get(nodo.arg, nodo.arg)
        return nodo
    def visit_Name(self, nodo):
        nodo.id = self.mapa.get(nodo.id, nodo.id)
        return nodo

def ofuscar_modulo(codigo):
    """Técnica básica en dos pasos: (1) renombra argumentos y variables locales por códigos sin significado
    y elimina comentarios (vía árbol sintáctico); (2) comprime con zlib y codifica en Base64 dentro de un cargador.
    Finalidad: dificultar la lectura y la copia casual. Limitación: es reversible (cualquiera puede
    decodificarlo o inspeccionar la memoria), por lo que NO reemplaza el cifrado, la autenticación ni el control de acceso."""
    arbol = ast.parse(codigo)
    nombres = {n.arg for n in ast.walk(arbol) if isinstance(n, ast.arg)}
    nombres |= {n.id for n in ast.walk(arbol) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    mapa = {nm: "_" + hashlib.sha1(nm.encode()).hexdigest()[:6] for nm in nombres}
    nuevo = ast.unparse(_Renombrar(mapa).visit(arbol))
    payload = base64.b64encode(zlib.compress(nuevo.encode(), 9)).decode()
    return f"import base64, zlib\nexec(zlib.decompress(base64.b64decode('{payload}')).decode())\n", nuevo

modulo_ofuscado, _modulo_renombrado = ofuscar_modulo(MODULO_REGLAS)
with open("modulo_reglas_ofuscado.py", "w") as f:
    f.write(modulo_ofuscado)
print("\nMódulo ofuscado (primeras líneas):")
print(modulo_ofuscado[:170] + "…")


# %% [16] Fuzzing: entradas aleatorias, malformadas y fuera de rango
# Se prueban 3 puntos de entrada del CPS: lecturas de sensores, órdenes a actuadores y paquetes de telemetría.
# Cada caso lleva una "verdad" de si debería aceptarse. Un FALLO es: (a) una excepción no controlada,
# (b) aceptar un dato inválido o (c) rechazar uno válido. Se compara la versión INGENUA (sin validación)
# con la versión ENDURECIDA que usa el sistema.
fz = random.Random(SEED)
N_FUZZ = 5000

def procesar_lectura_ingenua(msg):
    """Versión sin validación: confía en el dato tal como llega."""
    t = msg["temp_int"] * 1.0
    v = msg["v_bateria"] * 1.0
    return {"alarma": t >= T_ALARMA or v < V_BAT_ALARMA}

def validar_lectura(msg):
    """Versión endurecida: tipo, claves, finitud y rango físico; nunca lanza excepciones."""
    if not isinstance(msg, dict):
        return False, "no es un diccionario"
    if not es_numero(msg.get("temp_int"), -20, 80):
        return False, "temp_int ausente, no numérica o fuera de rango"
    if not es_numero(msg.get("v_bateria"), 30, 60):
        return False, "v_bateria ausente, no numérica o fuera de rango"
    return True, "ok"

umbrales_ingenuos = {"T_ALARMA": T_ALARMA, "T_AC_ON": T_AC_ON}
def ejecutar_ingenuo(accion, valor):
    """Versión sin validación: ejecuta lo que llegue."""
    if accion == "fijar_ventilador":
        return float(valor)
    if accion == "cambiar_umbral":
        umbrales_ingenuos[valor[0]] = valor[1]
        return True
    return {"ver_estado": True, "reconocer_alarma": True}[accion]

def gen_lectura(r):
    base = {"temp_int": r.uniform(20, 45), "v_bateria": r.uniform(44, 54), "humedad": 50.0}
    t = r.randint(0, 13)
    if t <= 2:  return base, True
    if t == 3:  d = dict(base); del d["temp_int"]; return d, False
    if t == 4:  d = dict(base); del d["v_bateria"]; return d, False
    if t == 5:  return {**base, "temp_int": None}, False
    if t == 6:  return {**base, "temp_int": r.choice(["abc", "35; DROP TABLE lecturas", "1e999", "", "٣٥"])}, False
    if t == 7:  return {**base, "temp_int": r.choice([float("nan"), float("inf"), -float("inf")])}, False
    if t == 8:  return {**base, "temp_int": r.choice([-999.0, 500.0, 1e12, -1e12])}, False
    if t == 9:  return {**base, "v_bateria": r.choice([-5.0, 0.0, 200.0, 1e9])}, False
    if t == 10: return {**base, "temp_int": r.choice([True, False])}, False
    if t == 11: return {**base, "v_bateria": r.choice([[1, 2], {"a": 1}, b"\x00\xff", (1,)])}, False
    if t == 12: return r.choice([None, [], "texto", 42, 3.14, b"bytes"]), False
    return {**base, "temp_int": 10 ** r.randint(20, 39)}, False

def gen_comando(r):
    t = r.randint(0, 9)
    if t <= 3:
        k = r.randint(0, 3)
        if k == 0: return "fijar_ventilador", r.uniform(0, 100), True
        if k == 1: return "cambiar_umbral", ("T_ALARMA", r.uniform(30, 37)), True
        if k == 2: return "ver_estado", None, True
        return "reconocer_alarma", None, True
    if t == 4:  return "fijar_ventilador", r.choice([-50.0, 100.5, 1e9, -1e9, 101, -1]), False
    if t == 5:  return "fijar_ventilador", r.choice([float("nan"), float("inf"), "50", None, [50], True, b"5", {"v": 1}]), False
    if t == 6:  return "cambiar_umbral", r.choice([("T_ALARMA", 99.0), ("T_ALARMA", -5.0), ("T_ALARMA", float("nan")),
                                                   ("NOMBRE_FALSO", 33.0), "T_ALARMA", None, ("T_ALARMA",),
                                                   ["T_ALARMA", 33.0], (None, None)]), False
    if t == 7:  return r.choice(["borrar_todo", "reiniciar; rm -rf /", "", "FIJAR_VENTILADOR", "ver_estado "]), r.choice([None, 50]), False
    if t == 8:  return r.choice([None, 42, ["ver_estado"], b"x", 3.5]), None, False
    return "fijar_ventilador", r.choice([0, 100, 0.0, 100.0]), True          # bordes válidos

def correr_fuzz(aceptar, casos):
    res = {"casos": len(casos), "excepciones": 0, "acepta_invalido": 0, "rechaza_valido": 0}
    ejemplos = {"excepciones": [], "acepta_invalido": [], "rechaza_valido": []}
    for entrada, valido in casos:
        try:
            acepto = bool(aceptar(entrada))
        except Exception as ex:
            res["excepciones"] += 1
            if len(ejemplos["excepciones"]) < 3: ejemplos["excepciones"].append((repr(entrada)[:55], type(ex).__name__))
            continue
        if acepto and not valido:
            res["acepta_invalido"] += 1
            if len(ejemplos["acepta_invalido"]) < 3: ejemplos["acepta_invalido"].append(repr(entrada)[:55])
        elif (not acepto) and valido:
            res["rechaza_valido"] += 1
            if len(ejemplos["rechaza_valido"]) < 3: ejemplos["rechaza_valido"].append(repr(entrada)[:55])
    res["fallos"] = res["excepciones"] + res["acepta_invalido"] + res["rechaza_valido"]
    return res, ejemplos

# 1) Lecturas de sensores
casos_lect = [gen_lectura(fz) for _ in range(N_FUZZ)]
fz_lect_ing, ej_lect = correr_fuzz(lambda m: procesar_lectura_ingenua(m) is not None, casos_lect)
fz_lect_seg, _ = correr_fuzz(lambda m: validar_lectura(m)[0], casos_lect)

# 2) Órdenes a actuadores (con un token de administrador válido para probar solo la validación)
casos_cmd = [gen_comando(fz) for _ in range(N_FUZZ)]
bitacora_fuzz = BitacoraAuditoria(FIRMA_PRIV)
control_fuzz = ControlSeguro(auth, bitacora_fuzz, LimitadorTasa(10 ** 9, 60))
fz_cmd_ing, ej_cmd = correr_fuzz(lambda c: ejecutar_ingenuo(c[0], c[1]) is not None, [((a, v), ok) for a, v, ok in casos_cmd])
fz_cmd_seg, _ = correr_fuzz(lambda c: control_fuzz.ejecutar(tok_adm, c[0], c[1])[0], [((a, v), ok) for a, v, ok in casos_cmd])
estado_ok = (es_numero(control_fuzz.estado["ventilador_manual"], 0, 100)
             and es_numero(control_fuzz.estado["T_ALARMA"], 30, 37) and set(control_fuzz.estado) == {"ventilador_manual", "T_ALARMA", "T_AC_ON", "alarma_reconocida"})

# 3) Paquetes de telemetría cifrados: 1 bit alterado, truncados, con bytes añadidos, aleatorios, de tipo incorrecto
canal_f = CanalTelemetria(BOVEDA)
canal_f.registrar_dispositivo("sensor-temp-01")
def paquete_mutado(seq):
    b = bytearray(canal_f.empaquetar("sensor-temp-01", seq, {"temp_int": 30.0, "v_bateria": 53.0}))
    t = fz.randint(0, 5)
    if t == 0:   b[fz.randrange(len(b))] ^= 1 << fz.randrange(8)
    elif t == 1: b = b[:fz.randrange(0, len(b))]
    elif t == 2: b += bytes(fz.randrange(256) for _ in range(fz.randint(1, 40)))
    elif t == 3: b = bytearray(fz.randbytes(fz.randint(0, 120)))
    elif t == 4: return fz.choice([None, "texto", 123, [1, 2], {}])
    else:        b[2] ^= 1                                             # id de dispositivo distinto
    return bytes(b)
casos_paq = [(paquete_mutado(i), False) for i in range(N_FUZZ)]
casos_paq += [(canal_f.empaquetar("sensor-temp-01", 10_000 + i, {"temp_int": 30.0, "v_bateria": 53.0}), True) for i in range(200)]
fz_paq, _ = correr_fuzz(lambda p: canal_f.recibir(p)[0] is not None, casos_paq)

print("\n========== FUZZING ==========")
def _fila(nombre, r):
    print(f"{nombre:<34} casos={r['casos']:>5}  excepciones={r['excepciones']:>4}  "
          f"acepta inválido={r['acepta_invalido']:>4}  rechaza válido={r['rechaza_valido']:>3}  -> FALLOS={r['fallos']}")
_fila("Lecturas  - versión ingenua", fz_lect_ing)
_fila("Lecturas  - versión endurecida", fz_lect_seg)
_fila("Órdenes   - versión ingenua", fz_cmd_ing)
_fila("Órdenes   - versión endurecida", fz_cmd_seg)
_fila("Paquetes  - receptor seguro", fz_paq)
print("\nFallos detectados por el fuzzing en la versión ingenua (ejemplos):")
for k, v in ej_lect.items():
    for x in v: print("  lectura", k, "->", x)
for k, v in ej_cmd.items():
    for x in v: print("  orden  ", k, "->", x)
print("Corrección aplicada: validar_lectura() y ControlSeguro.ejecutar() validan tipo, rango y valores finitos antes de actuar.")


# %% [17] Pruebas automáticas de ciberseguridad (S1-S16) y gráfico de resultados
import copy, tempfile
print("\n========== PRUEBAS DE CIBERSEGURIDAD ==========")
pruebas_seg = []
def prueba_s(nombre, condicion, detalle=""):
    estado = "OK" if bool(condicion) else "FALLA"
    pruebas_seg.append(estado)
    print(f"[{estado}] {nombre}" + (f" | {detalle}" if detalle else ""))

def lanza(tipo, f, *a):
    try:
        f(*a); return False
    except tipo:
        return True

csv_bytes = open("datos_gemelo_digital.csv", "rb").read()
enc_bytes = open("datos_gemelo_digital.csv.enc", "rb").read()
clave_datos = BOVEDA.obtener("datos")

# Confidencialidad
prueba_s("S1 AES-256-GCM: el archivo cifrado no contiene texto legible y se recupera íntegro",
         csv_bytes[:60] not in enc_bytes and descifrar_archivo("datos_gemelo_digital.csv.enc", clave_datos, "datos_gemelo_digital.csv") == csv_bytes,
         f"{len(csv_bytes):,} bytes en claro -> {len(enc_bytes):,} bytes cifrados".replace(",", "."))
tmp_enc = "tmp_alterado.enc"
alt = bytearray(enc_bytes); alt[len(alt) // 2] ^= 1; open(tmp_enc, "wb").write(alt)
prueba_s("S2 GCM detecta la alteración de 1 solo bit del archivo cifrado",
         lanza(InvalidTag, descifrar_archivo, tmp_enc, clave_datos, "datos_gemelo_digital.csv"), "InvalidTag")
prueba_s("S3 Una clave incorrecta no descifra", lanza(InvalidTag, descifrar_archivo, "datos_gemelo_digital.csv.enc", secrets.token_bytes(32), "datos_gemelo_digital.csv"))

# Integridad
open("tmp_s4.txt", "w").write("lectura=31.4\n")
crear_manifiesto(["tmp_s4.txt"], "tmp_man.json")
ok_antes = verificar_manifiesto("tmp_man.json")
open("tmp_s4.txt", "w").write("lectura=21.4\n")
ok_despues = verificar_manifiesto("tmp_man.json")
prueba_s("S4 SHA-256 detecta la modificación de un archivo", ok_antes[0] and not ok_despues[0], f"antes {ok_antes}, después {ok_despues}")
m = json.load(open("tmp_man.json")); m["hashes"]["tmp_s4.txt"] = hashlib.sha256(open("tmp_s4.txt", "rb").read()).hexdigest()
json.dump(m, open("tmp_man.json", "w"))
prueba_s("S5 Un atacante que recalcula el hash NO engaña al HMAC (el hash solo no prueba autenticidad)",
         verificar_manifiesto("tmp_man.json") == (False, ["<manifiesto alterado>"]))

# Autenticación y control de acceso
reloj = [1_000.0]
auth_t = Autenticador(BOVEDA, reloj=lambda: reloj[0], vida_token_s=900)
auth_t.registrar("u1", "clave-larga-segura-1", "tecnico")
tok, _ = auth_t.login("u1", "clave-larga-segura-1")
r_mal = [auth_t.login("u1", "mala")[1] for _ in range(3)]
r_bloq = auth_t.login("u1", "clave-larga-segura-1")[1]
carga_t, firma_t = tok.split(".")
tok_falso = base64.urlsafe_b64encode(json.dumps({"u": "u1", "r": "admin", "exp": 9_999_999}).encode()).decode() + "." + firma_t
reloj[0] += 1_000
prueba_s("S6 Login correcto, 3 fallos bloquean la cuenta, token adulterado y token vencido son rechazados",
         tok and r_mal == ["credenciales inválidas"] * 3 and r_bloq == "cuenta bloqueada"
         and auth.validar_token(tok_falso) is None and auth_t.validar_token(tok) is None,
         f"bloqueo: '{r_bloq}'")
try:
    auth.registrar("x", "corta", "admin"); contrasena_corta = False
except ValueError:
    contrasena_corta = True
prueba_s("S7 Se rechazan contraseñas débiles (<12 caracteres) y roles inexistentes", contrasena_corta)

ct = ControlSeguro(auth, BitacoraAuditoria(FIRMA_PRIV), LimitadorTasa(10 ** 6, 60))
res = [ct.ejecutar(tok_op, "fijar_ventilador", 60)[0], ct.ejecutar(tok_tec, "fijar_ventilador", 60)[0],
       ct.ejecutar(tok_tec, "cambiar_umbral", ("T_ALARMA", 33.0))[0], ct.ejecutar(tok_adm, "cambiar_umbral", ("T_ALARMA", 33.0))[0],
       ct.ejecutar(tok_tec, "fijar_ventilador", 500)[0], ct.ejecutar("token-inventado", "ver_estado")[0]]
prueba_s("S8 Control por roles: operador y técnico solo hacen lo permitido; valor fuera de rango y token falso se rechazan",
         res == [False, True, False, True, False, False], f"resultados {res}")
t_fake = [0.0]
lim = LimitadorTasa(10, 60, reloj=lambda: t_fake[0])
p1 = [lim.permitir("u") for _ in range(11)]
t_fake[0] = 61.0
prueba_s("S9 Límite de tasa: la orden 11 en 60 s se bloquea y se libera al terminar la ventana", p1[:10] == [True] * 10 and p1[10] is False and lim.permitir("u"))

# No repudio
b = BitacoraAuditoria(FIRMA_PRIV)
for i in range(10): b.registrar("admin_cps", "admin", "cambiar_umbral", ("T_ALARMA", 30 + i * 0.5), "OK")
ok0 = BitacoraAuditoria.verificar(b.entradas, FIRMA_PUB)
e1 = copy.deepcopy(b.entradas); e1[4]["resultado"] = "OK (editado)"
e2 = copy.deepcopy(b.entradas); del e2[3]
otra = Ed25519PrivateKey.generate(); b_falsa = BitacoraAuditoria(otra); b_falsa.registrar("x", "admin", "a", 1, "OK")
prueba_s("S10 Bitácora firmada: detecta edición, borrado de una entrada y firma de otra clave",
         ok0 == (True, None) and BitacoraAuditoria.verificar(e1, FIRMA_PUB) == (False, 4)
         and BitacoraAuditoria.verificar(e2, FIRMA_PUB)[0] is False and BitacoraAuditoria.verificar(b_falsa.entradas, FIRMA_PUB)[0] is False,
         f"edición en #4 detectada en {BitacoraAuditoria.verificar(e1, FIRMA_PUB)}")

# Disponibilidad
prueba_s("S11 Con un sensor comprometido, la votación 2 de 3 mantiene la detección",
         exp_spoof["detectados_sensor_unico"] == 0 and exp_spoof["detectados_con_votacion"] >= 0.95 * exp_spoof["pasos_con_temperatura_alta"],
         f"alarmas detectadas: sensor único {exp_spoof['detectados_sensor_unico']} / votación {exp_spoof['detectados_con_votacion']} de {exp_spoof['pasos_con_temperatura_alta']}")
sv = SupervisorSensores()
modos = [sv.temperatura([30.0, 30.2, 30.1])[1], sv.temperatura([30.0, None, 9999])[1],
         sv.temperatura([None, None, None])[1], sv.temperatura([None, None, None])[1], sv.temperatura([None, None, None])[1]]
prueba_s("S12 Modo seguro: NORMAL -> DEGRADADO -> SEGURO tras 3 pasos sin lecturas válidas (ventilador 100 %, A/C y alarma ON)",
         modos == ["NORMAL", "DEGRADADO", "DEGRADADO", "DEGRADADO", "SEGURO"] and SupervisorSensores.acciones_modo_seguro()["ventilador_pct"] == 100.0, f"modos {modos}")
alt = bytearray(enc_bytes); alt[100] ^= 0xFF; open("datos_gemelo_digital.csv.enc", "wb").write(alt)
corrupto = not verificar_manifiesto()[0]
restaurado = restaurar("datos_gemelo_digital.csv.enc")
prueba_s("S13 Recuperación: un archivo corrupto se detecta y se restaura desde el respaldo verificado",
         corrupto and restaurado and verificar_manifiesto()[0]
         and descifrar_archivo("datos_gemelo_digital.csv.enc", clave_datos, "datos_gemelo_digital.csv") == csv_bytes)

# Ofuscación
ns1, ns2 = {}, {}
exec(MODULO_REGLAS, ns1); exec(modulo_ofuscado, ns2)
rr = random.Random(7)
entradas = [(rr.uniform(15, 45), rr.uniform(40, 55), rr.random() < 0.5) for _ in range(1000)]
iguales = all(ns1["decidir_actuadores"](*e) == ns2["decidir_actuadores"](*e) for e in entradas)
prueba_s("S14 Ofuscación: el módulo ofuscado se comporta igual y no deja nombres ni comentarios originales",
         iguales and "temperatura_medida" not in modulo_ofuscado and "temperatura_medida" not in _modulo_renombrado
         and "propiedad intelectual" not in _modulo_renombrado, "1000 entradas idénticas")

# Fuzzing
prueba_s("S15 Fuzzing: la versión ingenua falla y la endurecida tiene 0 fallos en lecturas y órdenes",
         fz_lect_ing["fallos"] > 0 and fz_cmd_ing["fallos"] > 0 and fz_lect_seg["fallos"] == 0 and fz_cmd_seg["fallos"] == 0 and estado_ok,
         f"ingenua {fz_lect_ing['fallos']} y {fz_cmd_ing['fallos']} fallos; endurecida 0 y 0")
prueba_s("S16 Fuzzing de paquetes: 0 de 5.000 paquetes alterados aceptados, 0 excepciones y 200 válidos aceptados",
         fz_paq["fallos"] == 0 and BitacoraAuditoria.verificar(bitacora_fuzz.entradas, FIRMA_PUB)[0],
         f"{fz_paq['casos']} paquetes; bitácora de {len(bitacora_fuzz.entradas)} entradas verificada")

print(f"\nResultado de ciberseguridad: {pruebas_seg.count('OK')} de {len(pruebas_seg)} pruebas aprobadas")
for tmp in ("tmp_alterado.enc", "tmp_s4.txt", "tmp_man.json"):
    if os.path.exists(tmp): os.remove(tmp)

# ---- Gráfico de resultados de seguridad ----
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
nombres, ing, seg = ["Lecturas de\nsensores", "Órdenes a\nactuadores"], [fz_lect_ing["fallos"], fz_cmd_ing["fallos"]], [fz_lect_seg["fallos"], fz_cmd_seg["fallos"]]
x = np.arange(2); w = 0.36
b1 = ax[0].bar(x - w / 2, ing, w, label="Versión ingenua", color="#EA580C")
b2 = ax[0].bar(x + w / 2, seg, w, label="Versión endurecida", color="#0F766E")
ax[0].bar_label(b1, padding=2); ax[0].bar_label(b2, padding=2)
ax[0].set_xticks(x); ax[0].set_xticklabels(nombres); ax[0].set_ylabel(f"Fallos de {N_FUZZ:,} entradas".replace(",", "."))
ax[0].set_title("Fuzzing: fallos antes y después de validar"); ax[0].set_ylim(0, max(ing) * 1.18); ax[0].legend(loc="upper right", frameon=False)
nombres2 = ["Sensor único\n(comprometido)", "Votación\n2 de 3"]
vals = [exp_spoof["detectados_sensor_unico"], exp_spoof["detectados_con_votacion"]]
b3 = ax[1].bar(nombres2, vals, color=["#EA580C", "#0F766E"], width=0.5)
ax[1].axhline(exp_spoof["pasos_con_temperatura_alta"], color="#555", ls="--", lw=1)
ax[1].text(0, vals[0] + 40, str(vals[0]), ha="center", va="bottom")
ax[1].text(1, vals[1] - 60, str(vals[1]), ha="center", va="top", color="white", fontweight="bold")
ax[1].text(0.5, exp_spoof["pasos_con_temperatura_alta"] * 1.02, f"pasos con temperatura ≥ {T_ALARMA:.0f} °C: {exp_spoof['pasos_con_temperatura_alta']}", ha="center", va="bottom", fontsize=9, color="#555")
ax[1].set_ylim(0, exp_spoof["pasos_con_temperatura_alta"] * 1.2); ax[1].set_ylabel("Pasos con alarma detectada")
ax[1].set_title("Un sensor falsificado oculta el sobrecalentamiento")
for a in ax:
    a.spines[["top", "right"]].set_visible(False)
plt.tight_layout(); plt.savefig("fig7_seguridad.png", dpi=160); plt.close()

with open("seguridad_resultados.json", "w") as f:
    json.dump({"fuzz_lecturas_ingenua": fz_lect_ing, "fuzz_lecturas_endurecida": fz_lect_seg,
               "fuzz_ordenes_ingenua": fz_cmd_ing, "fuzz_ordenes_endurecida": fz_cmd_seg, "fuzz_paquetes": fz_paq,
               "sensor_comprometido": exp_spoof, "pruebas_ok": pruebas_seg.count("OK"), "pruebas_total": len(pruebas_seg),
               "ejemplos_lecturas": ej_lect, "ejemplos_ordenes": ej_cmd}, f, indent=1, ensure_ascii=False)
print("Archivos de seguridad: datos_gemelo_digital.csv.enc, manifiesto.json, respaldo_cps/, modulo_reglas_ofuscado.py, fig7_seguridad.png, seguridad_resultados.json")
