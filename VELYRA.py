# -*- coding: utf-8 -*-
"""
PROYECTO POO - EXPLORADOR Y ANALIZADOR DE DATOS ASTRONÓMICOS (NEOs)
Versión Unificada (Capas A, B y C) - Ejecución Local
"""

from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from pathlib import Path
import argparse
import webbrowser
import math
import unittest
import warnings
import sklearn

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestClassifier, IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_curve,
)

# ==============================================================================
# FASE 1: ARQUITECTURA ORIENTADA A OBJETOS (CAPA A)
# ==============================================================================

class ObjetoAstronomico(ABC):
    """Capa A: Superclase abstracta base para todo cuerpo celeste."""
    SEMIEJE_JUPITER_UA = 5.2044  # Constante astronómica (UA)

    def __init__(self, designacion, nombre, a, e, i, q, om, w, H, condition_code, moid_jup=0.0, t_jup=None):
        self._designacion = designacion
        self._nombre = nombre
        self.a = a
        self.e = e
        self._i = float(i)
        self._q = float(q)
        self._om = float(om)
        self._w = float(w)
        self._H = float(H)
        self._condition_code = float(condition_code)
        self._moid_jup = float(moid_jup) if moid_jup is not None and not pd.isna(moid_jup) else 0.0

        if t_jup is not None and not pd.isna(t_jup):
            self._t_jup = float(t_jup)
        else:
            self._t_jup = self.calcular_tisserand_jupiter()

        self._observaciones = []

        self.prob_pha = 0.0
        self.nivel_amenaza = "SIN CLASIFICAR"
        self.es_anomalo = False
        self.score_anomalia = 0.0

    @property
    def a(self):
        return self._a

    @a.setter
    def a(self, valor):
        val = float(valor)
        if val <= 0:
            raise ValueError("El semieje mayor (a) debe ser positivo.")
        self._a = val

    @property
    def e(self):
        return self._e

    @e.setter
    def e(self, valor):
        val = float(valor)
        if not (0 <= val < 1):
            raise ValueError("Excentricidad fuera de rango. Un cuerpo elíptico debe tener 0 <= e < 1.")
        self._e = val

    def calcular_tisserand_jupiter(self):
            """Calcula el parámetro invariante de Tisserand respecto a Júpiter (T_J) válido para cualquier e >= 0."""
            a_j = self.SEMIEJE_JUPITER_UA
            i_rad = math.radians(self._i)
            parametro_p = max(0.0, self._q * (1.0 + self._e))
            termino_orbital = (a_j / self._a) + 2.0 * math.cos(i_rad) * math.sqrt(parametro_p / a_j)
            return round(termino_orbital, 4)

    @abstractmethod
    def calcular_propiedad(self):
        """Polimorfismo: Calcula propiedades físicas derivadas."""
        pass

    def a_features(self):
        """Capa B: Contrato homogéneo de features para Machine Learning (sin Training-Serving Skew)."""
        return {
            'log10_a': np.log10(self._a),
            'e': self._e,
            'i': self._i,
            'q': self._q,
            'sin_om': np.sin(np.radians(self._om)),
            'cos_om': np.cos(np.radians(self._om)),
            'sin_w': np.sin(np.radians(self._w)),
            'cos_w': np.cos(np.radians(self._w)),
            'H': self._H,
            'moid_jup': self._moid_jup,
            't_jup': self._t_jup
        }

class Observacion:
    """Demuestra la relación de Asociación entre telescopios y cuerpos celestes."""
    def __init__(self, fecha, telescopio):
        self.fecha = fecha
        self.telescopio = telescopio

    def asociar_a_objeto(self, objeto_astronomico):
        objeto_astronomico._observaciones.append(self)

class Asteroide(ObjetoAstronomico):
    def __init__(self, designacion, nombre, a, e, i, q, om, w, H, condition_code, moid_jup, t_jup=None):
        super().__init__(designacion, nombre, a, e, i, q, om, w, H, condition_code, moid_jup, t_jup)

    def calcular_propiedad(self):
        """Calcula el diámetro estimado (km) usando magnitud absoluta H y albedo rocoso (0.14)."""
        albedo = 0.14
        diametro = (1329.0 / math.sqrt(albedo)) * (10 ** (-self._H / 5.0))
        return round(diametro, 3)


class Cometa(ObjetoAstronomico):
    def __init__(self, designacion, nombre, a, e, i, q, om, w, H, condition_code, moid_jup=None, t_jup=None, actividad_cometaria=True):
        super().__init__(designacion, nombre, a, e, i, q, om, w, H, condition_code, moid_jup, t_jup)
        self.actividad_cometaria = actividad_cometaria

    @ObjetoAstronomico.e.setter
    def e(self, valor):
        """Polimorfismo en validación: un cometa puede tener órbita elíptica, parabólica (e=1) o hiperbólica (e>1)."""
        val = float(valor)
        if val < 0:
            raise ValueError("La excentricidad de un cometa no puede ser negativa (e >= 0).")
        self._e = val

    def calcular_propiedad(self):
        """Polimorfismo: Calcula diámetro estimado (km) con albedo de núcleo cometario (0.04)."""
        albedo_cometa = 0.04
        diametro = (1329.0 / math.sqrt(albedo_cometa)) * (10 ** (-self._H / 5.0))
        return round(diametro, 3)

    def calcular_periodo_orbital(self):
        """Calcula el período orbital en años terrestres usando la 3ra Ley de Kepler (T^2 = a^3)."""
        if self._a <= 0 or self._e >= 1.0:
            return float('inf')
        return round(math.sqrt(self._a ** 3), 2)

class Planeta:
    """Clase interna para demostrar COMPOSICIÓN (su ciclo de vida depende del SistemaPlanetario)."""
    def __init__(self, nombre):
        self.nombre = nombre

    def __str__(self):
        return f"Planeta {self.nombre}"


class SistemaPlanetario:
    def __init__(self, nombre):
        self.nombre = nombre
        self.cuerpos_celestes = []  
        self.planetas = []          

    def agregar_cuerpo(self, cuerpo):
        self.cuerpos_celestes.append(cuerpo)

    def crear_planeta(self, nombre_planeta):
        nuevo_planeta = Planeta(nombre_planeta)
        self.planetas.append(nuevo_planeta)
        print(f"[COMPOSICIÓN] El sistema '{self.nombre}' ha creado el planeta: {nombre_planeta}")

    def destruir_planeta(self, nombre_planeta):
        for p in self.planetas:
            if p.nombre == nombre_planeta:
                self.planetas.remove(p)
                print(f"[COMPOSICIÓN] El planeta '{nombre_planeta}' ha sido destruido junto con su sistema.")
                return
        print(f"El planeta '{nombre_planeta}' no existe en este sistema.")



# ==============================================================================
# FASE 2: INGESTA NASA, MACHINE LEARNING Y SIMULACIÓN 3D (CAPAS B Y C)
# ==============================================================================

def cargar_catalogo_nasa(nombre_archivo='sbdb_query_results.csv'):
    base_dir = Path(__file__).resolve().parent if '__file__' in globals() else Path.cwd()
    if nombre_archivo:
        ruta_csv = Path(nombre_archivo)
        if not ruta_csv.is_absolute():
            ruta_csv = base_dir / ruta_csv
    else:
        ruta_oficial = base_dir / "sbdb_query_results.csv"
        if ruta_oficial.exists():
            ruta_csv = ruta_oficial
        else:
            candidatos = sorted(base_dir.glob("sbdb_query_results*.csv"))
            ruta_csv = candidatos[0] if candidatos else ruta_oficial

    print(f"\nBuscando catálogo astronómico en: {ruta_csv}")
    if not ruta_csv.exists():
        print(f"Aviso: No se encontró '{ruta_csv}'. Coloca el CSV en la misma carpeta que este script.")
        return None, []

    df = pd.read_csv(ruta_csv, low_memory=False)
    columnas_clave = ['a', 'e', 'i', 'q', 'om', 'w', 'H', 'moid_jup', 'pha', 'condition_code']

    if 'neo' in df.columns:
        df_neo = df[df['neo'] == 'Y'].dropna(subset=columnas_clave).copy()
    else:
        df_neo = df.dropna(subset=columnas_clave).copy()

    for col in ['a', 'e', 'i', 'q', 'om', 'w', 'H', 'moid_jup', 'condition_code']:
        df_neo[col] = pd.to_numeric(df_neo[col], errors='coerce')

    df_neo = df_neo.dropna(subset=columnas_clave)
    df_neo = df_neo[(df_neo['a'] > 0) & (df_neo['e'] >= 0) & (df_neo['e'] < 1)].reset_index(drop=True)
    print(f"Filtro completado: {len(df_neo)} registros NEO válidos.")

    catalogo_objetos_poo = []
    for _, fila in df_neo.iterrows():
        desig = str(fila.get('pdes', fila.get('full_name', 'Desconocido'))).strip()
        nombre = str(fila.get('full_name', 'Sin Nombre')).strip()
        clase_astro = str(fila.get('class', '')).upper()

        t_jup_val = fila['t_jup'] if 't_jup' in fila and pd.notna(fila['t_jup']) else None

        if 'COM' in clase_astro or float(fila['e']) >= 0.98:
            cuerpo = Cometa(
                designacion=desig, nombre=nombre, a=fila['a'], e=fila['e'],
                i=fila['i'], q=fila['q'], om=fila['om'], w=fila['w'],
                H=fila['H'], condition_code=fila['condition_code'],
                moid_jup=fila['moid_jup'], t_jup=t_jup_val
            )
        else:
            cuerpo = Asteroide(
                designacion=desig, nombre=nombre, a=fila['a'], e=fila['e'],
                i=fila['i'], q=fila['q'], om=fila['om'], w=fila['w'],
                H=fila['H'], condition_code=fila['condition_code'],
                moid_jup=fila['moid_jup'], t_jup=t_jup_val
            )
        catalogo_objetos_poo.append(cuerpo)
            

    print(f"Instanciación POO exitosa: {len(catalogo_objetos_poo)} cuerpos celestes en memoria.")
    return df_neo, catalogo_objetos_poo


class MotorAnalitico:
    """Motor predictivo desacoplado con ciclo de vida persistente (entrenamiento vs. inferencia)."""

    def __init__(self, rf=None, iforest=None, metricas=None, df_test=None, umbral_pha=0.70, umbral_vigilancia=0.40):
        self.umbral_pha = umbral_pha
        self.umbral_vigilancia = umbral_vigilancia
        self.features_rf = ['log10_a', 'e', 'i', 'q', 'sin_om', 'cos_om', 'sin_w', 'cos_w', 'H', 'moid_jup', 't_jup']
        self.features_if = ['log10_a', 'e', 'i', 'q', 'H']
        self.rf = rf
        self.iforest = iforest
        self.metricas = metricas or {}
        self.df_test = df_test

    @classmethod
    def entrenar_desde_catalogo(cls, df_catalogo, ruta_bundle='artefacto_motor_ml.joblib', test_size=0.20, umbral_pha=0.70, umbral_vigilancia=0.40):
        """Constructor de entrenamiento: ejecuta split estratificado, entrena, evalúa y serializa el bundle."""
        print("\n[ENTRENAMIENTO] Inicializando pipeline ML con Split Estratificado 80/20...")
        motor = cls(umbral_pha=umbral_pha, umbral_vigilancia=umbral_vigilancia)
        df_prep = motor._preparar_dataframe(df_catalogo)

        df_train, df_test = train_test_split(
            df_prep,
            test_size=test_size,
            stratify=df_prep['is_pha'],
            random_state=42
        )
        motor.df_test = df_test.copy()

        # 1. Random Forest (Radar PHA)
        motor.rf = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            class_weight='balanced',
            random_state=42,
            n_jobs=-1
        )
        motor.rf.fit(df_train[motor.features_rf], df_train['is_pha'])

        motor.metricas = motor._evaluar_modelos(df_test)
        motor._imprimir_reporte_validacion()

        # 2. Isolation Forest (Anomalías orbitales)
        df_train_confinado = df_train[df_train['condition_code'] <= 5]
        motor.iforest = IsolationForest(
            n_estimators=100,
            contamination=0.03,
            random_state=42,
            n_jobs=-1
        )
        motor.iforest.fit(df_train_confinado[motor.features_if])

        motor.guardar_bundle(ruta_bundle)
        return motor

    def guardar_bundle(self, ruta_bundle='artefacto_motor_ml.joblib'):
        """Serializa modelos + metadatos de contrato + métricas para evitar Training-Serving Skew."""
        bundle = {
            'rf': self.rf,
            'iforest': self.iforest,
            'features_rf': self.features_rf,
            'features_if': self.features_if,
            'umbral_pha': self.umbral_pha,
            'umbral_vigilancia': self.umbral_vigilancia,
            'metricas': self.metricas,
            'df_test': self.df_test,
            'sklearn_version': sklearn.__version__,
            'fecha_entrenamiento': datetime.now().isoformat()
        }
        joblib.dump(bundle, ruta_bundle)
        print(f"[PERSISTENCIA] Artefacto ML empaquetado y guardado en '{ruta_bundle}'.")

    @classmethod
    def desde_artefactos(cls, ruta_bundle='artefacto_motor_ml.joblib'):
        """Constructor de producción/inferencia: carga modelos preentrenados sin reentrenar."""
        ruta = Path(ruta_bundle)
        if not ruta.exists():
            raise FileNotFoundError(f"No se encontró el artefacto ML en '{ruta}'.")

        bundle = joblib.load(ruta)
        version_guardada = bundle.get('sklearn_version', 'desconocida')
        if version_guardada != sklearn.__version__:
            warnings.warn(
                f"Advertencia de compatibilidad: modelo entrenado con scikit-learn {version_guardada}, "
                f"entorno actual {sklearn.__version__}."
            )

        motor = cls(
            rf=bundle['rf'],
            iforest=bundle['iforest'],
            metricas=bundle.get('metricas', {}),
            df_test=bundle.get('df_test'),
            umbral_pha=bundle.get('umbral_pha', 0.70),
            umbral_vigilancia=bundle.get('umbral_vigilancia', 0.40)
        )
        motor.features_rf = bundle['features_rf']
        motor.features_if = bundle['features_if']
        print(f"[INFERENCIA] MotorAnalitico cargado desde '{ruta_bundle}' (entrenado: {bundle.get('fecha_entrenamiento', 'N/A')}).")
        return motor

    @classmethod
    def cargar_o_entrenar(cls, df_catalogo, ruta_bundle='artefacto_motor_ml.joblib', forzar_reentrenamiento=False):
        """Punto de entrada inteligente: reutiliza el artefacto si existe o entrena si es necesario."""
        if not forzar_reentrenamiento and Path(ruta_bundle).exists():
            return cls.desde_artefactos(ruta_bundle)
        return cls.entrenar_desde_catalogo(df_catalogo, ruta_bundle=ruta_bundle)
    
    @staticmethod
    def _preparar_dataframe(df):
        df_out = df.copy()
        df_out['is_pha'] = df_out['pha'].apply(lambda x: 1 if str(x).strip().upper() == 'Y' else 0)
        df_out['log10_a'] = np.log10(df_out['a'])
        df_out['sin_om'] = np.sin(np.radians(df_out['om']))
        df_out['cos_om'] = np.cos(np.radians(df_out['om']))
        df_out['sin_w'] = np.sin(np.radians(df_out['w']))
        df_out['cos_w'] = np.cos(np.radians(df_out['w']))
        df_out['condition_code'] = pd.to_numeric(df_out['condition_code'], errors='coerce').fillna(9)

        a_j = ObjetoAstronomico.SEMIEJE_JUPITER_UA
        a_j = ObjetoAstronomico.SEMIEJE_JUPITER_UA
        parametro_p = np.maximum(0.0, df_out['q'] * (1.0 + df_out['e']))
        t_jup_calculado = (
            (a_j / df_out['a'])
            + 2.0 * np.cos(np.radians(df_out['i'])) * np.sqrt(parametro_p / a_j)
        )

        if 't_jup' not in df_out.columns:
            df_out['t_jup'] = t_jup_calculado
        else:
            df_out['t_jup'] = pd.to_numeric(df_out['t_jup'], errors='coerce').fillna(t_jup_calculado)

        return df_out

    def _evaluar_modelos(self, df_test):
        X_test = df_test[self.features_rf]
        y_test = df_test['is_pha'].values

        y_prob = self.rf.predict_proba(X_test)[:, 1]
        y_pred_default = (y_prob >= 0.50).astype(int)
        y_pred_operativo = (y_prob >= self.umbral_pha).astype(int)

        reporte = classification_report(y_test, y_pred_operativo, output_dict=True, zero_division=0)
        return {
            'n_test': len(y_test),
            'pha_reales_test': int(y_test.sum()),
            'roc_auc': roc_auc_score(y_test, y_prob),
            'pr_auc': average_precision_score(y_test, y_prob),
            'matriz_confusion_operativa': confusion_matrix(y_test, y_pred_operativo),
            'matriz_confusion_05': confusion_matrix(y_test, y_pred_default),
            'precision_pha': reporte['1']['precision'],
            'recall_pha': reporte['1']['recall'],
            'f1_pha': reporte['1']['f1-score'],
            'y_test': y_test,
            'y_prob': y_prob,
        }

    def _imprimir_reporte_validacion(self):
        m = self.metricas
        print("\n" + "-" * 60)
        print(f"  VALIDACIÓN OUT-OF-SAMPLE (Test N={m['n_test']} | PHAs reales={m['pha_reales_test']})")
        print("-" * 60)
        print(f"  ROC-AUC Score : {m['roc_auc']:.4f}")
        print(f"  PR-AUC Score  : {m['pr_auc']:.4f}  <-- Métrica clave en clases desbalanceadas")
        print(f"  Umbral PHA    : >= {self.umbral_pha:.2f}")
        print(f"  Precision PHA : {m['precision_pha']:.4f} | Recall PHA: {m['recall_pha']:.4f} | F1: {m['f1_pha']:.4f}")
        print(f"  Matriz Confusión (umbral {self.umbral_pha}):\n{m['matriz_confusion_operativa']}")
        print("-" * 60)

    def analizar_cuerpo(self, cuerpo):
        """Inyecta predicciones directamente en los atributos POO de cualquier ObjetoAstronomico."""
        features = cuerpo.a_features()
        vec_rf = pd.DataFrame([[features[col] for col in self.features_rf]], columns=self.features_rf)
        prob = self.rf.predict_proba(vec_rf)[0][1]
        cuerpo.prob_pha = prob
        if prob >= self.umbral_pha:
            cuerpo.nivel_amenaza = "PHA"
        elif prob >= self.umbral_vigilancia:
            cuerpo.nivel_amenaza = "VIGILANCIA"
        else:
            cuerpo.nivel_amenaza = "BAJO"

        vec_if = pd.DataFrame([[features[col] for col in self.features_if]], columns=self.features_if)
        cuerpo.es_anomalo = bool(self.iforest.predict(vec_if)[0] == -1)
        cuerpo.score_anomalia = float(self.iforest.decision_function(vec_if)[0])

    def generar_graficas_diagnostico(self, df_datos):
        """Genera las gráficas analíticas de diagnóstico y validación del Machine Learning."""
        print("Abriendo gráficas diagnósticas de ML...")

        df_imp = pd.DataFrame({
            'Variable': self.features_rf,
            'Importancia': self.rf.feature_importances_
        }).sort_values(by='Importancia', ascending=False)

        plt.figure(figsize=(10, 6))
        sns.barplot(x='Importancia', y='Variable', hue='Variable', data=df_imp, palette='viridis', legend=False)
        plt.title('Importancia de Variables (Radar de Amenazas PHA)', fontsize=14)
        plt.xlabel('Peso en la decisión del modelo')
        plt.ylabel('Atributo Orbital')
        plt.tight_layout()
        plt.show(block=False)
        plt.pause(0.2)

        fig, (ax_cm, ax_pr) = plt.subplots(1, 2, figsize=(13, 5))
        sns.heatmap(
            self.metricas['matriz_confusion_operativa'],
            annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax_cm,
            xticklabels=['No PHA', 'PHA'], yticklabels=['No PHA', 'PHA']
        )
        ax_cm.set_title(f"Matriz de Confusión (Test | Umbral >= {self.umbral_pha})")
        ax_cm.set_xlabel("Predicción del Modelo")
        ax_cm.set_ylabel("Etiqueta Real NASA")

        prec, rec, _ = precision_recall_curve(self.metricas['y_test'], self.metricas['y_prob'])
        ax_pr.plot(rec, prec, color='#8e44ad', lw=2, label=f"PR-AUC = {self.metricas['pr_auc']:.3f}")
        ax_pr.set_title("Curva Precision-Recall (Out-of-Sample)")
        ax_pr.set_xlabel("Recall (Sensibilidad ante PHAs)")
        ax_pr.set_ylabel("Precision")
        ax_pr.legend(loc="lower left")
        ax_pr.grid(True, linestyle='--', alpha=0.5)
        plt.tight_layout()
        plt.show(block=False)
        plt.pause(0.2)

        df_grafica = self.df_test[self.df_test['condition_code'] <= 5].copy()
        df_grafica['prediccion'] = self.iforest.predict(df_grafica[self.features_if])

        normales = df_grafica[df_grafica['prediccion'] == 1]
        anomalos = df_grafica[df_grafica['prediccion'] == -1]

        plt.figure(figsize=(10, 6))
        plt.scatter(normales['e'], normales['i'], c='blue', alpha=0.3, label='Órbitas Normales (Test)', s=10)
        plt.scatter(anomalos['e'], anomalos['i'], c='red', marker='x', label='Anomalías Detectadas (Test)', s=30)
        plt.title('Detección de Anomalías Orbitales Out-of-Sample (Excentricidad vs Inclinación)', fontsize=14)
        plt.xlabel('Excentricidad (e)')
        plt.ylabel('Inclinación (i) en grados')
        plt.legend()
        plt.grid(True, linestyle='--', alpha=0.6)
        plt.tight_layout()
        plt.show(block=False)
        plt.pause(0.2)


def kepleriano_a_cartesiano(a, e, i_deg, om_deg, w_deg, n_puntos=180):
    """Convierte elementos orbitales keplerianos a coordenadas heliocéntricas (X, Y, Z) en UA."""
    if not (0 <= e < 1):
        raise ValueError(f"Excentricidad inválida e={e}. Debe cumplir 0 <= e < 1.")
    if a <= 0:
        raise ValueError(f"Semieje mayor inválido a={a}. Debe ser positivo.")

    i = np.radians(i_deg)
    Om = np.radians(om_deg)
    w = np.radians(w_deg)

    E = np.linspace(0, 2 * np.pi, n_puntos)
    x_orb = a * (np.cos(E) - e)
    y_orb = a * np.sqrt(1.0 - e**2) * np.sin(E)

    cO, sO = np.cos(Om), np.sin(Om)
    cw, sw = np.cos(w), np.sin(w)
    ci, si = np.cos(i), np.sin(i)

    R11 = cO * cw - sO * ci * sw
    R12 = -cO * sw - sO * ci * cw
    R21 = sO * cw + cO * ci * sw
    R22 = -sO * sw + cO * ci * cw
    R31 = si * sw
    R32 = si * cw

    X = R11 * x_orb + R12 * y_orb
    Y = R21 * x_orb + R22 * y_orb
    Z = R31 * x_orb + R32 * y_orb
    return X, Y, z_clean(Z)


def z_clean(Z):
    return np.where(np.abs(Z) < 1e-15, 0.0, Z)

class SimuladorPredictivoOrbital3D:
    """
    Motor de renderizado científico 3D enfocado exclusivamente en el vecindario Sol-Tierra
    y en los NEOs reales clasificados por MotorAnalitico (sin planetas extra ni colisiones ficticias).
    """

    ESTILOS_CATEGORIA = {
        "AMBOS":      {"color": "#FF00FF", "ancho": 4.0, "nombre": "PHA + Anomalía (Ambos)"},
        "PHA":        {"color": "#FF3C3C", "ancho": 3.0, "nombre": "Solo PHA (Alto Riesgo)"},
        "VIGILANCIA": {"color": "#FFA500", "ancho": 2.2, "nombre": "Vigilancia Media"},
        "ANOMALO":    {"color": "#00FFAA", "ancho": 3.0, "nombre": "Solo Órbita Anómala (IF)"},
        "BAJO":       {"color": "#2ECC71", "ancho": 1.6, "nombre": "Bajo Riesgo"},
    }

    def __init__(self, df_catalogo=None, epoch_ref_jd=2461200.5, fecha_base="2026-06-09"):
        self.epoch_ref_jd = float(epoch_ref_jd)
        self.fecha_base = datetime.strptime(fecha_base, "%Y-%m-%d")
        self._efemerides_nasa = {}

        if df_catalogo is not None and {"pdes", "epoch", "ma", "n"}.issubset(df_catalogo.columns):
            sub = df_catalogo[["pdes", "epoch", "ma", "n"]].dropna()
            for _, fila in sub.iterrows():
                self._efemerides_nasa[str(fila["pdes"]).strip()] = (
                    float(fila["epoch"]),
                    float(fila["ma"]),
                    float(fila["n"]),
                )

    @staticmethod
    def _resolver_kepler(M_rad, e, tol=1e-10, max_iter=50):
        """Resuelve M = E - e * sin(E) mediante Newton-Raphson para propagación temporal."""
        M = M_rad % (2.0 * np.pi)
        E = M if e < 0.8 else np.pi
        for _ in range(max_iter):
            f_val = E - e * np.sin(E) - M
            f_der = 1.0 - e * np.cos(E)
            delta = f_val / f_der
            E -= delta
            if abs(delta) < tol:
                break
        return E

    @classmethod
    def _kepler_a_xyz_instante(cls, a, e, i_deg, om_deg, w_deg, M_deg):
        """Calcula (X, Y, Z) en UA en un instante t dado."""
        E = cls._resolver_kepler(np.radians(M_deg), e)
        x_orb = a * (np.cos(E) - e)
        y_orb = a * np.sqrt(1.0 - e**2) * np.sin(E)

        i, Om, w = np.radians(i_deg), np.radians(om_deg), np.radians(w_deg)
        cO, sO = np.cos(Om), np.sin(Om)
        cw, sw = np.cos(w), np.sin(w)
        ci, si = np.cos(i), np.sin(i)

        R11 = cO * cw - sO * ci * sw
        R12 = -cO * sw - sO * ci * cw
        R21 = sO * cw + cO * ci * sw
        R22 = -sO * sw + cO * ci * cw
        R31 = si * sw
        R32 = si * cw

        return (
            float(R11 * x_orb + R12 * y_orb),
            float(R21 * x_orb + R22 * y_orb),
            float(R31 * x_orb + R32 * y_orb),
        )

    def _parametros_propagacion(self, cuerpo, indice_fallback):
        desig = str(cuerpo._designacion).strip()
        if desig in self._efemerides_nasa:
            ep_jd, ma_deg, n_deg_dia = self._efemerides_nasa[desig]
            M_ref = (ma_deg + n_deg_dia * (self.epoch_ref_jd - ep_jd)) % 360.0
            return M_ref, n_deg_dia
        n_kepler = 0.9856076686 / (cuerpo._a ** 1.5)
        M_ref = (indice_fallback * 41.0) % 360.0
        return M_ref, n_kepler

    @staticmethod
    def _clasificar_categoria_visual(cuerpo):
        if cuerpo.es_anomalo and cuerpo.nivel_amenaza == "PHA":
            return "AMBOS"
        if cuerpo.nivel_amenaza == "PHA":
            return "PHA"
        if cuerpo.es_anomalo:
            return "ANOMALO"
        if cuerpo.nivel_amenaza == "VIGILANCIA":
            return "VIGILANCIA"
        return "BAJO"

    def _seleccionar_muestra_balanceada(self, lista_objetos, motor_ml, pool_busqueda=1500, max_por_categoria=8):
        destacados_pdes = {"433", "99942", "101955", "1566", "1620"}
        grupos = {"AMBOS": [], "PHA": [], "ANOMALO": [], "VIGILANCIA": [], "BAJO": []}
        seleccion = []
        usados = set()

        for c in lista_objetos:
            if str(c._designacion).strip() in destacados_pdes and id(c) not in usados:
                motor_ml.analizar_cuerpo(c)
                seleccion.append(c)
                usados.add(id(c))

        for c in lista_objetos[:pool_busqueda]:
            if id(c) in usados:
                continue
            motor_ml.analizar_cuerpo(c)
            cat = self._clasificar_categoria_visual(c)
            if len(grupos[cat]) < max_por_categoria:
                grupos[cat].append(c)
                seleccion.append(c)
                usados.add(id(c))

            if all(len(v) >= max_por_categoria for v in grupos.values()):
                break

        return seleccion

    def _anomalia_media_tierra(self):
        """Calcula la anomalía media real (grados) de la Tierra en epoch_ref_jd respecto a J2000.0."""
        dias_desde_j2000 = self.epoch_ref_jd - 2451545.0
        return (357.527 + 0.9856091 * dias_desde_j2000) % 360.0

    @staticmethod
    def _generar_rejilla_polar_ecliptica(radios=(0.5, 1.0, 1.5, 2.0, 2.5), n_radios_angulares=12, n_pts=240):
        """Genera anillos concéntricos y 12 radios cada 30° sobre el plano de la eclíptica (Z = 0)."""
        xs, ys, zs = [], [], []
        theta = np.linspace(0, 2 * np.pi, n_pts)
        for r in radios:
            xs.extend((r * np.cos(theta)).tolist() + [None])
            ys.extend((r * np.sin(theta)).tolist() + [None])
            zs.extend([0.0] * n_pts + [None])

        r_max = max(radios)
        for k in range(n_radios_angulares):
            ang = 2 * np.pi * k / n_radios_angulares
            xs.extend([0.0, r_max * np.cos(ang), None])
            ys.extend([0.0, r_max * np.sin(ang), None])
            zs.extend([0.0, 0.0, None])
        return xs, ys, zs

    @staticmethod
    def _generar_campo_estelar(n_estrellas=260, r_min=2.65, r_max=3.30, seed=42):
        """Genera estrellas dentro del volumen visible de la escena para evitar recorte."""
        rng = np.random.default_rng(seed)
        u = rng.uniform(-1.0, 1.0, n_estrellas)
        phi = rng.uniform(0.0, 2.0 * np.pi, n_estrellas)
        radios = rng.uniform(r_min, r_max, n_estrellas)
        sin_theta = np.sqrt(1.0 - u ** 2)
        xs = radios * sin_theta * np.cos(phi)
        ys = radios * sin_theta * np.sin(phi)
        zs = radios * u * 0.65 
        return xs, ys, zs

    @staticmethod
    def _guardar_html_estilizado(fig, ruta_html):
        """Exporta el HTML e intercepta el resaltado blanco (#f4faff) de Plotly en tiempo real."""
        html_str = fig.to_html(include_plotlyjs=True, full_html=True)
        inyeccion_hud = """
        <style>
            body { margin: 0; background-color: #03060C; overflow: hidden; }
            [class*="updatemenu"] .updatemenu-dropdown-button-group {
                background-color: #081020 !important;
                border: 1px solid rgba(0, 212, 255, 0.55) !important;
                box-shadow: 0 10px 28px rgba(0, 0, 0, 0.90) !important;
                scrollbar-width: thin;
                scrollbar-color: #00BFFF #081020;
            }
            [class*="updatemenu"] .updatemenu-dropdown-button-group::-webkit-scrollbar { width: 6px; }
            [class*="updatemenu"] .updatemenu-dropdown-button-group::-webkit-scrollbar-track { background: #081020; }
            [class*="updatemenu"] .updatemenu-dropdown-button-group::-webkit-scrollbar-thumb {
                background-color: rgba(0, 191, 255, 0.60);
                border-radius: 3px;
            }
            [class*="updatemenu"] text { fill: #E6F1FF !important; }
        </style>
        <script>
            document.addEventListener("DOMContentLoaded", function () {
                const corregirColoresMenu = () => {
                    document.querySelectorAll('[class*="updatemenu"] rect').forEach((rect) => {
                        const fillAttr = (rect.getAttribute('fill') || '').toLowerCase();
                        const fillStyle = (rect.style.fill || '').toLowerCase();
                        if (fillAttr === '#f4faff' || fillStyle.includes('244, 250, 255') || fillStyle === '#f4faff') {
                            rect.setAttribute('fill', '#16325C');
                            rect.style.fill = '#16325C';
                            rect.setAttribute('stroke', '#00E5FF');
                            rect.style.stroke = '#00E5FF';
                        }
                    });
                };
                const observer = new MutationObserver(corregirColoresMenu);
                observer.observe(document.body, {
                    childList: true,
                    subtree: true,
                    attributes: true,
                    attributeFilter: ['fill', 'style']
                });
                corregirColoresMenu();
            });
        </script>
        """
        html_str = html_str.replace("</body>", f"{inyeccion_hud}\n</body>")
        ruta_final = Path(ruta_html).resolve()
        ruta_final.write_text(html_str, encoding="utf-8")
        return ruta_final

    def renderizar(
        self,
        lista_objetos,
        motor_ml,
        dias_simulacion=360,
        paso_dias=15,
        guardar_html="simulador_neos_3d.html",
        mostrar_navegador=True,
        credito_superior="<b>VELYRA</b> · Arquitectura ML & POO | PyDay 2026"
    ):
        print("Construyendo Simulador 3D estilo NASA Eyes enfocado en el vecindario Sol-Tierra...")
        neos_sel = self._seleccionar_muestra_balanceada(lista_objetos, motor_ml)
        if not neos_sel:
            print("Aviso: No hay NEOs disponibles para renderizar.")
            return None

        destacados_pdes = {"433", "99942", "101955", "1566", "1620"}

        tierra = dict(a=1.0000, e=0.0167, i=0.00, om=0.0, w=102.94, M0=self._anomalia_media_tierra(), n=0.9856091)
        venus = dict(a=0.7233, e=0.0068, i=3.39, om=76.68, w=54.88)
        marte = dict(a=1.5237, e=0.0934, i=1.85, om=49.56, w=286.50)

        neos_prop = [(c, *self._parametros_propagacion(c, idx)) for idx, c in enumerate(neos_sel)]
        pasos_dt = list(range(0, dias_simulacion + 1, paso_dias))

        fig = go.Figure()
        categorias_trazas = []

        sx1, sy1, sz1 = self._generar_campo_estelar(n_estrellas=260, r_min=2.65, r_max=3.30, seed=42)
        fig.add_trace(go.Scatter3d(
            x=sx1, y=sy1, z=sz1,
            mode="markers",
            marker=dict(size=1.5, color="rgba(210, 230, 255, 0.55)"),
            showlegend=False,
            hoverinfo="skip"
        ))
        categorias_trazas.append(("SISTEMA", None))

        sx2, sy2, sz2 = self._generar_campo_estelar(n_estrellas=55, r_min=2.70, r_max=3.30, seed=99)
        fig.add_trace(go.Scatter3d(
            x=sx2, y=sy2, z=sz2,
            mode="markers",
            marker=dict(size=2.6, color="rgba(255, 244, 214, 0.78)"),
            showlegend=False,
            hoverinfo="skip"
        ))
        categorias_trazas.append(("SISTEMA", None))

        r_disc = np.linspace(0.0, 2.5, 16)
        th_disc = np.linspace(0.0, 2 * np.pi, 72)
        RR, TT = np.meshgrid(r_disc, th_disc)
        fig.add_trace(go.Surface(
            x=RR * np.cos(TT),
            y=RR * np.sin(TT),
            z=np.zeros_like(RR),
            colorscale=[[0, "rgba(0, 160, 255, 0.045)"], [1, "rgba(0, 160, 255, 0.045)"]],
            showscale=False,
            hoverinfo="skip"
        ))
        categorias_trazas.append(("SISTEMA", None))

        rx, ry, rz = self._generar_rejilla_polar_ecliptica(radios=(0.5, 1.0, 1.5, 2.0, 2.5), n_radios_angulares=12)
        fig.add_trace(go.Scatter3d(
            x=rx, y=ry, z=rz,
            mode="lines",
            line=dict(color="rgba(0, 191, 255, 0.16)", width=1.2),
            showlegend=False,
            hoverinfo="skip"
        ))
        categorias_trazas.append(("SISTEMA", None))

        fig.add_trace(go.Scatter3d(
            x=[0.0, 0.0, 0.0, 0.0],
            y=[0.5, 1.5, 2.0, 2.5],
            z=[0.0, 0.0, 0.0, 0.0],
            mode="text",
            text=["0.5 UA", "1.5 UA", "2.0 UA", "2.5 UA"],
            textposition="middle center",
            textfont=dict(color="rgba(130, 195, 245, 0.55)", size=9, family="Consolas, monospace"),
            showlegend=False,
            hoverinfo="skip"
        ))
        categorias_trazas.append(("SISTEMA", None))

        fig.add_trace(go.Scatter3d(
            x=[0.0, 2.65], y=[0.0, 0.0], z=[0.0, 0.0],
            mode="lines+text",
            text=["", "♈ +X (0°)"],
            textposition="middle right",
            textfont=dict(color="rgba(170, 210, 255, 0.60)", size=9.5, family="Consolas, monospace"),
            line=dict(color="rgba(170, 210, 255, 0.35)", width=1.6, dash="dot"),
            showlegend=False,
            hoverinfo="skip"
        ))
        categorias_trazas.append(("SISTEMA", None))

        fig.add_trace(go.Scatter3d(
            x=[0.0], y=[0.0], z=[0.0],
            mode="markers",
            marker=dict(size=24, color="rgba(255, 185, 0, 0.24)"),
            showlegend=False,
            hoverinfo="skip"
        ))
        categorias_trazas.append(("SISTEMA", None))

        fig.add_trace(go.Scatter3d(
            x=[0.0], y=[0.0], z=[0.0],
            mode="markers+text",
            text=["SOL"],
            textposition="top center",
            textfont=dict(color="#FFE066", size=11, family="Arial Black"),
            marker=dict(size=8.5, color="#FFF8D6", line=dict(color="#FF9E00", width=2.5)),
            name="Sol (0, 0, 0 UA)",
            hovertemplate="<b>Sol</b><br>Centro Heliocéntrico (0.00 UA)<extra></extra>"
        ))
        categorias_trazas.append(("SISTEMA", None))

        for nombre_ref, datos_ref, color_ref in [
            ("Venus (0.72 UA)", venus, "rgba(255, 209, 102, 0.32)"),
            ("Marte (1.52 UA)", marte, "rgba(239, 71, 111, 0.32)")
        ]:
            xr, yr, zr = kepleriano_a_cartesiano(
                datos_ref["a"], datos_ref["e"], datos_ref["i"], datos_ref["om"], datos_ref["w"], n_puntos=240
            )
            fig.add_trace(go.Scatter3d(
                x=xr, y=yr, z=zr,
                mode="lines",
                line=dict(color=color_ref, width=1.6, dash="dash"),
                name=nombre_ref,
                hovertemplate=f"<b>Órbita de {nombre_ref}</b><br>Referencia Sistema Solar Interior<extra></extra>"
            ))
            categorias_trazas.append(("SISTEMA", None))

        xt_orb, yt_orb, zt_orb = kepleriano_a_cartesiano(
            tierra["a"], tierra["e"], tierra["i"], tierra["om"], tierra["w"], n_puntos=360
        )
        fig.add_trace(go.Scatter3d(
            x=xt_orb, y=yt_orb, z=zt_orb,
            mode="lines",
            line=dict(color="#00D4FF", width=3.2),
            name="Órbita Terrestre (1.00 UA)",
            hovertemplate="<b>Órbita de la Tierra</b><br>Semieje mayor: 1.00 UA | e: 0.0167<extra></extra>"
        ))
        categorias_trazas.append(("SISTEMA", None))

        idx_tierra_dinamico = len(fig.data)
        xt0, yt0, zt0 = self._kepler_a_xyz_instante(
            tierra["a"], tierra["e"], tierra["i"], tierra["om"], tierra["w"], tierra["M0"]
        )
        fig.add_trace(go.Scatter3d(
            x=[xt0], y=[yt0], z=[zt0],
            mode="markers+text",
            text=["TIERRA"],
            textposition="top center",
            textfont=dict(color="#4CC9F0", size=10.5, family="Arial Black"),
            marker=dict(size=7, color="#0096C7", line=dict(color="#FFFFFF", width=2)),
            name="Planeta Tierra",
            hovertemplate=(
                f"<b>Planeta Tierra</b><br>Fecha: {self.fecha_base.strftime('%Y-%m-%d')} (+0 d)<br>"
                f"Distancia al Sol: {np.sqrt(xt0**2 + yt0**2 + zt0**2):.3f} UA<extra></extra>"
            )
        ))
        categorias_trazas.append(("SISTEMA", None))

        indices_dinamicos = [idx_tierra_dinamico]
        leyenda_registrada = {k: False for k in self.ESTILOS_CATEGORIA}

        for idx, (c, M0, n_dia) in enumerate(neos_prop):
            cat = self._clasificar_categoria_visual(c)
            est = self.ESTILOS_CATEGORIA[cat]
            nombre_limpio = str(c._nombre).strip()
            es_destacado = str(c._designacion).strip() in destacados_pdes
            diam_km = c.calcular_propiedad()

            X_orb, Y_orb, Z_orb = kepleriano_a_cartesiano(c._a, c._e, c._i, c._om, c._w, n_puntos=360)
            mostrar_leyenda = not leyenda_registrada[cat]
            if mostrar_leyenda:
                leyenda_registrada[cat] = True

            fig.add_trace(go.Scatter3d(
                x=X_orb, y=Y_orb, z=Z_orb,
                mode="lines",
                line=dict(color=est["color"], width=est["ancho"]),
                opacity=0.78,
                name=est["nombre"],
                legendgroup=cat,
                showlegend=mostrar_leyenda,
                hoverinfo="skip"
            ))
            categorias_trazas.append((cat, idx))

            xn0, yn0, zn0 = self._kepler_a_xyz_instante(c._a, c._e, c._i, c._om, c._w, M0)
            d_tierra = np.sqrt((xn0 - xt0)**2 + (yn0 - yt0)**2 + (zn0 - zt0)**2)

            idx_stem = len(fig.data)
            fig.add_trace(go.Scatter3d(
                x=[xn0, xn0], y=[yn0, yn0], z=[zn0, 0.0],
                mode="lines",
                line=dict(color=est["color"], width=1.2, dash="dot"),
                opacity=0.45,
                legendgroup=cat,
                showlegend=False,
                hoverinfo="skip"
            ))
            categorias_trazas.append((cat, idx))
            indices_dinamicos.append(idx_stem)

            etiqueta_corta = nombre_limpio.split("(")[-1].replace(")", "").strip() if "(" in nombre_limpio else nombre_limpio
            hover_t0 = (
                f"<b>{nombre_limpio}</b> ({type(c).__name__})<br>"
                f"Fecha: {self.fecha_base.strftime('%Y-%m-%d')} (+0 d)<br>"
                f"Clasificación RF: <b>{c.nivel_amenaza}</b> ({c.prob_pha:.1%})<br>"
                f"Anomalía IF: <b>{'Sí' if c.es_anomalo else 'No'}</b> (Score: {c.score_anomalia:.3f})<br>"
                f"Dist. a la Tierra: {d_tierra:.3f} UA | Elevación Z: {zn0:+.3f} UA<br>"
                f"Diámetro est.: {diam_km} km | a: {c._a:.2f} UA | e: {c._e:.2f} | i: {c._i:.1f}°"
            )

            idx_marcador = len(fig.data)
            fig.add_trace(go.Scatter3d(
                x=[xn0], y=[yn0], z=[zn0],
                mode="markers+text" if es_destacado else "markers",
                text=[etiqueta_corta] if es_destacado else None,
                textposition="top right",
                textfont=dict(color="#E6F1FF", size=9.5, family="Consolas, monospace"),
                marker=dict(
                    size=7.0 if c.es_anomalo else 5.0,
                    color=est["color"],
                    symbol="diamond" if c.es_anomalo else "circle",
                    line=dict(color="#FFFFFF", width=1.3 if c.es_anomalo else 0.6)
                ),
                name=nombre_limpio,
                legendgroup=cat,
                showlegend=False,
                hovertext=[hover_t0],
                hoverinfo="text"
            ))
            categorias_trazas.append((cat, idx))
            indices_dinamicos.append(idx_marcador)

        frames = []
        pasos_slider = []

        for dt in pasos_dt:
            fecha_str = (self.fecha_base + timedelta(days=dt)).strftime("%Y-%m-%d")
            frame_id = f"snap_{dt}"

            xt, yt, zt = self._kepler_a_xyz_instante(
                tierra["a"], tierra["e"], tierra["i"], tierra["om"], tierra["w"],
                tierra["M0"] + tierra["n"] * dt
            )

            datos_frame = [
                go.Scatter3d(
                    x=[xt], y=[yt], z=[zt],
                    hovertemplate=(
                        f"<b>Planeta Tierra</b><br>Fecha: {fecha_str} (+{dt} d)<br>"
                        f"Distancia al Sol: {np.sqrt(xt**2 + yt**2 + zt**2):.3f} UA<extra></extra>"
                    )
                )
            ]

            for c, M0, n_dia in neos_prop:
                nombre_limpio = str(c._nombre).strip()
                diam_km = c.calcular_propiedad()
                xn, yn, zn = self._kepler_a_xyz_instante(c._a, c._e, c._i, c._om, c._w, M0 + n_dia * dt)
                d_tierra = np.sqrt((xn - xt)**2 + (yn - yt)**2 + (zn - zt)**2)

                hover_dt = (
                    f"<b>{nombre_limpio}</b> ({type(c).__name__})<br>"
                    f"Fecha: {fecha_str} (+{dt} d)<br>"
                    f"Clasificación RF: <b>{c.nivel_amenaza}</b> ({c.prob_pha:.1%})<br>"
                    f"Anomalía IF: <b>{'Sí' if c.es_anomalo else 'No'}</b> (Score: {c.score_anomalia:.3f})<br>"
                    f"Dist. a la Tierra: {d_tierra:.3f} UA | Elevación Z: {zn:+.3f} UA<br>"
                    f"Diámetro est.: {diam_km} km | a: {c._a:.2f} UA | e: {c._e:.2f} | i: {c._i:.1f}°"
                )
                datos_frame.append(go.Scatter3d(x=[xn, xn], y=[yn, yn], z=[zn, 0.0]))
                datos_frame.append(go.Scatter3d(x=[xn], y=[yn], z=[zn], hovertext=[hover_dt]))

            frames.append(go.Frame(data=datos_frame, traces=indices_dinamicos, name=frame_id))
            pasos_slider.append(dict(
                method="animate",
                args=[[frame_id], dict(mode="immediate", frame=dict(duration=100, redraw=True), transition=dict(duration=0))],
                label=f"+{dt}d"
            ))

        fig.frames = frames

        def _mascara_categoria(cats_permitidas):
            return [cat in ("SISTEMA", *cats_permitidas) for cat, _ in categorias_trazas]

        vis_ambos = _mascara_categoria({"AMBOS"})
        vis_pha = _mascara_categoria({"AMBOS", "PHA"})
        vis_anomalo = _mascara_categoria({"AMBOS", "ANOMALO"})
        vis_vigilancia = _mascara_categoria({"VIGILANCIA"})
        vis_todos = [True for _ in categorias_trazas]

        botones_filtro = [
            dict(label="Ambas (PHA + Anomalía)", method="update", args=[{"visible": vis_ambos}]),
            dict(label="Solo PHAs (Alto Riesgo)", method="update", args=[{"visible": vis_pha}]),
            dict(label="Solo Órbitas Anómalas (IF)", method="update", args=[{"visible": vis_anomalo}]),
            dict(label="Solo Vigilancia Media", method="update", args=[{"visible": vis_vigilancia}]),
            dict(label="Ver Todos los NEOs", method="update", args=[{"visible": vis_todos}]),
        ]

        for idx_obj, (c, _, _) in enumerate(neos_prop):
            vis_ind = [cat == "SISTEMA" or idx_traza == idx_obj for cat, idx_traza in categorias_trazas]
            botones_filtro.append(dict(
                label=f"NEO: {str(c._nombre).strip()} [{c.nivel_amenaza}]",
                method="update",
                args=[{"visible": vis_ind}]
            ))

        eje_oculto = dict(visible=False, showgrid=False, zeroline=False, showbackground=False)

        fig.update_layout(
            template="plotly_dark",
            title=dict(
                text=(
                    "<b>Enfoque Orbital Terrestre (1.00 UA):</b> Clasificación ML y Propagación Temporal de NEOs"
                    "<br><span style='font-size:11px; color:#7F9EB2;'>Escala heliocéntrica 1:1 en Unidades Astronómicas (UA) · Propagación Kepleriana J2000</span>"
                ),
                x=0.5, y=0.975,
                font=dict(family="Segoe UI, Arial, sans-serif", size=15, color="#F0F4F8")
            ),
            paper_bgcolor="#03060C",
            plot_bgcolor="#03060C",
            font=dict(family="Segoe UI, Arial, sans-serif", color="#E6F1FF"),
            annotations=[
                dict(
                    text=credito_superior,
                    x=0.985, y=0.955,
                    xref="paper", yref="paper",
                    xanchor="right", yanchor="top",
                    showarrow=False,
                    font=dict(family="Consolas, monospace", size=11, color="#00E5FF"),
                    bgcolor="rgba(10, 17, 32, 0.90)",
                    bordercolor="rgba(0, 212, 255, 0.45)",
                    borderwidth=1,
                    borderpad=6
                )
            ],
            updatemenus=[
                dict(
                    type="dropdown",
                    direction="down",
                    active=0,
                    x=0.015, y=0.955,
                    xanchor="left", yanchor="top",
                    bgcolor="#0B1528",
                    bordercolor="rgba(0, 212, 255, 0.55)",
                    font=dict(color="#E6F1FF", size=11),
                    buttons=botones_filtro
                ),
                dict(
                    type="buttons",
                    direction="left",
                    active=-1,
                    x=0.015, y=0.025,
                    xanchor="left", yanchor="bottom",
                    bgcolor="#0B1528",
                    bordercolor="rgba(0, 212, 255, 0.45)",
                    font=dict(color="#E6F1FF", size=11),
                    showactive=False,
                    buttons=[
                        dict(label="▶ Play", method="animate",
                            args=[None, dict(frame=dict(duration=120, redraw=True), fromcurrent=True, transition=dict(duration=0))]),
                        dict(label="⏸ Pausa", method="animate",
                            args=[[None], dict(frame=dict(duration=0, redraw=False), mode="immediate", transition=dict(duration=0))])
                    ]
                )
            ],
            sliders=[dict(
                active=0,
                currentvalue=dict(prefix="Propagación: ", visible=True, xanchor="right", font=dict(size=11, color="#7F9EB2")),
                pad=dict(t=8, b=4),
                x=0.14, len=0.84,
                y=0.02, yanchor="bottom",
                bgcolor="rgba(255,255,255,0.12)",
                activebgcolor="#00BFFF",
                font=dict(size=10, color="#7F9EB2"),
                steps=pasos_slider
            )],
            scene=dict(
                domain=dict(x=[0.0, 1.0], y=[0.08, 0.92]),
                xaxis=dict(range=[-3.4, 3.4], **eje_oculto),
                yaxis=dict(range=[-3.4, 3.4], **eje_oculto),
                zaxis=dict(range=[-2.2, 2.2], **eje_oculto),
                aspectmode="manual",
                aspectratio=dict(x=1.15, y=1.15, z=0.75),
                camera=dict(
                    eye=dict(x=0.95, y=-1.05, z=0.65),
                    center=dict(x=0.0, y=0.0, z=0.0)
                )
            ),
            legend=dict(
                title=dict(text="<b>Referencias Sistema & ML</b>", font=dict(size=11, color="#00E5FF")),
                yanchor="top", y=0.87,
                xanchor="left", x=0.015,
                bgcolor="rgba(10, 17, 32, 0.85)",
                bordercolor="rgba(0, 212, 255, 0.25)",
                borderwidth=1,
                font=dict(size=10.5, color="#E6F1FF")
            ),
            margin=dict(l=0, r=0, b=0, t=55)
        )

        for trace, visible in zip(fig.data, vis_ambos):
            trace.visible = visible

        ruta_guardada = None
        if guardar_html:
            ruta_guardada = self._guardar_html_estilizado(fig, guardar_html)

        if mostrar_navegador:
            if ruta_guardada is not None:
                webbrowser.open(ruta_guardada.as_uri())
            else:
                fig.show()

        return fig


def ejecutar_demo_polimorfica():
    print("-" * 70)
    print("  PROYECTO 4 POO - DEMOSTRACIÓN DE ESQUELETO POO Y POLIMORFISMO")
    print("-" * 70)

    apophis = Asteroide("99942", "Apophis", 0.922, 0.191, 3.34, 0.746, 126.6, 126.4, 19.7, 0, 0.3)
    bennu = Asteroide("101955", "Bennu", 1.126, 0.204, 6.03, 0.897, 2.06, 66.2, 20.9, 0, 0.2)
    halley = Cometa("1P", "Halley", 17.8, 0.967, 162.3, 0.586, 58.42, 111.33, 4.0, 0, 0.9, True)
    encke = Cometa("2P", "Encke", 2.22, 0.848, 11.78, 0.336, 334.6, 186.5, 9.3, 0, 0.5, True)

    sistema = SistemaPlanetario("Sistema Solar")
    for c in [apophis, bennu, halley, encke]:
        sistema.agregar_cuerpo(c)
    sistema.crear_planeta("Tierra")

    obs1 = Observacion(fecha="2024-03-15", telescopio="Hubble")
    obs1.asociar_a_objeto(apophis)

    cuerpos = [apophis, bennu, halley, encke]
    for idx, cuerpo in enumerate(cuerpos, start=1):
        print(f"\n--- Cuerpo {idx}: {cuerpo._nombre} ({type(cuerpo).__name__}) ---")
        print(f"  calcular_propiedad() -> {cuerpo.calcular_propiedad()} km")
        if isinstance(cuerpo, Cometa):
            print(f"  calcular_periodo_orbital() -> {cuerpo.calcular_periodo_orbital()} años")

    print("\n--- Prueba de Encapsulamiento ---")
    try:
        apophis.e = 1.5
    except ValueError as err:
        print(f"  Bloqueado e=1.5 correctamente: {err}")


# ==============================================================================
# FASE 3: PRUEBAS AUTOMATIZADAS QA
# ==============================================================================

class TestExploradorAstronomico(unittest.TestCase):
    def setUp(self):
        self.asteroide_valido = Asteroide("101955", "Bennu", 1.126, 0.203, 6.03, 0.897, 2.06, 66.2, 20.9, 0, 0.2)

    def test_01_creacion_asteroide_valida(self):
        ast = Asteroide("99942", "Apophis", 0.922, 0.191, 3.33, 0.746, 126.6, 126.4, 19.7, 0, 0.3)
        self.assertEqual(ast._nombre, "Apophis")

    def test_02_asociacion_observacion_valida(self):
        obs = Observacion("2026-10-08", "James Webb")
        obs.asociar_a_objeto(self.asteroide_valido)
        self.assertIn(obs, self.asteroide_valido._observaciones)

    def test_03_excentricidad_menor_a_cero(self):
        with self.assertRaisesRegex(ValueError, "0 <= e < 1"):
            Asteroide("Test", "Test", 1.0, -0.1, 5.0, 0.5, 0, 0, 20.0, 0, 0.1)

    def test_04_excentricidad_mayor_a_uno_asteroide(self):
        with self.assertRaisesRegex(ValueError, "0 <= e < 1"):
            Asteroide("Test", "Test", 1.0, 1.5, 5.0, 0.5, 0, 0, 20.0, 0, 0.1)

    def test_05_semieje_mayor_cero(self):
        with self.assertRaisesRegex(ValueError, "debe ser positivo"):
            Asteroide("Test", "Test", 0.0, 0.5, 5.0, 0.5, 0, 0, 20.0, 0, 0.1)

    def test_06_semieje_mayor_negativo(self):
        with self.assertRaisesRegex(ValueError, "debe ser positivo"):
            Asteroide("Test", "Test", -2.5, 0.5, 5.0, 0.5, 0, 0, 20.0, 0, 0.1)

    def test_07_polimorfismo_diametro_distinto(self):
        ast = Asteroide("1", "A", 1.0, 0.2, 5.0, 0.8, 0, 0, 20.0, 0, 0.1)
        com = Cometa("2", "C", 2.0, 0.8, 15.0, 0.4, 0, 0, 20.0, 0, 0.1)
        self.assertNotEqual(ast.calcular_propiedad(), com.calcular_propiedad())

    def test_08_periodo_orbital_kepler(self):
        com = Cometa("3", "KeplerTest", 4.0, 0.5, 10.0, 2.0, 0, 0, 15.0, 0)
        self.assertEqual(com.calcular_periodo_orbital(), 8.0)

    def test_09_composicion_planetas(self):
        sis = SistemaPlanetario("Prueba")
        sis.crear_planeta("Tierra")
        sis.destruir_planeta("Tierra")
        self.assertEqual(len(sis.planetas), 0)

    def test_10_features_ml_completas(self):
        feats = self.asteroide_valido.a_features()
        for clave in ['log10_a', 'e', 'i', 'q', 'sin_om', 'cos_om', 'sin_w', 'cos_w', 'H', 'moid_jup', 't_jup']:
            self.assertIn(clave, feats)

    def test_11_polimorfismo_cometa_hiperbolico(self):
        com_hip = Cometa("C/2026", "HiperbolicoTest", 15.0, 1.05, 45.0, 1.2, 10.0, 20.0, 12.0, 0)
        self.assertEqual(com_hip.e, 1.05)
        self.assertEqual(com_hip.calcular_periodo_orbital(), float('inf'))

    def test_12_calculo_fisico_tisserand(self):
        self.assertGreater(self.asteroide_valido._t_jup, 5.0)
        self.assertLess(self.asteroide_valido._t_jup, 6.0)


def ejecutar_suite_qa():
    print("\n" + "=" * 70)
    print("  EJECUTANDO SUITE DE PRUEBAS UNITARIAS (QA)")
    print("=" * 70)
    suite = unittest.TestLoader().loadTestsFromTestCase(TestExploradorAstronomico)

    test_names = [test._testMethodName for test in suite]
    resultado = unittest.TextTestRunner(verbosity=2).run(suite)

    nombres_fallidos = {test._testMethodName for test, _ in resultado.failures}
    nombres_errores = {test._testMethodName for test, _ in resultado.errors}

    estados = []
    colores_estado = []
    for nombre in test_names:
        if nombre in nombres_fallidos:
            estados.append("[X] Falló")
            colores_estado.append('#e74c3c')
        elif nombre in nombres_errores:
            estados.append("[!] Error")
            colores_estado.append('#e67e22')
        else:
            estados.append("[OK] Pasó")
            colores_estado.append('#27ae60')

    total = len(test_names)
    fallidos = len(nombres_fallidos) + len(nombres_errores)
    pasados = total - fallidos

    fig, (ax_tabla, ax_grafico) = plt.subplots(1, 2, figsize=(15, 6.5), gridspec_kw={'width_ratios': [2.2, 1]})
    fig.suptitle('Reporte de Calidad (QA) - Capa A, Física Orbital y Contrato ML', fontsize=15, fontweight='bold', color='#2c3e50')

    ax_tabla.axis('off')
    datos_tabla = [
        [f"P{i+1:02d}", nombre.replace("test_", "").replace("_", " ").title(), estado]
        for i, (nombre, estado) in enumerate(zip(test_names, estados))
    ]
    tabla = ax_tabla.table(cellText=datos_tabla, colLabels=['ID', 'Caso de Prueba Evaluado', 'Estado'], loc='center', cellLoc='left')
    tabla.auto_set_font_size(False)
    tabla.set_fontsize(9.5)
    tabla.scale(1, 1.55)

    for (fila, columna), celda in tabla.get_celld().items():
        celda.set_edgecolor('#bdc3c7')
        if fila == 0:
            celda.set_text_props(weight='bold', color='white', ha='center')
            celda.set_facecolor('#34495e')
        else:
            if columna == 2:
                celda.set_text_props(color=colores_estado[fila-1], weight='bold', ha='center')
            if columna == 0:
                celda.set_text_props(weight='bold', ha='center')
                celda.set_facecolor('#ecf0f1')

    if fallidos == 0:
        valores_pie = [pasados]
        etiquetas_pie = [f'Pasadas ({pasados}/{total})']
        colores_pie = ['#2ecc71']
        explode_pie = (0.05,)
    else:
        valores_pie = [pasados, fallidos]
        etiquetas_pie = [f'Pasadas ({pasados})', f'Fallidas/Error ({fallidos})']
        colores_pie = ['#2ecc71', '#e74c3c']
        explode_pie = (0.05, 0.08)

    ax_grafico.pie(
        valores_pie,
        labels=etiquetas_pie,
        colors=colores_pie,
        autopct='%1.0f%%', startangle=90,
        textprops={'fontsize': 11, 'weight': 'bold'},
        explode=explode_pie, shadow=True
    )
    ax_grafico.set_title('Tasa de Éxito QA', fontweight='bold', color='#34495e', pad=15)

    plt.tight_layout(rect=[0, 0.03, 1, 0.95])
    plt.show(block=False)
    plt.pause(0.2)


# ==============================================================================
# PUNTO DE ENTRADA PRINCIPAL
# ==============================================================================
def parsear_argumentos():
    parser = argparse.ArgumentParser(description="VELYRA: Arquitectura ML y Simulación Orbital 3D con POO.")
    parser.add_argument("--csv", type=str, default=None, help="Ruta al CSV del catálogo NASA JPL SBDB.")
    parser.add_argument("--bundle", type=str, default="artefacto_motor_ml.joblib", help="Ruta del artefacto ML (.joblib).")
    parser.add_argument("--reentrenar", action="store_true", help="Fuerza el reentrenamiento desde cero.")
    parser.add_argument("--solo-qa", action="store_true", help="Ejecuta solo la demo POO y pruebas unitarias.")
    parser.add_argument("--headless", action="store_true", help="Genera el HTML 3D sin abrir ventanas gráficas.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parsear_argumentos()

    ejecutar_demo_polimorfica()

    if not args.solo_qa:
        df_neo, catalogo_objetos_poo = cargar_catalogo_nasa(args.csv)
        if df_neo is not None and len(catalogo_objetos_poo) > 0:
            motor_ml = MotorAnalitico.cargar_o_entrenar(
                df_neo,
                ruta_bundle=args.bundle,
                forzar_reentrenamiento=args.reentrenar
            )
            if not args.headless:
                motor_ml.generar_graficas_diagnostico(df_neo)

            simulador_3d = SimuladorPredictivoOrbital3D(
                df_catalogo=df_neo,
                epoch_ref_jd=2461200.5,
                fecha_base="2026-06-09"
            )
            simulador_3d.renderizar(
                catalogo_objetos_poo,
                motor_ml,
                dias_simulacion=360,
                paso_dias=15,
                mostrar_navegador=not args.headless
            )

    ejecutar_suite_qa()

    if not args.headless:
        print("\nTodas las gráficas y el simulador 3D están abiertos. Cierra las ventanas al finalizar.")
        plt.show()


