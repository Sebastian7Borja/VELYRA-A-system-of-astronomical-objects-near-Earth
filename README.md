# VELYRA — Arquitectura ML, POO y Simulación Orbital 3D (NEOs)

Sistema en Python para el triaje automatizado, clasificación de riesgo y visualización heliocéntrica 3D de **Objetos Cercanos a la Tierra (NEOs)** a partir del catálogo oficial **NASA JPL Small-Body Database (SBDB)**.

> Presentado en **PyDay Lima 2026 (UTEC)** — *«Arquitectura ML: Estructurando datos astronómicos con POO»*.

---

## Arquitectura en 3 capas desacopladas

| Capa | Componente | Responsabilidad |
| :--- | :--- | :--- |
| **Capa A** | Dominio POO & Física Orbital | Jerarquía con clase abstracta `ObjetoAstronomico`, encapsulamiento estricto (`@property`), polimorfismo (`Asteroide` / `Cometa`), parámetro invariante de Tisserand ($T_J$) y relaciones de asociación, agregación y composición. |
| **Capa B** | `MotorAnalitico` (ML) | Ingesta de +42,400 NEOs, clasificación supervisada de PHAs con **Random Forest** (`class_weight='balanced'`, excluyendo `moid` para evitar *data leakage*), detección no supervisada de anomalías con **Isolation Forest** (`condition_code <= 5`) y persistencia en `.joblib` libre de *training-serving skew*. |
| **Capa C** | `SimuladorPredictivoOrbital3D` | Renderizado heliocéntrico 1:1 en Unidades Astronómicas (Plotly), resolución numérica de la ecuación de Kepler (Newton-Raphson) y propagación temporal interactiva de `0` a `360` días. |

---

## Resultados clave (Out-of-Sample)

* **Catálogo procesado:** +42,400 NEOs válidos (~6 % PHAs).
* **PR-AUC (Random Forest):** `0.790` (sin utilizar `moid`).
* **Sensibilidad / Recall en PHAs:** `488 / 510` detectados (`95.7 %`, umbral operativo `>= 0.70`).
* **Calidad (QA):** `12 / 12` pruebas unitarias superadas (`unittest`).

---

## Archivos del repositorio

* `VELYRA.py` — Código principal (Capas A, B, C y suite QA de 12 pruebas).
* `sbdb_query_results.csv` — Dataset exportado de NASA JPL SBDB.
* `simulador_neos_3d.html` — Simulador 3D interactivo ya generado (ábrelo en cualquier navegador sin ejecutar Python).
* `.gitignore` — Excluye caché local y artefactos binarios (`.joblib`, `.pkl`).

---

## Cómo ejecutarlo

1. **Clonar el repositorio:**
   ```bash
   git clone [https://github.com/Sebastian7Borja/VELYRA-A-system-of-astronomical-objects-near-Earth.git](https://github.com/Sebastian7Borja/VELYRA-A-system-of-astronomical-objects-near-Earth.git)
   cd VELYRA-A-system-of-astronomical-objects-near-Earth
