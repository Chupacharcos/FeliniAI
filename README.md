# FeliniAI — Detector de Alergias Felinas

> Sistema de diagnóstico asistido de alergias en gatos mediante triple pipeline de IA.
> **F1 macro 0.97** · CPU-only · FastAPI · MobileNetV2 + XGBoost + Groq LLaMA 3.3 70B

[![Python](https://img.shields.io/badge/Python-3.12-blue)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green)](https://fastapi.tiangolo.com)
[![XGBoost](https://img.shields.io/badge/XGBoost-F1_0.97-orange)](https://xgboost.readthedocs.io)
[![License](https://img.shields.io/badge/License-MIT-gray)](LICENSE)

---

<!-- LOOP-MAP:START (generado por `php artisan project:loop readme` — no editar a mano) -->

## El bucle que cierra

<p align="center"><img src="https://adrianmoreno-dev.com/bucle/feliniai.svg" alt="Mapa del bucle de FeliniAI — Detector de Alergias Felinas" width="900"></p>

**Para** quien tiene un gato que se rasca sin parar · **En cada brote**

| Etapa | Qué pasa | Quién |
|---|---|---|
| **1. Disparador** | Mi gato se rasca sin parar y distinguir el tipo de alergia lleva semanas de pruebas. | persona |
| **2. Acción** | Cruza la foto de la lesión con los síntomas y la estacionalidad, combinando el modelo de imagen con el tabular. | software |
| **3. Medición** | Cuál de los cuatro tipos de alergia es más probable, con su probabilidad y qué lo apoya. | software |
| **4. Decisión** | Decido si cambio el pienso, trato pulgas o voy al veterinario ya. | persona |

### Lo que no hace

- No diagnostica: es una orientación previa, el diagnóstico lo hace el veterinario.
- Distingue cuatro tipos y ninguno más: pulgas, alimentaria, ambiental y de contacto.
- No sirve para otra especie: los modelos están entrenados con gatos.

### Por qué está construido así

- **MobileNetV2 en CPU** en vez de una red de visión grande con GPU — Corre en el mismo servidor que el resto del portfolio, sin GPU, y la inferencia se queda por debajo del segundo.
- **Imagen y síntomas en modelos separados** en vez de un único modelo que lo coma todo junto — Un modelo único obligaría a tener siempre foto y cuestionario. Separados, cada fuente aporta lo que tenga y el otro sigue funcionando.

<!-- LOOP-MAP:END -->

## ¿Qué hace?

Las alergias felinas afectan al **15-30% de los gatos domésticos** y son la principal causa de visitas dermatológicas veterinarias. Distinguir entre los 4 tipos (pulgas, alimentaria, ambiental, contacto) requiere semanas de pruebas diagnósticas. FeliniAI comprime ese proceso en **<1 segundo de inferencia**.

**Demo en producción:** [adrianmoreno-dev.com/demo/feliniai](https://adrianmoreno-dev.com/demo/feliniai)

---

## Arquitectura Triple Pipeline

```
┌─────────────────────────────────────────────────────────────────┐
│                        INPUT DEL USUARIO                        │
│              Foto del gato  +  Formulario de síntomas           │
└────────────────────┬────────────────────────┬───────────────────┘
                     │                        │
          ┌──────────▼──────────┐   ┌─────────▼──────────┐
          │    VIS MODULE       │   │   CLIN MODULE       │
          │  MobileNetV2        │   │   XGBoost           │
          │  Transfer Learning  │   │   33 features ICADA │
          │  6 clases visuales  │   │   Optuna 30 trials  │
          │  ImageNet → Feline  │   │   F1 macro 0.9675   │
          └──────────┬──────────┘   └─────────┬──────────┘
                     │                        │
          ┌──────────▼────────────────────────▼──────────┐
          │              FUSION LAYER                     │
          │     Weighted Average (55% CLIN / 45% VIS)    │
          │     Calibrado en validation set               │
          └──────────────────────┬───────────────────────┘
                                 │
          ┌──────────────────────▼───────────────────────┐
          │              LLM MODULE                      │
          │     Groq — LLaMA 3.3 70B                     │
          │     Recomendación de tratamiento              │
          │     Señales de alarma · Plan de manejo        │
          └──────────────────────┬───────────────────────┘
                                 │
          ┌──────────────────────▼───────────────────────┐
          │              OUTPUT                          │
          │  Tipo de alergia + probabilidades 4 clases   │
          │  SHAP waterfall (síntomas determinantes)     │
          │  Recomendación tratamiento (LLM)             │
          │  Disclaimer derivación veterinaria           │
          └──────────────────────────────────────────────┘
```

### Módulo Visual (MobileNetV2)

| Parámetro | Valor |
|-----------|-------|
| Base model | MobileNetV2 pre-entrenado en ImageNet |
| Fine-tuning | Últimas 3 capas del backbone + clasificador |
| Dataset | ~4.700 imágenes base → ~18.000-20.000 aumentadas |
| Clases | piel_sana / alopecia / dermatitis / miliary_dermatitis / eosinophilic_plaque / parasitos_externos |
| Fuente datos | Roboflow Universe (3 datasets felinos públicos) |
| Tiempo entreno | 2-4h CPU (30 epochs, batch=32) |
| Augmentación | Rotación ±30°, flip H, zoom 80-120%, brillo/contraste, ruido gaussiano |

### Módulo Clínico (XGBoost)

| Parámetro | Valor |
|-----------|-------|
| Algoritmo | XGBoost + Optuna 30 trials |
| Validación | StratifiedKFold 5 folds |
| **F1 macro** | **0.9675** |
| Accuracy | 0.9909 |
| Dataset | 8.000 casos sintéticos (criterios ICADA + guías WSAVA) |
| Features | 33 (síntomas primarios + localización lesiones + ICADA) |
| Clases | alergia_pulgas / alergia_alimentaria / alergia_ambiental / alergia_contacto |
| Explicabilidad | SHAP TreeExplainer (waterfall plots) |

### Base científica: Criterios ICADA

Los **10 criterios oficiales de la International Committee on Allergic Diseases of Animals (ICADA)** para el diagnóstico del Feline Atopic Skin Syndrome (FASS) están codificados como features binarios. Con 6 criterios cumplidos: **90% sensibilidad, 83% especificidad** (PMC/NIH).

---

## Instalación

### Prerrequisitos

- Python 3.12
- Ubuntu 22+
- ~7GB espacio en disco
- Cuenta gratuita en [app.roboflow.com](https://app.roboflow.com) (para dataset visual)
- API key de [Groq](https://console.groq.com) (LLM, gratuita)

### Setup

```bash
# 1. Clonar repo
git clone https://github.com/Chupacharcos/FeliniAI.git
cd FeliniAI

# 2. Entorno virtual
python3.12 -m venv venv
source venv/bin/activate

# 3. Dependencias
pip install fastapi uvicorn torch torchvision xgboost shap scikit-learn \
    pandas numpy pillow groq python-dotenv optuna pyarrow datasets roboflow \
    python-multipart

# 4. Variables de entorno
cp .env.example .env
# Editar .env: añadir GROQ_API_KEY y ROBOFLOW_API_KEY
```

### .env

```env
GROQ_API_KEY=gsk_xxxxxxxxxxxxxxxxxxxx
ROBOFLOW_API_KEY=xxxxxxxxxxxxxxxx
```

---

## Pipeline de entrenamiento completo

Ejecutar en orden. Los pasos 1-3 requieren la Roboflow API key.

### Paso 1 — Generar dataset clínico sintético
```bash
python scripts/generate_clinical_data.py
# Output: data/clinical/synthetic_cases.parquet (8.000 casos)
# Tiempo: <1 min
```

### Paso 2 — Entrenar XGBoost clínico
```bash
python scripts/train_clinical.py
# Output: models/xgb_allergy_classifier.pkl, models/label_encoder.pkl
# Output: static/shap_allergy.png
# Tiempo: 5-10 min (Optuna 30 trials)
# F1 macro esperado: ~0.97
```

### Paso 3 — Descargar datasets de Roboflow
```bash
python scripts/download_vision_data.py
# Descarga 3 datasets: cat-disease-detection, pet-skin-disease, cat-skin-disease
# Output: data/vision/raw/ (~4.700 imágenes, ~4.7GB)
# Tiempo: 10-20 min (depende de conexión)
```

### Paso 4 — Augmentación de imágenes
```bash
python scripts/augment.py
# Output: data/vision/augmented/ (~18.000-20.000 imágenes)
# Tiempo: 15-20 min
```

### Paso 5 — Fine-tuning MobileNetV2 (en tmux)
```bash
tmux new -s feliniai-train
python scripts/train_vision.py
# Output: models/mobilenet_feline.pt
# Tiempo: 2-4h en CPU
# Val accuracy esperada: >80%
```

### Paso 6 — Calibrar Fusion Layer
```bash
python scripts/calibrate_fusion.py
# Ajusta pesos visual/clínico en validation set
# Output: actualiza config.json
# Tiempo: <5 min
```

### Paso 7 — Test de integración completo
```bash
python scripts/test_pipeline.py
# 6+ casos de prueba con esperado vs predicho
# Requiere que el servicio esté corriendo en puerto 8004
```

---

## Servicio FastAPI

```bash
# Desarrollo
uvicorn app:app --host 0.0.0.0 --port 8004 --reload

# Producción (systemd)
sudo systemctl start feliniai
```

### Endpoints

| Método | Endpoint | Descripción |
|--------|----------|-------------|
| `GET` | `/health` | Estado del servicio y modelos |
| `POST` | `/analyze/symptoms` | Diagnóstico clínico (XGBoost + SHAP) |
| `POST` | `/analyze/image` | Análisis visual (MobileNetV2) |
| `POST` | `/analyze/full` | Pipeline completo + LLM |
| `GET` | `/allergy-types` | Info de los 4 tipos de alergia felina |
| `GET` | `/model/accuracy` | Métricas del modelo y arquitectura |

### Ejemplo: analyze/symptoms

```bash
curl -X POST http://localhost:8004/analyze/symptoms \
  -H "Content-Type: application/json" \
  -d '{
    "picor_intenso": 5,
    "lamido_excesivo": 5,
    "lesion_base_cola": 1,
    "presencia_pulgas": 1,
    "acceso_exterior": 1,
    "edad_meses": 36
  }'
```

```json
{
  "tipo_alergia_probable": "alergia_pulgas",
  "nombre_clinico": "Dermatitis Alérgica a la Picadura de Pulga (DAPP)",
  "probabilidades": {
    "alergia_pulgas": 0.9998,
    "alergia_alimentaria": 0.0001,
    "alergia_ambiental": 0.0001,
    "alergia_contacto": 0.0000
  },
  "confianza": 0.9998,
  "urgencia": "moderada",
  "disclaimer": "⚕️ Este análisis es orientativo y NO sustituye la consulta veterinaria."
}
```

---

## Estructura de archivos

```
/var/www/feliniai/
├── app.py                          # FastAPI app (puerto 8004)
├── config.json                     # Pesos fusion layer + metadata
├── .env                            # GROQ_API_KEY, ROBOFLOW_API_KEY
├── models/
│   ├── mobilenet_feline.pt         # Modelo visual (post-entrenamiento)
│   ├── xgb_allergy_classifier.pkl  # Modelo clínico XGBoost
│   └── label_encoder.pkl           # Encoder de clases
├── routers/
│   ├── analyze.py                  # Endpoints de análisis
│   └── info.py                     # Endpoints informativos
├── scripts/
│   ├── generate_clinical_data.py   # Dataset sintético ICADA
│   ├── train_clinical.py           # Entrenamiento XGBoost + Optuna
│   ├── download_vision_data.py     # Descarga datasets Roboflow
│   ├── augment.py                  # Augmentación de imágenes
│   ├── train_vision.py             # Fine-tuning MobileNetV2
│   ├── calibrate_fusion.py         # Calibración pesos fusion layer
│   └── test_pipeline.py            # Test de integración completo
├── data/
│   ├── vision/raw/                 # Imágenes Roboflow (post-descarga)
│   ├── vision/augmented/           # Imágenes aumentadas
│   └── clinical/synthetic_cases.parquet
└── static/
    └── shap_allergy.png            # SHAP waterfall plot
```

---

## Diferenciación competitiva

| Herramienta | Visión IA | Tipo Alergia | Tratamiento LLM | Acceso | Precio |
|-------------|-----------|--------------|-----------------|--------|--------|
| PetDesk | ✓ | ✗ | ✗ | Solo veterinarios | Suscripción |
| VetAI | Limitado | ✗ | ✗ | Solo clínicas | Privado B2B |
| Basepaws | ✗ | Genética | ✗ | Web | 89€/test |
| Ask.Vet | ✗ | ✗ | Básico | Online | 20€/consulta |
| **FeliniAI** | **MobileNetV2** | **4 tipos** | **Groq LLaMA** | **Web pública** | **Gratis** |

---

## Disclaimer médico

Este sistema genera análisis estadísticos orientativos. **No sustituye la consulta veterinaria**. El diagnóstico definitivo requiere exploración clínica, pruebas complementarias y criterio profesional. Ante cualquier duda o agravamiento, consultar inmediatamente al veterinario.

---

## Licencia

MIT License — Ver [LICENSE](LICENSE)

---

*Parte del portfolio de proyectos IA · [adrianmoreno-dev.com](https://adrianmoreno-dev.com)*
