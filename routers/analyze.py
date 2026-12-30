"""
Router principal: /analyze/image, /analyze/symptoms, /analyze/full
"""
import json
import os
import pickle
import time
import io
import base64
from pathlib import Path
from typing import Optional
import numpy as np
from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from pydantic import BaseModel, Field
from dotenv import load_dotenv

load_dotenv()

router = APIRouter()
from explainability import router as explainability_router
router.include_router(explainability_router)

# --- Globals (cargados al startup) ---
xgb_model = None
label_encoder = None
config = None
vision_model = None
vision_classes = None

FEATURE_COLS = [
    'picor_intenso', 'estornudos', 'vomitos_recurrentes', 'diarrea_cronica',
    'lamido_excesivo', 'rascado_cara_cuello',
    'lesion_cuello', 'lesion_base_orejas', 'lesion_abdomen', 'lesion_patas',
    'lesion_cara', 'lesion_base_cola',
    'estacional', 'dieta_pienso', 'cambio_reciente_dieta', 'acceso_exterior',
    'contacto_otros_animales', 'presencia_pulgas',
    'diagnostico_previo', 'tratamiento_antiparasitario', 'dieta_eliminacion_hecha',
    'respuesta_corticoides', 'edad_meses',
    'icada_inicio_joven', 'icada_indoor', 'icada_mejora_corticoides',
    'icada_prurito_cronica', 'icada_cara_patas_afectada', 'icada_sin_lesiones_dorso',
    'icada_prueba_dieta_negativa', 'icada_sin_sarcoptes', 'icada_sin_dermatofitos',
    'icada_historia_familiar'
]

ALLERGY_INFO = {
    'sin_alergia': {
        'nombre': 'Sin indicios de alergia',
        'descripcion': 'Los síntomas descritos no son compatibles con un cuadro alérgico activo. Tu gato parece estar sano o con molestias mínimas que no requieren tratamiento específico.',
        'sintomas_tipicos': ['Piel en buen estado', 'Sin prurito significativo', 'Sin lesiones visibles'],
        'urgencia': 'leve',
        'color': '#27ae60'
    },
    'alergia_pulgas': {
        'nombre': 'Dermatitis Alérgica a la Picadura de Pulga (DAPP)',
        'descripcion': 'La hipersensibilidad a la saliva de pulgas es la causa más común de prurito en gatos. Un solo mordisco puede desencadenar una reacción intensa que dura semanas.',
        'sintomas_tipicos': ['Prurito intenso en base de cola y lomo', 'Alopecia simétrica bilateral', 'Costras miliares', 'Presencia de heces de pulga (tierra de pulga)'],
        'urgencia': 'moderada',
        'color': '#e74c3c'
    },
    'alergia_alimentaria': {
        'nombre': 'Hipersensibilidad Alimentaria (HA)',
        'descripcion': 'Reacción inmune a proteínas específicas de la dieta, principalmente pollo, ternera o pescado. A diferencia de otros tipos, es perenne (no estacional).',
        'sintomas_tipicos': ['Prurito en cabeza y cuello', 'Vómitos y diarrea recurrentes', 'No responde bien a corticoides', 'Afecta a gatos de cualquier edad'],
        'urgencia': 'moderada',
        'color': '#f39c12'
    },
    'alergia_ambiental': {
        'nombre': 'Síndrome Atópico Felino (FASS)',
        'descripcion': 'Hipersensibilidad a aeroalérgenos ambientales (pólenes, ácaros del polvo, esporas). Tiende a ser estacional y con respuesta positiva a corticoides.',
        'sintomas_tipicos': ['Estornudos y prurito facial', 'Afecta patas y abdomen', 'Empeora en primavera/otoño', 'Historial familiar de atopia'],
        'urgencia': 'leve',
        'color': '#27ae60'
    },
    'alergia_contacto': {
        'nombre': 'Dermatitis de Contacto Alérgica (DCA)',
        'descripcion': 'Reacción a materiales que tocan la piel: plásticos, tejidos sintéticos, productos de limpieza, plantas. Las lesiones aparecen en zonas de contacto directo.',
        'sintomas_tipicos': ['Lesiones en abdomen y patas (zonas de contacto)', 'No prurito en zonas cubiertas por pelo denso', 'Resolución al eliminar el agente causante', 'Diagnóstico por exclusión'],
        'urgencia': 'leve',
        'color': '#8e44ad'
    }
}

DISCLAIMER = ("⚕️ Este análisis es orientativo y NO sustituye la consulta veterinaria. "
               "Ante cualquier duda o agravamiento, consulta a tu veterinario.")


def load_models():
    """Carga los modelos al arrancar la API."""
    global xgb_model, label_encoder, config, vision_model, vision_classes

    # Config
    config_path = Path('config.json')
    if config_path.exists():
        with open(config_path) as f:
            config = json.load(f)
    else:
        config = {'fusion_weights': {'vision': 0.45, 'clinical': 0.55},
                  'vision_model_available': False}

    # Clinical XGBoost
    xgb_path = Path('models/xgb_allergy_classifier.pkl')
    le_path = Path('models/label_encoder.pkl')
    if xgb_path.exists() and le_path.exists():
        with open(xgb_path, 'rb') as f:
            xgb_model = pickle.load(f)
        with open(le_path, 'rb') as f:
            label_encoder = pickle.load(f)
        print("✓ Modelo clínico XGBoost cargado")
    else:
        print("⚠ Modelo clínico no encontrado. Ejecutar scripts/train_clinical.py")

    # Vision MobileNetV2 (opcional)
    vision_path = Path('models/mobilenet_feline.pt')
    if vision_path.exists():
        try:
            import torch
            from torchvision import models as tv_models
            import torch.nn as nn

            checkpoint = torch.load(vision_path, map_location='cpu')
            vision_classes = checkpoint.get('classes', config.get('visual_classes', []))

            model = tv_models.mobilenet_v2(weights=None)
            in_features = model.classifier[1].in_features
            model.classifier = nn.Sequential(
                nn.Dropout(0.3),
                nn.Linear(in_features, 256),
                nn.ReLU(),
                nn.Dropout(0.2),
                nn.Linear(256, len(vision_classes))
            )
            model.load_state_dict(checkpoint['model_state_dict'])
            model.eval()
            vision_model = model
            config['vision_model_available'] = True
            print(f"✓ Modelo visual MobileNetV2 cargado (clases: {vision_classes})")
        except Exception as e:
            print(f"⚠ Error cargando modelo visual: {e}")


def analyze_image_tensor(image_bytes: bytes) -> dict:
    """Analiza imagen con MobileNetV2. Retorna probabilidades por clase visual."""
    if vision_model is None:
        return None

    try:
        import torch
        from torchvision import transforms
        from PIL import Image

        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])

        img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
        tensor = transform(img).unsqueeze(0)

        with torch.no_grad():
            logits = vision_model(tensor)
            probs = torch.softmax(logits, dim=1)[0].numpy()

        pred_idx = int(np.argmax(probs))
        pred_class = vision_classes[pred_idx] if vision_classes else str(pred_idx)

        return {
            'clase_visual': pred_class,
            'confianza': float(probs[pred_idx]),
            'probabilidades': {
                vision_classes[i]: float(probs[i])
                for i in range(len(probs))
            }
        }
    except Exception as e:
        print(f"Error en análisis visual: {e}")
        return None


def visual_to_allergy_probs(visual_result: dict) -> dict:
    """Convierte resultado visual en probabilidades de tipo de alergia."""
    if not visual_result or not config:
        return None

    visual_map = config.get('visual_to_allergy_map', {})
    clase = visual_result['clase_visual']
    confianza = visual_result['confianza']

    mapping = visual_map.get(clase, {})
    if not mapping:
        return None

    # Ponderar por confianza
    total = sum(mapping.values())
    return {k: (v / total) * confianza for k, v in mapping.items()}


def clinical_predict(symptoms: dict) -> dict:
    """Predice tipo de alergia con XGBoost."""
    if xgb_model is None:
        return None

    # Derivar features ICADA desde síntomas
    edad = symptoms.get('edad_meses', 36)
    symptoms['icada_inicio_joven'] = int(edad < 36)
    symptoms['icada_indoor'] = int(1 - symptoms.get('acceso_exterior', 0))
    symptoms['icada_mejora_corticoides'] = symptoms.get('respuesta_corticoides', 0)
    symptoms['icada_prurito_cronica'] = int(symptoms.get('picor_intenso', 1) >= 3)
    symptoms['icada_cara_patas_afectada'] = int(
        symptoms.get('lesion_cara', 0) or symptoms.get('lesion_patas', 0)
    )
    symptoms['icada_sin_lesiones_dorso'] = int(1 - symptoms.get('lesion_base_cola', 0))
    symptoms['icada_prueba_dieta_negativa'] = int(1 - symptoms.get('dieta_eliminacion_hecha', 0))
    symptoms['icada_sin_sarcoptes'] = int(1 - symptoms.get('presencia_pulgas', 0))
    symptoms['icada_sin_dermatofitos'] = 1
    symptoms['icada_historia_familiar'] = 0

    X = np.array([[symptoms.get(f, 0) for f in FEATURE_COLS]], dtype=float)
    probs = xgb_model.predict_proba(X)[0]
    classes = label_encoder.classes_

    return {
        'tipo_alergia_probable': classes[np.argmax(probs)],
        'probabilidades': {cls: float(p) for cls, p in zip(classes, probs)},
        'confianza': float(np.max(probs))
    }


def fuse_predictions(clinical: dict, visual: dict) -> dict:
    """Combina predicciones clínica y visual con weighted average."""
    if visual is None:
        return clinical

    w_v = config.get('fusion_weights', {}).get('vision', 0.45)
    w_c = config.get('fusion_weights', {}).get('clinical', 0.55)

    allergy_classes = list(clinical['probabilidades'].keys())
    fused = {}
    for cls in allergy_classes:
        p_c = clinical['probabilidades'].get(cls, 0)
        p_v = visual.get(cls, 0)
        fused[cls] = w_c * p_c + w_v * p_v

    total = sum(fused.values())
    fused = {k: v / total for k, v in fused.items()}
    best = max(fused, key=fused.get)

    return {
        'tipo_alergia_probable': best,
        'probabilidades': fused,
        'confianza': fused[best],
        'fusion': {'vision_weight': w_v, 'clinical_weight': w_c}
    }


SLIDER_KEYS = ['picor_intenso', 'estornudos', 'vomitos_recurrentes', 'diarrea_cronica', 'lamido_excesivo', 'rascado_cara_cuello']
LESION_KEYS = ['lesion_cuello', 'lesion_base_orejas', 'lesion_abdomen', 'lesion_patas', 'lesion_cara', 'lesion_base_cola']
RED_FLAG_KEYS = ['presencia_pulgas', 'cambio_reciente_dieta', 'respuesta_corticoides', 'diagnostico_previo']


def check_no_allergy(symptoms_dict: dict, visual_result: dict = None) -> bool:
    """Devuelve True si los síntomas son insuficientes para un cuadro alérgico."""
    slider_sum = sum(symptoms_dict.get(k, 0) for k in SLIDER_KEYS)
    has_red_flag = any(symptoms_dict.get(k, 0) for k in RED_FLAG_KEYS)
    has_lesion = any(symptoms_dict.get(k, 0) for k in LESION_KEYS)

    # Síntomas muy bajos sin señales de alarma → no hay alergia
    if slider_sum <= 3 and not has_red_flag and not has_lesion:
        return True

    # Visual muestra piel sana con alta confianza y síntomas leves
    if visual_result and visual_result.get('clase_visual') == 'piel_sana':
        if visual_result.get('confianza', 0) > 0.65 and slider_sum <= 5 and not has_red_flag:
            return True

    return False


def get_llm_recommendation(tipo_alergia: str, symptoms: dict, cat_info: dict = None) -> str:
    """Genera recomendación de tratamiento con Groq LLM."""
    try:
        from groq import Groq

        groq_key = os.getenv('GROQ_API_KEY')
        if not groq_key:
            return None

        client = Groq(api_key=groq_key)

        info = ALLERGY_INFO.get(tipo_alergia, {})
        cat_age = cat_info.get('edad_meses', 36) if cat_info else 36
        cat_age_years = cat_age / 12

        if tipo_alergia == 'sin_alergia':
            prompt = f"""Eres un asistente veterinario especializado en dermatología felina.
El análisis indica que el gato ({cat_age_years:.1f} años) NO presenta signos compatibles con alergia activa.

Proporciona en tono tranquilizador:
1. **Buenas noticias** (confirma que los síntomas descritos no son preocupantes)
2. **Cuidados preventivos** (3-4 hábitos para mantener la piel y salud del gato)
3. **Cuándo volver a analizar** (señales que sí deberían llevar al veterinario)
4. **Consejo de revisión rutinaria** (frecuencia recomendada de visitas veterinarias)

Sé conciso, positivo y empático. Máximo 400 palabras."""
        else:
            sintomas_presentes = []
            if symptoms.get('picor_intenso', 0) >= 3:
                sintomas_presentes.append(f"picor intenso (nivel {symptoms.get('picor_intenso')})")
            if symptoms.get('vomitos_recurrentes', 0) >= 3:
                sintomas_presentes.append("vómitos recurrentes")
            if symptoms.get('diarrea_cronica', 0) >= 3:
                sintomas_presentes.append("diarrea crónica")
            if symptoms.get('estornudos', 0) >= 3:
                sintomas_presentes.append("estornudos")
            if symptoms.get('lamido_excesivo', 0) >= 3:
                sintomas_presentes.append("lamido excesivo")
            if symptoms.get('presencia_pulgas', 0):
                sintomas_presentes.append("presencia de pulgas confirmada")
            if symptoms.get('lesion_base_cola', 0):
                sintomas_presentes.append("lesiones en base de cola")
            if symptoms.get('lesion_cara', 0):
                sintomas_presentes.append("lesiones en cara")

            prompt = f"""Eres un asistente veterinario especializado en dermatología felina.
Basándote en el diagnóstico diferencial, genera una recomendación de manejo para el propietario.

DIAGNÓSTICO: {info.get('nombre', tipo_alergia)}
GATO: {cat_age_years:.1f} años
SÍNTOMAS PRINCIPALES: {', '.join(sintomas_presentes) if sintomas_presentes else 'varios síntomas dérmicos'}

Proporciona:
1. **Descripción** (2-3 frases sobre esta alergia en gatos)
2. **Manejo inmediato** (3-4 pasos concretos que puede hacer el propietario HOY)
3. **Cambios de entorno/dieta** (recomendaciones específicas según el tipo de alergia)
4. **Señales de alarma** (cuándo acudir URGENTEMENTE al veterinario)
5. **Preguntas clave** para llevar al veterinario

Sé concreto, empático y usa lenguaje accesible. No prescribas medicamentos específicos ni dosis.
Finaliza recordando que debe consultar al veterinario."""

        response = client.chat.completions.create(
            # 2026-09-01: Groq retiró la familia Llama (404 model_not_found).
            # Modelo distinto al de los agentes de NeuralOps (openai/gpt-oss-*)
            # para no compartir con ellos el límite de tokens/minuto.
            model='qwen/qwen3.8-27b',
            messages=[{'role': 'user', 'content': prompt}],
            max_tokens=800,
            temperature=0.7
        )
        return response.choices[0].message.content

    except Exception as e:
        print(f"Error LLM: {e}")
        return None


# --- Pydantic Models ---
class SymptomsInput(BaseModel):
    picor_intenso: int = Field(default=0, ge=0, le=5)
    estornudos: int = Field(default=0, ge=0, le=5)
    vomitos_recurrentes: int = Field(default=0, ge=0, le=5)
    diarrea_cronica: int = Field(default=0, ge=0, le=5)
    lamido_excesivo: int = Field(default=0, ge=0, le=5)
    rascado_cara_cuello: int = Field(default=0, ge=0, le=5)
    lesion_cuello: int = Field(default=0, ge=0, le=1)
    lesion_base_orejas: int = Field(default=0, ge=0, le=1)
    lesion_abdomen: int = Field(default=0, ge=0, le=1)
    lesion_patas: int = Field(default=0, ge=0, le=1)
    lesion_cara: int = Field(default=0, ge=0, le=1)
    lesion_base_cola: int = Field(default=0, ge=0, le=1)
    estacional: int = Field(default=0, ge=0, le=1)
    dieta_pienso: int = Field(default=1, ge=0, le=1)
    cambio_reciente_dieta: int = Field(default=0, ge=0, le=1)
    acceso_exterior: int = Field(default=0, ge=0, le=1)
    contacto_otros_animales: int = Field(default=0, ge=0, le=1)
    presencia_pulgas: int = Field(default=0, ge=0, le=1)
    diagnostico_previo: int = Field(default=0, ge=0, le=1)
    tratamiento_antiparasitario: int = Field(default=0, ge=0, le=1)
    dieta_eliminacion_hecha: int = Field(default=0, ge=0, le=1)
    respuesta_corticoides: int = Field(default=0, ge=0, le=1)
    edad_meses: int = Field(default=36, ge=6, le=240)


class FullAnalysisInput(BaseModel):
    symptoms: SymptomsInput
    cat_info: Optional[dict] = None


# --- Endpoints ---
@router.post("/analyze/symptoms")
async def analyze_symptoms(symptoms: SymptomsInput):
    """Analiza síntomas clínicos con XGBoost y devuelve diagnóstico diferencial."""
    if xgb_model is None:
        raise HTTPException(status_code=503, detail="Modelo clínico no disponible. Ejecutar scripts/train_clinical.py")

    symptoms_dict = symptoms.model_dump()
    result = clinical_predict(symptoms_dict)

    if result is None:
        raise HTTPException(status_code=500, detail="Error en predicción clínica")

    allergy_type = result['tipo_alergia_probable']
    allergy_detail = ALLERGY_INFO.get(allergy_type, {})

    return {
        'tipo_alergia_probable': allergy_type,
        'nombre_clinico': allergy_detail.get('nombre', allergy_type),
        'probabilidades': result['probabilidades'],
        'confianza': result['confianza'],
        'descripcion': allergy_detail.get('descripcion', ''),
        'sintomas_tipicos': allergy_detail.get('sintomas_tipicos', []),
        'urgencia': allergy_detail.get('urgencia', 'moderada'),
        'disclaimer': DISCLAIMER,
        'modulo': 'clinico'
    }


@router.post("/analyze/image")
async def analyze_image(file: UploadFile = File(...)):
    """Analiza imagen de la piel del gato con MobileNetV2."""
    if vision_model is None:
        raise HTTPException(
            status_code=503,
            detail="Módulo visual no disponible. Se requiere API key de Roboflow para entrenar el modelo."
        )

    if not file.content_type.startswith('image/'):
        raise HTTPException(status_code=400, detail="El archivo debe ser una imagen (JPG/PNG)")

    image_bytes = await file.read()
    if len(image_bytes) > 10 * 1024 * 1024:  # 10MB max
        raise HTTPException(status_code=400, detail="Imagen demasiado grande (máximo 10MB)")

    visual_result = analyze_image_tensor(image_bytes)
    if visual_result is None:
        raise HTTPException(status_code=500, detail="Error analizando imagen")

    return {
        **visual_result,
        'disclaimer': DISCLAIMER,
        'modulo': 'visual'
    }


@router.post("/analyze/full")
async def analyze_full(
    symptoms: str = Form(...),
    file: Optional[UploadFile] = File(None)
):
    """Pipeline completo: síntomas clínicos + imagen opcional + LLM.

    - symptoms: JSON string con los campos de SymptomsInput
    - file: imagen JPG/PNG del gato (opcional)
    """
    if xgb_model is None:
        raise HTTPException(status_code=503, detail="Modelo clínico no disponible")

    # Parsear síntomas desde JSON string
    try:
        import json as _json
        symptoms_raw = _json.loads(symptoms)
        symptoms_obj = SymptomsInput(**symptoms_raw)
        symptoms_dict = symptoms_obj.model_dump()
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"Error en síntomas: {e}")

    # Módulo clínico
    clinical_result = clinical_predict(symptoms_dict)
    if clinical_result is None:
        raise HTTPException(status_code=500, detail="Error en predicción clínica")

    # Módulo visual (si hay imagen y modelo disponible)
    visual_result = None
    visual_allergy_probs = None
    modulos_usados = ['clinico']

    if file and file.filename and vision_model is not None:
        try:
            if not file.content_type.startswith('image/'):
                raise HTTPException(status_code=400, detail="El archivo debe ser una imagen")
            image_bytes = await file.read()
            if len(image_bytes) > 10 * 1024 * 1024:
                raise HTTPException(status_code=400, detail="Imagen demasiado grande (máx 10MB)")
            visual_result = analyze_image_tensor(image_bytes)
            if visual_result:
                visual_allergy_probs = visual_to_allergy_probs(visual_result)
                modulos_usados.append('visual')
        except HTTPException:
            raise
        except Exception as e:
            print(f"Error en módulo visual (ignorado): {e}")

    # Detección de gato sano (sin alergia)
    cat_info = {'edad_meses': symptoms_dict.get('edad_meses', 36)}
    if check_no_allergy(symptoms_dict, visual_result):
        llm_text = get_llm_recommendation('sin_alergia', symptoms_dict, cat_info)
        no_allergy_detail = ALLERGY_INFO['sin_alergia']
        # Probabilidades orientativas (distribuidas uniformemente para mostrar "incertidumbre positiva")
        no_allergy_probs = {k: 0.25 for k in ['alergia_pulgas', 'alergia_alimentaria', 'alergia_ambiental', 'alergia_contacto']}
        return {
            'diagnostico': {
                'tipo_alergia_probable': 'sin_alergia',
                'nombre_clinico': no_allergy_detail['nombre'],
                'probabilidades': no_allergy_probs,
                'confianza': 0.0,
                'descripcion': no_allergy_detail['descripcion'],
                'sintomas_tipicos': no_allergy_detail['sintomas_tipicos'],
                'urgencia': 'leve',
                'color': no_allergy_detail['color'],
                'modulos_usados': modulos_usados,
                'fusion': None
            },
            'visual': {
                'clase_visual': visual_result['clase_visual'],
                'confianza_visual': visual_result['confianza'],
                'probabilidades_visuales': visual_result['probabilidades']
            } if visual_result else None,
            'recomendacion_tratamiento': llm_text,
            'disclaimer': DISCLAIMER,
            'vision_disponible': vision_model is not None
        }

    # Fusión clínica + visual
    final_result = fuse_predictions(clinical_result, visual_allergy_probs)

    # LLM
    llm_text = get_llm_recommendation(
        final_result['tipo_alergia_probable'],
        symptoms_dict,
        cat_info
    )

    allergy_type = final_result['tipo_alergia_probable']
    allergy_detail = ALLERGY_INFO.get(allergy_type, {})

    return {
        'diagnostico': {
            'tipo_alergia_probable': allergy_type,
            'nombre_clinico': allergy_detail.get('nombre', allergy_type),
            'probabilidades': final_result['probabilidades'],
            'confianza': final_result['confianza'],
            'descripcion': allergy_detail.get('descripcion', ''),
            'sintomas_tipicos': allergy_detail.get('sintomas_tipicos', []),
            'urgencia': allergy_detail.get('urgencia', 'moderada'),
            'color': allergy_detail.get('color', '#64ffda'),
            'modulos_usados': modulos_usados,
            'fusion': final_result.get('fusion')
        },
        'visual': {
            'clase_visual': visual_result['clase_visual'],
            'confianza_visual': visual_result['confianza'],
            'probabilidades_visuales': visual_result['probabilidades']
        } if visual_result else None,
        'recomendacion_tratamiento': llm_text,
        'disclaimer': DISCLAIMER,
        'vision_disponible': vision_model is not None
    }
