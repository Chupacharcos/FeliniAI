"""
Router informativo: /allergy-types, /model/accuracy
"""
import json
from pathlib import Path
from fastapi import APIRouter

router = APIRouter()

ALLERGY_TYPES = {
    'alergia_pulgas': {
        'nombre': 'Dermatitis Alérgica a la Picadura de Pulga (DAPP)',
        'prevalencia': '35% de los gatos alérgicos',
        'descripcion': 'La hipersensibilidad a la saliva de pulgas es la causa más frecuente de prurito en gatos. Un solo mordisco puede desencadenar una reacción de hipersensibilidad tardía que persiste semanas.',
        'factores_riesgo': ['Acceso al exterior', 'Contacto con otros animales', 'Sin tratamiento antiparasitario'],
        'sintomas_clave': ['Prurito intenso en base de cola', 'Alopecia bilateral simétrica', 'Costras miliares', 'Heces de pulga (tierra de pulga)'],
        'tratamiento_lineas': ['Control ambiental de pulgas (hogar + exterior)', 'Antiparasitarios sistémicos (spot-on o comprimidos)', 'Corticoides a corto plazo para el prurito agudo', 'Inmunoterapia en casos crónicos'],
        'criterios_icada': 6,
        'color': '#e74c3c',
        'icono': '🦟'
    },
    'alergia_alimentaria': {
        'nombre': 'Hipersensibilidad Alimentaria (HA)',
        'prevalencia': '25% de los gatos alérgicos',
        'descripcion': 'Reacción inmune mediada por IgE a proteínas de la dieta. Las más frecuentes: pollo, ternera, pescado. A diferencia del resto, es perenne y no responde bien a corticoides.',
        'factores_riesgo': ['Dieta sin variar durante años', 'Proteínas altamente procesadas', 'Predisposición genética'],
        'sintomas_clave': ['Prurito en cabeza y cuello', 'Vómitos y diarrea recurrentes', 'Sin patrón estacional', 'Escasa respuesta a corticoides'],
        'tratamiento_lineas': ['Dieta de eliminación (8-12 semanas mínimo)', 'Proteína hidrolizada o novel protein', 'Reto alimentario controlado para confirmar diagnóstico', 'Dieta restrictiva de por vida si se confirma alérgeno'],
        'criterios_icada': 0,
        'color': '#f39c12',
        'icono': '🍽️'
    },
    'alergia_ambiental': {
        'nombre': 'Síndrome Atópico Felino (FASS/ICADA)',
        'prevalencia': '25% de los gatos alérgicos',
        'descripcion': 'Hipersensibilidad tipo I a aeroalérgenos: pólenes, ácaros del polvo doméstico (Dermatophagoides), esporas de hongos. Definida por 6 de los 10 criterios ICADA.',
        'factores_riesgo': ['Gatos indoor', 'Predisposición racial', 'Inicio antes de 3 años', 'Historial familiar'],
        'sintomas_clave': ['Estornudos y prurito facial', 'Afectación de patas y abdomen', 'Patrón estacional (empeora en primavera)', 'Buena respuesta a corticoides'],
        'tratamiento_lineas': ['Corticoides (prednisolona, dexametasona)', 'Oclacitinib o ciclosporina para casos crónicos', 'Inmunoterapia específica (ASIT)', 'Control de alérgenos ambientales (HEPA filter, limpieza)'],
        'criterios_icada': 6,
        'color': '#27ae60',
        'icono': '🌿'
    },
    'alergia_contacto': {
        'nombre': 'Dermatitis de Contacto Alérgica (DCA)',
        'descripcion': 'Hipersensibilidad retardada tipo IV a haptenos que penetran la piel. Causa de diagnóstico por exclusión. Las lesiones se limitan a zonas de contacto sin pelo (abdomen ventral, zona inguinal, patas).',
        'prevalencia': '15% de los gatos alérgicos',
        'factores_riesgo': ['Collares de plástico o níquel', 'Alfombras sintéticas', 'Productos de limpieza del hogar', 'Plantas del interior'],
        'sintomas_clave': ['Eritema y pápulas en abdomen y patas', 'Lesiones solo en zonas de contacto', 'Sin afectación de zonas cubiertas', 'Resolución al retirar agente causal'],
        'tratamiento_lineas': ['Identificar y eliminar el agente causante', 'Corticoides tópicos o sistémicos en fase aguda', 'Antihistamínicos de apoyo', 'Pruebas de parche para identificar el alérgeno'],
        'criterios_icada': 0,
        'color': '#8e44ad',
        'icono': '🧪'
    }
}


@router.get("/allergy-types")
async def get_allergy_types():
    """Retorna información completa de los 4 tipos de alergia felina."""
    return {
        'tipos': ALLERGY_TYPES,
        'total': len(ALLERGY_TYPES),
        'fuente': 'International Committee on Allergic Diseases of Animals (ICADA) + WSAVA Guidelines 2024'
    }


@router.get("/model/accuracy")
async def get_model_accuracy():
    """Retorna métricas del modelo clínico y visual."""
    cfg = {}
    cfg_path = Path('config.json')
    if cfg_path.exists():
        with open(cfg_path) as f:
            cfg = json.load(f)

    return {
        'clinical_f1': cfg.get('model_accuracy', {}).get('clinical_f1'),
        'clinical_accuracy': cfg.get('model_accuracy', {}).get('clinical_accuracy'),
        'vision_accuracy': cfg.get('model_accuracy', {}).get('vision_accuracy'),
        'vision_model_available': cfg.get('vision_model_available', False),
        'dataset': {
            'clinical_cases': 8000,
            'clinical_classes': 4,
            'vision_images': '~4700 base, ~18000 augmented (con Roboflow)',
            'vision_classes': 6
        },
        'architecture': {
            'clinical': 'XGBoost + Optuna 30 trials + StratifiedKFold 5',
            'vision': 'MobileNetV2 Transfer Learning (ImageNet → Feline)',
            'fusion': 'Weighted Average (clinical 55%, vision 45%)',
            'llm': 'Groq — LLaMA 3.3 70B'
        }
    }
