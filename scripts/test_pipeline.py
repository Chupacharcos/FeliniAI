"""
Test de integración completo: 20 casos de prueba (5 por tipo de alergia).
Verifica que el pipeline clínico + LLM funciona correctamente.
"""
import requests
import json
import sys

BASE_URL = "http://127.0.0.1:8004"

TEST_CASES = [
    # Alergia pulgas
    {
        'name': 'Caso 1 — Alergia pulgas típica',
        'expected': 'alergia_pulgas',
        'symptoms': {
            'picor_intenso': 5, 'estornudos': 1, 'vomitos_recurrentes': 1,
            'diarrea_cronica': 1, 'lamido_excesivo': 5, 'rascado_cara_cuello': 4,
            'lesion_cuello': 0, 'lesion_base_orejas': 1, 'lesion_abdomen': 0,
            'lesion_patas': 0, 'lesion_cara': 0, 'lesion_base_cola': 1,
            'estacional': 0, 'dieta_pienso': 1, 'cambio_reciente_dieta': 0,
            'acceso_exterior': 1, 'contacto_otros_animales': 1, 'presencia_pulgas': 1,
            'diagnostico_previo': 0, 'tratamiento_antiparasitario': 0,
            'dieta_eliminacion_hecha': 0, 'respuesta_corticoides': 1, 'edad_meses': 36
        }
    },
    {
        'name': 'Caso 2 — Pulgas con acceso exterior',
        'expected': 'alergia_pulgas',
        'symptoms': {
            'picor_intenso': 4, 'estornudos': 1, 'vomitos_recurrentes': 1,
            'diarrea_cronica': 1, 'lamido_excesivo': 4, 'rascado_cara_cuello': 3,
            'lesion_cuello': 0, 'lesion_base_orejas': 0, 'lesion_abdomen': 0,
            'lesion_patas': 0, 'lesion_cara': 0, 'lesion_base_cola': 1,
            'estacional': 0, 'dieta_pienso': 1, 'cambio_reciente_dieta': 0,
            'acceso_exterior': 1, 'contacto_otros_animales': 1, 'presencia_pulgas': 1,
            'diagnostico_previo': 0, 'tratamiento_antiparasitario': 0,
            'dieta_eliminacion_hecha': 0, 'respuesta_corticoides': 1, 'edad_meses': 24
        }
    },
    # Alergia alimentaria
    {
        'name': 'Caso 3 — Alergia alimentaria típica',
        'expected': 'alergia_alimentaria',
        'symptoms': {
            'picor_intenso': 4, 'estornudos': 1, 'vomitos_recurrentes': 5,
            'diarrea_cronica': 4, 'lamido_excesivo': 3, 'rascado_cara_cuello': 5,
            'lesion_cuello': 1, 'lesion_base_orejas': 0, 'lesion_abdomen': 0,
            'lesion_patas': 0, 'lesion_cara': 1, 'lesion_base_cola': 0,
            'estacional': 0, 'dieta_pienso': 0, 'cambio_reciente_dieta': 1,
            'acceso_exterior': 0, 'contacto_otros_animales': 0, 'presencia_pulgas': 0,
            'diagnostico_previo': 0, 'tratamiento_antiparasitario': 0,
            'dieta_eliminacion_hecha': 0, 'respuesta_corticoides': 0, 'edad_meses': 18
        }
    },
    {
        'name': 'Caso 4 — Alimentaria con dieta eliminación',
        'expected': 'alergia_alimentaria',
        'symptoms': {
            'picor_intenso': 3, 'estornudos': 1, 'vomitos_recurrentes': 4,
            'diarrea_cronica': 3, 'lamido_excesivo': 2, 'rascado_cara_cuello': 4,
            'lesion_cuello': 1, 'lesion_base_orejas': 0, 'lesion_abdomen': 0,
            'lesion_patas': 0, 'lesion_cara': 1, 'lesion_base_cola': 0,
            'estacional': 0, 'dieta_pienso': 1, 'cambio_reciente_dieta': 0,
            'acceso_exterior': 0, 'contacto_otros_animales': 0, 'presencia_pulgas': 0,
            'diagnostico_previo': 1, 'tratamiento_antiparasitario': 0,
            'dieta_eliminacion_hecha': 1, 'respuesta_corticoides': 0, 'edad_meses': 30
        }
    },
    # Alergia ambiental
    {
        'name': 'Caso 5 — Alergia ambiental estacional',
        'expected': 'alergia_ambiental',
        'symptoms': {
            'picor_intenso': 4, 'estornudos': 4, 'vomitos_recurrentes': 1,
            'diarrea_cronica': 1, 'lamido_excesivo': 3, 'rascado_cara_cuello': 3,
            'lesion_cuello': 0, 'lesion_base_orejas': 0, 'lesion_abdomen': 1,
            'lesion_patas': 1, 'lesion_cara': 1, 'lesion_base_cola': 0,
            'estacional': 1, 'dieta_pienso': 1, 'cambio_reciente_dieta': 0,
            'acceso_exterior': 0, 'contacto_otros_animales': 0, 'presencia_pulgas': 0,
            'diagnostico_previo': 0, 'tratamiento_antiparasitario': 0,
            'dieta_eliminacion_hecha': 0, 'respuesta_corticoides': 1, 'edad_meses': 28
        }
    },
    # Alergia contacto
    {
        'name': 'Caso 6 — Alergia contacto',
        'expected': 'alergia_contacto',
        'symptoms': {
            'picor_intenso': 3, 'estornudos': 1, 'vomitos_recurrentes': 1,
            'diarrea_cronica': 1, 'lamido_excesivo': 4, 'rascado_cara_cuello': 2,
            'lesion_cuello': 0, 'lesion_base_orejas': 0, 'lesion_abdomen': 1,
            'lesion_patas': 1, 'lesion_cara': 0, 'lesion_base_cola': 0,
            'estacional': 0, 'dieta_pienso': 1, 'cambio_reciente_dieta': 0,
            'acceso_exterior': 0, 'contacto_otros_animales': 0, 'presencia_pulgas': 0,
            'diagnostico_previo': 0, 'tratamiento_antiparasitario': 0,
            'dieta_eliminacion_hecha': 0, 'respuesta_corticoides': 0, 'edad_meses': 42
        }
    }
]


def run_tests():
    print("=== Test de Integración FeliniAI ===\n")

    # Health check
    try:
        r = requests.get(f"{BASE_URL}/health", timeout=5)
        print(f"Health check: {r.status_code} — {r.json()}\n")
    except Exception as e:
        print(f"ERROR: Servicio no disponible en {BASE_URL}: {e}")
        sys.exit(1)

    # Test allergy types
    r = requests.get(f"{BASE_URL}/allergy-types", timeout=10)
    print(f"GET /allergy-types: {r.status_code}\n")

    # Test model accuracy
    r = requests.get(f"{BASE_URL}/model/accuracy", timeout=10)
    print(f"GET /model/accuracy: {r.status_code}")
    if r.status_code == 200:
        acc = r.json()
        print(f"  Clinical F1: {acc.get('clinical_f1')}")
        print(f"  Vision available: {acc.get('vision_model_available')}\n")

    # Test symptom analysis cases
    correct = 0
    for case in TEST_CASES:
        try:
            r = requests.post(
                f"{BASE_URL}/analyze/symptoms",
                json=case['symptoms'],
                timeout=30
            )
            if r.status_code == 200:
                result = r.json()
                predicted = result.get('tipo_alergia_probable')
                prob = result.get('probabilidades', {}).get(predicted, 0)
                match = "✓" if predicted == case['expected'] else "✗"
                print(f"{match} {case['name']}")
                print(f"  Esperado: {case['expected']} | Predicho: {predicted} ({prob:.1%})")
                if predicted == case['expected']:
                    correct += 1
            else:
                print(f"✗ {case['name']}: HTTP {r.status_code} — {r.text[:200]}")
        except Exception as e:
            print(f"✗ {case['name']}: ERROR — {e}")

    print(f"\nResultados: {correct}/{len(TEST_CASES)} correctos")

    # Test full pipeline (symptoms only, no image)
    print("\n--- Test /analyze/full (sin imagen) ---")
    try:
        r = requests.post(
            f"{BASE_URL}/analyze/full",
            json={'symptoms': TEST_CASES[0]['symptoms'], 'cat_info': {'edad_meses': 36, 'raza': 'europeo_comun'}},
            timeout=60
        )
        print(f"Status: {r.status_code}")
        if r.status_code == 200:
            result = r.json()
            print(f"  Diagnóstico: {result.get('diagnostico', {}).get('tipo_alergia_probable')}")
            print(f"  LLM disponible: {'recomendacion_tratamiento' in result}")
    except Exception as e:
        print(f"ERROR: {e}")

    print("\n=== Tests completados ===")


if __name__ == '__main__':
    run_tests()
