"""
Genera dataset sintético clínico basado en los 10 criterios ICADA
+ guías veterinarias WSAVA para alergia felina.
4 clases: alergia_pulgas / alergia_alimentaria / alergia_ambiental / alergia_contacto
Output: data/clinical/synthetic_cases.parquet
"""
import numpy as np
import pandas as pd
import json
import os
import sys

np.random.seed(42)
N = 8000

def generate_cases():
    cases = []
    classes = ['alergia_pulgas', 'alergia_alimentaria', 'alergia_ambiental', 'alergia_contacto']
    weights = [0.35, 0.25, 0.25, 0.15]

    for i in range(N):
        cls = np.random.choice(classes, p=weights)

        # --- SÍNTOMAS PRIMARIOS (escala 1-5) ---
        picor_intenso = _symptom(cls, {
            'alergia_pulgas': (4, 5), 'alergia_alimentaria': (3, 5),
            'alergia_ambiental': (3, 4), 'alergia_contacto': (2, 4)
        })
        estornudos = _symptom(cls, {
            'alergia_pulgas': (1, 2), 'alergia_alimentaria': (1, 2),
            'alergia_ambiental': (3, 5), 'alergia_contacto': (1, 2)
        })
        vomitos_recurrentes = _symptom(cls, {
            'alergia_pulgas': (1, 2), 'alergia_alimentaria': (3, 5),
            'alergia_ambiental': (1, 2), 'alergia_contacto': (1, 2)
        })
        diarrea_cronica = _symptom(cls, {
            'alergia_pulgas': (1, 2), 'alergia_alimentaria': (3, 5),
            'alergia_ambiental': (1, 2), 'alergia_contacto': (1, 2)
        })
        lamido_excesivo = _symptom(cls, {
            'alergia_pulgas': (4, 5), 'alergia_alimentaria': (2, 4),
            'alergia_ambiental': (3, 4), 'alergia_contacto': (3, 5)
        })
        rascado_cara_cuello = _symptom(cls, {
            'alergia_pulgas': (3, 4), 'alergia_alimentaria': (4, 5),
            'alergia_ambiental': (3, 5), 'alergia_contacto': (2, 4)
        })

        # --- LOCALIZACIÓN DE LESIONES (multi-label binario) ---
        lesion_cuello = _binary(cls, {'alergia_pulgas': 0.5, 'alergia_alimentaria': 0.7, 'alergia_ambiental': 0.4, 'alergia_contacto': 0.5})
        lesion_base_orejas = _binary(cls, {'alergia_pulgas': 0.6, 'alergia_alimentaria': 0.5, 'alergia_ambiental': 0.3, 'alergia_contacto': 0.4})
        lesion_abdomen = _binary(cls, {'alergia_pulgas': 0.3, 'alergia_alimentaria': 0.4, 'alergia_ambiental': 0.5, 'alergia_contacto': 0.6})
        lesion_patas = _binary(cls, {'alergia_pulgas': 0.2, 'alergia_alimentaria': 0.3, 'alergia_ambiental': 0.6, 'alergia_contacto': 0.7})
        lesion_cara = _binary(cls, {'alergia_pulgas': 0.3, 'alergia_alimentaria': 0.6, 'alergia_ambiental': 0.5, 'alergia_contacto': 0.3})
        lesion_base_cola = _binary(cls, {'alergia_pulgas': 0.85, 'alergia_alimentaria': 0.1, 'alergia_ambiental': 0.15, 'alergia_contacto': 0.1})

        # --- ESTACIONALIDAD ---
        # ambiental es estacional (pólenes), el resto perenne
        estacional = _binary(cls, {'alergia_pulgas': 0.2, 'alergia_alimentaria': 0.1, 'alergia_ambiental': 0.7, 'alergia_contacto': 0.4})

        # --- DIETA Y ACCESO ---
        dieta_pienso = np.random.choice([0, 1], p=[0.3, 0.7])
        cambio_reciente_dieta = _binary(cls, {'alergia_pulgas': 0.1, 'alergia_alimentaria': 0.4, 'alergia_ambiental': 0.1, 'alergia_contacto': 0.1})
        acceso_exterior = _binary(cls, {'alergia_pulgas': 0.8, 'alergia_alimentaria': 0.3, 'alergia_ambiental': 0.5, 'alergia_contacto': 0.4})
        contacto_otros_animales = _binary(cls, {'alergia_pulgas': 0.7, 'alergia_alimentaria': 0.2, 'alergia_ambiental': 0.3, 'alergia_contacto': 0.2})

        # --- PRESENCIA DE PULGAS ---
        presencia_pulgas = _binary(cls, {'alergia_pulgas': 0.75, 'alergia_alimentaria': 0.1, 'alergia_ambiental': 0.15, 'alergia_contacto': 0.1})

        # --- HISTORIA VETERINARIA ---
        diagnostico_previo = _binary(cls, {'alergia_pulgas': 0.4, 'alergia_alimentaria': 0.3, 'alergia_ambiental': 0.3, 'alergia_contacto': 0.2})
        tratamiento_antiparasitario = _binary(cls, {'alergia_pulgas': 0.6, 'alergia_alimentaria': 0.2, 'alergia_ambiental': 0.2, 'alergia_contacto': 0.15})
        dieta_eliminacion_hecha = _binary(cls, {'alergia_pulgas': 0.1, 'alergia_alimentaria': 0.4, 'alergia_ambiental': 0.1, 'alergia_contacto': 0.1})
        respuesta_corticoides = _binary(cls, {'alergia_pulgas': 0.5, 'alergia_alimentaria': 0.4, 'alergia_ambiental': 0.6, 'alergia_contacto': 0.5})

        # --- DATOS DEL GATO ---
        edad_meses = int(np.random.normal(
            {'alergia_pulgas': 36, 'alergia_alimentaria': 24, 'alergia_ambiental': 30, 'alergia_contacto': 30}[cls],
            12
        ))
        edad_meses = max(6, min(180, edad_meses))

        # --- CRITERIOS ICADA (10 criterios oficiales codificados) ---
        icada_inicio_joven = int(edad_meses < 36)
        icada_indoor = int(1 - acceso_exterior)
        icada_mejora_corticoides = respuesta_corticoides
        icada_prurito_cronica = int(picor_intenso >= 3)
        icada_cara_patas_afectada = int(lesion_cara or lesion_patas)
        icada_sin_lesiones_dorso = _binary(cls, {'alergia_pulgas': 0.3, 'alergia_alimentaria': 0.6, 'alergia_ambiental': 0.6, 'alergia_contacto': 0.7})
        icada_prueba_dieta_negativa = _binary(cls, {'alergia_pulgas': 0.7, 'alergia_alimentaria': 0.2, 'alergia_ambiental': 0.7, 'alergia_contacto': 0.7})
        icada_sin_sarcoptes = int(1 - presencia_pulgas)
        icada_sin_dermatofitos = np.random.choice([0, 1], p=[0.05, 0.95])
        icada_historia_familiar = np.random.choice([0, 1], p=[0.7, 0.3])

        cases.append({
            'picor_intenso': picor_intenso,
            'estornudos': estornudos,
            'vomitos_recurrentes': vomitos_recurrentes,
            'diarrea_cronica': diarrea_cronica,
            'lamido_excesivo': lamido_excesivo,
            'rascado_cara_cuello': rascado_cara_cuello,
            'lesion_cuello': lesion_cuello,
            'lesion_base_orejas': lesion_base_orejas,
            'lesion_abdomen': lesion_abdomen,
            'lesion_patas': lesion_patas,
            'lesion_cara': lesion_cara,
            'lesion_base_cola': lesion_base_cola,
            'estacional': estacional,
            'dieta_pienso': dieta_pienso,
            'cambio_reciente_dieta': cambio_reciente_dieta,
            'acceso_exterior': acceso_exterior,
            'contacto_otros_animales': contacto_otros_animales,
            'presencia_pulgas': presencia_pulgas,
            'diagnostico_previo': diagnostico_previo,
            'tratamiento_antiparasitario': tratamiento_antiparasitario,
            'dieta_eliminacion_hecha': dieta_eliminacion_hecha,
            'respuesta_corticoides': respuesta_corticoides,
            'edad_meses': edad_meses,
            'icada_inicio_joven': icada_inicio_joven,
            'icada_indoor': icada_indoor,
            'icada_mejora_corticoides': icada_mejora_corticoides,
            'icada_prurito_cronica': icada_prurito_cronica,
            'icada_cara_patas_afectada': icada_cara_patas_afectada,
            'icada_sin_lesiones_dorso': icada_sin_lesiones_dorso,
            'icada_prueba_dieta_negativa': icada_prueba_dieta_negativa,
            'icada_sin_sarcoptes': icada_sin_sarcoptes,
            'icada_sin_dermatofitos': icada_sin_dermatofitos,
            'icada_historia_familiar': icada_historia_familiar,
            'tipo_alergia': cls
        })

    return pd.DataFrame(cases)


def _symptom(cls, ranges):
    lo, hi = ranges[cls]
    v = int(np.random.normal((lo + hi) / 2, 0.7))
    return max(1, min(5, v))


def _binary(cls, probs):
    return int(np.random.random() < probs[cls])


if __name__ == '__main__':
    os.makedirs('data/clinical', exist_ok=True)
    df = generate_cases()
    df.to_parquet('data/clinical/synthetic_cases.parquet', index=False)

    print(f"Dataset generado: {len(df)} casos")
    print(df['tipo_alergia'].value_counts())
    print(f"\nFeatures: {len(df.columns) - 1}")
    print("Guardado en data/clinical/synthetic_cases.parquet")
