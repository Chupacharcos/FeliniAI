"""
Entrena XGBoost classifier sobre el dataset sintético clínico.
StratifiedKFold 5 folds + Optuna 30 trials.
Output: models/xgb_allergy_classifier.pkl, models/label_encoder.pkl
También genera static/shap_allergy.png
"""
import sys
import os
import json
import pickle
import numpy as np
import pandas as pd
import xgboost as xgb
import shap
import optuna
import warnings
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score, accuracy_score, classification_report
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')
optuna.logging.set_verbosity(optuna.logging.WARNING)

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

def main():
    print("=== FeliniAI — Entrenamiento Clínico XGBoost ===")

    df = pd.read_parquet('data/clinical/synthetic_cases.parquet')
    X = df[FEATURE_COLS].values
    y_raw = df['tipo_alergia'].values

    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    print(f"Clases: {le.classes_}")
    print(f"Distribución: {dict(zip(le.classes_, np.bincount(y)))}")

    # --- Optuna hyperparameter search ---
    print("\nOptimizando hiperparámetros con Optuna (30 trials)...")

    def objective(trial):
        params = {
            'n_estimators': trial.suggest_int('n_estimators', 100, 400),
            'max_depth': trial.suggest_int('max_depth', 3, 8),
            'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3, log=True),
            'subsample': trial.suggest_float('subsample', 0.6, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 10),
            'gamma': trial.suggest_float('gamma', 0, 0.5),
            'reg_alpha': trial.suggest_float('reg_alpha', 0, 1.0),
            'reg_lambda': trial.suggest_float('reg_lambda', 0.5, 2.0),
            'use_label_encoder': False,
            'eval_metric': 'mlogloss',
            'random_state': 42,
            'tree_method': 'hist'
        }
        clf = xgb.XGBClassifier(**params)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        scores = cross_val_score(clf, X, y, cv=cv, scoring='f1_macro', n_jobs=-1)
        return scores.mean()

    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=30, show_progress_bar=False)

    best_params = study.best_params
    best_params.update({'use_label_encoder': False, 'eval_metric': 'mlogloss',
                        'random_state': 42, 'tree_method': 'hist'})
    print(f"Mejor F1 macro CV: {study.best_value:.4f}")
    print(f"Mejor params: {best_params}")

    # --- Train final model ---
    print("\nEntrenando modelo final...")
    clf = xgb.XGBClassifier(**best_params)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(clf, X, y, cv=cv, scoring='f1_macro', n_jobs=-1)
    print(f"CV F1 macro: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    # La accuracy también por validación cruzada: la de entrenamiento que se
    # calcula más abajo mide memorización, no generalización, y publicarla sin
    # más daba a entender un 0.99 de rendimiento que el modelo no tiene.
    cv_acc = cross_val_score(clf, X, y, cv=cv, scoring='accuracy', n_jobs=-1)
    print(f"CV accuracy : {cv_acc.mean():.4f} ± {cv_acc.std():.4f}")

    clf.fit(X, y)

    y_pred = clf.predict(X)
    train_acc = accuracy_score(y, y_pred)
    train_f1 = f1_score(y, y_pred, average='macro')
    print(f"\nTrain accuracy: {train_acc:.4f} | Train F1 macro: {train_f1:.4f}")
    print("\nClassification Report:")
    print(classification_report(y, y_pred, target_names=le.classes_))

    # --- SHAP ---
    print("\nCalculando SHAP values...")
    os.makedirs('static', exist_ok=True)
    explainer = shap.TreeExplainer(clf)
    shap_sample = X[:500]
    shap_values = explainer.shap_values(shap_sample)

    # Summary plot para la clase pulgas (más representativa)
    fig, ax = plt.subplots(figsize=(10, 8))
    shap.summary_plot(
        shap_values[0] if isinstance(shap_values, list) else shap_values,
        shap_sample,
        feature_names=FEATURE_COLS,
        show=False,
        max_display=20
    )
    plt.title('SHAP — Factores diagnósticos (Alergia pulgas)', fontsize=12, pad=10)
    plt.tight_layout()
    plt.savefig('static/shap_allergy.png', dpi=150, bbox_inches='tight',
                facecolor='white', edgecolor='none')
    plt.close()
    print("SHAP plot guardado en static/shap_allergy.png")

    # --- Guardar modelos ---
    os.makedirs('models', exist_ok=True)
    with open('models/xgb_allergy_classifier.pkl', 'wb') as f:
        pickle.dump(clf, f)
    with open('models/label_encoder.pkl', 'wb') as f:
        pickle.dump(le, f)
    print("Modelos guardados en models/")

    # --- Actualizar config.json ---
    with open('config.json') as f:
        cfg = json.load(f)
    cfg['model_accuracy']['clinical_f1'] = round(float(cv_scores.mean()), 4)
    cfg['model_accuracy']['clinical_accuracy'] = round(float(cv_acc.mean()), 4)
    # Se conserva la de entrenamiento con nombre explícito: sirve para detectar
    # sobreajuste (si se dispara respecto a la de CV), no para publicarla.
    cfg['model_accuracy']['clinical_train_accuracy'] = round(float(train_acc), 4)
    with open('config.json', 'w') as f:
        json.dump(cfg, f, indent=2)
    print(f"\nConfig actualizado: clinical_f1={cv_scores.mean():.4f}")
    print("\n=== Entrenamiento completado ===")

if __name__ == '__main__':
    main()
