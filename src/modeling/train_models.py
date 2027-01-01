"""Modelagem Estatística, Machine Learning Calibrado e Diagnóstico — ANAC VRA 2025.

Executa as duas frentes definidas em `docs/escopo.md` sobre a camada `gold`:
- Frente A (Regressão de duração do atraso em minutos, voos realizados):
    1. OLS clássico com erros-padrão robustos à heterocedasticidade (HC3) + VIF
    2. OLS em escala logarítmica (`log1p(max(0, atraso))`) com Duan smearing
- Frente B (Classificação probabilística: atraso > 30 min ou cancelado):
    1. GLM Binomial (Regressão Logística via statsmodels) com Odds Ratios e IC 95%
    2. LightGBM + Calibração de Probabilidades (Platt / Sigmoid e Isotonic em `val`)

Validação estritamente temporal (Out-of-Time):
    - train: Jan–Ago 2025
    - val:   Set–Out 2025 (validação + ajuste da calibração)
    - test:  Nov–Dez 2025 (teste final fora do tempo, incluindo alta temporada de Dez)

Uso:
    python -m src.modeling.train_models
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    roc_auc_score,
    root_mean_squared_error,
)
from statsmodels.stats.outliers_influence import variance_inflation_factor

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

GOLD_PATH = Path("data/gold/features_voos_2025.parquet")
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")
PREDICTIONS_PATH = Path("data/gold/predictions_2025.parquet")

# Features numéricas interpretáveis para os modelos estatísticos (OLS / GLM)
STAT_NUMERIC_COLS = [
    "fim_de_semana",
    "alta_temporada",
    "feriado",
    "vespera_feriado",
    "duracao_prevista_min",
    "numero_assentos",
    "hub_origem",
    "hub_destino",
    "voos_origem_hora",
    "taxa_risco_empresa_30d",
    "atraso_medio_empresa_30d",
    "taxa_risco_origem_30d",
    "atraso_medio_origem_30d",
    "taxa_risco_rota_30d",
    "atraso_medio_rota_30d",
]

# Features completas para LightGBM
LGBM_NUMERIC_COLS = [
    "hora_partida",
    "dia_semana",
    "mes",
    "fim_de_semana",
    "alta_temporada",
    "feriado",
    "vespera_feriado",
    "duracao_prevista_min",
    "numero_assentos",
    "hub_origem",
    "hub_destino",
    "voos_origem_hora",
    "taxa_risco_empresa_30d",
    "atraso_medio_empresa_30d",
    "taxa_risco_origem_30d",
    "atraso_medio_origem_30d",
    "taxa_risco_rota_30d",
    "atraso_medio_rota_30d",
    "vol_voos_origem_30d",
]
LGBM_CAT_COLS = ["icao_empresa", "icao_origem", "icao_destino", "faixa_horaria"]

TOP_EMPRESAS_STAT = ("TAM", "AZU", "GLO", "ACN")


def expected_calibration_error(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Calcula o Expected Calibration Error (ECE) em n_bins uniformes."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(y_prob, bins[1:-1], right=True)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        mask = bin_ids == b
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(y_prob[mask])))
    return float(ece)


def build_stat_design_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Constrói matriz de design interpretável para OLS e GLM Binomial (sem multicolinearidade exata)."""
    X = pd.DataFrame(index=df.index)
    for col in STAT_NUMERIC_COLS:
        X[col] = df[col].astype(float)

    # Dummies de faixa horária (referência: manha)
    for faixa in ("madrugada", "tarde", "noite"):
        X[f"faixa_{faixa}"] = (df["faixa_horaria"] == faixa).astype(float)

    # Dummies das companhias principais (referência: GLO — menor taxa de risco)
    for emp in ("TAM", "AZU", "ACN"):
        X[f"emp_{emp}"] = (df["icao_empresa"] == emp).astype(float)
    X["emp_OUTRAS"] = (~df["icao_empresa"].isin(TOP_EMPRESAS_STAT)).astype(float)

    X = sm.add_constant(X, has_constant="add")
    return X


def compute_vif_table(X: pd.DataFrame, sample_size: int = 50_000) -> pd.DataFrame:
    """Calcula VIF em amostra estratificada/aleatória para diagnóstico de multicolinearidade."""
    X_sample = X.sample(n=min(sample_size, len(X)), random_state=42)
    cols = [c for c in X_sample.columns if c != "const"]
    X_mat = X_sample[cols].to_numpy(dtype=float)
    rows = []
    for idx, col in enumerate(cols):
        vif_val = float(variance_inflation_factor(X_mat, idx))
        rows.append({"feature": col, "vif": round(vif_val, 3)})
    return pd.DataFrame(rows).sort_values("vif", ascending=False).reset_index(drop=True)


def fit_frente_a_regression(df: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.Series]:
    """Frente A: OLS (HC3) e Log-OLS (Duan smearing) para duração do atraso em minutos."""
    reg_df = df.loc[(~df["voo_cancelado"]) & df["alvo_atraso_min"].notna()].copy()
    X_all = build_stat_design_matrix(reg_df)
    y_all = reg_df["alvo_atraso_min"].astype(float)

    train_mask = reg_df["split"] == "train"
    val_mask = reg_df["split"] == "val"
    test_mask = reg_df["split"] == "test"

    X_train, y_train = X_all.loc[train_mask], y_all.loc[train_mask]
    X_val, y_val = X_all.loc[val_mask], y_all.loc[val_mask]
    X_test, y_test = X_all.loc[test_mask], y_all.loc[test_mask]

    logger.info("Frente A — Treinando OLS com erros-padrão robustos HC3 (%d voos realizados)...", len(X_train))
    ols_fit = sm.OLS(y_train, X_train).fit(cov_type="HC3")

    # Diagnóstico VIF
    vif_df = compute_vif_table(X_train)

    # Tabela de coeficientes OLS
    ci = ols_fit.conf_int()
    ols_coef_df = pd.DataFrame(
        {
            "feature": ols_fit.params.index,
            "beta_min": ols_fit.params.values,
            "se_hc3": ols_fit.bse.values,
            "ic95_low": ci[0].values,
            "ic95_high": ci[1].values,
            "p_value": ols_fit.pvalues.values,
        }
    )

    pred_ols_val = ols_fit.predict(X_val)
    pred_ols_test = ols_fit.predict(X_test)

    # Modelo 2: Log-OLS sobre atraso positivo log1p(max(0, atraso)) + Duan smearing
    logger.info("Frente A — Treinando Log-OLS (log1p(max(0, atraso))) + correção de Duan...")
    y_train_pos = np.maximum(0.0, y_train.to_numpy())
    y_train_log = np.log1p(y_train_pos)
    log_ols_fit = sm.OLS(y_train_log, X_train).fit(cov_type="HC3")

    resid_log = y_train_log - log_ols_fit.predict(X_train).to_numpy()
    duan_smearing = float(np.mean(np.exp(resid_log)))

    pred_log_val = np.maximum(0.0, np.expm1(log_ols_fit.predict(X_val).to_numpy()) * duan_smearing)
    pred_log_test = np.maximum(0.0, np.expm1(log_ols_fit.predict(X_test).to_numpy()) * duan_smearing)

    # Previsão OLS para todos os voos do dataset (para uso no app e monitoramento)
    X_full_all = build_stat_design_matrix(df)
    pred_ols_all = pd.Series(ols_fit.predict(X_full_all), index=df.index, name="pred_atraso_min_ols")

    metrics = {
        "ols_hc3": {
            "r2_adj_train": round(float(ols_fit.rsquared_adj), 5),
            "val_mae": round(float(mean_absolute_error(y_val, pred_ols_val)), 3),
            "val_rmse": round(float(root_mean_squared_error(y_val, pred_ols_val)), 3),
            "test_mae": round(float(mean_absolute_error(y_test, pred_ols_test)), 3),
            "test_rmse": round(float(root_mean_squared_error(y_test, pred_ols_test)), 3),
            "max_vif": round(float(vif_df["vif"].max()), 3),
        },
        "log_ols_duan": {
            "r2_adj_train_log": round(float(log_ols_fit.rsquared_adj), 5),
            "duan_smearing_factor": round(duan_smearing, 4),
            "val_mae_pos": round(float(mean_absolute_error(np.maximum(0.0, y_val), pred_log_val)), 3),
            "val_rmse_pos": round(float(root_mean_squared_error(np.maximum(0.0, y_val), pred_log_val)), 3),
            "test_mae_pos": round(float(mean_absolute_error(np.maximum(0.0, y_test), pred_log_test)), 3),
            "test_rmse_pos": round(float(root_mean_squared_error(np.maximum(0.0, y_test), pred_log_test)), 3),
        },
    }

    # Salva parâmetros do OLS para inferência leve no app Streamlit
    ols_payload = {
        "params": {k: float(v) for k, v in ols_fit.params.items()},
        "columns": list(X_train.columns),
    }
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    (MODELS_DIR / "ols_params.json").write_text(json.dumps(ols_payload, indent=2), encoding="utf-8")

    return metrics, ols_coef_df, vif_df, pred_ols_all


def eval_clf_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict[str, float]:
    y_prob_clipped = np.clip(y_prob, 1e-6, 1.0 - 1e-6)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, y_prob_clipped)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_prob_clipped)), 4),
        "brier": round(float(brier_score_loss(y_true, y_prob_clipped)), 5),
        "log_loss": round(float(log_loss(y_true, y_prob_clipped)), 5),
        "ece": round(expected_calibration_error(y_true, y_prob_clipped), 5),
        "mean_pred_prob": round(float(np.mean(y_prob_clipped)), 5),
        "mean_true_rate": round(float(np.mean(y_true)), 5),
    }


def fit_frente_b_classification(
    df: pd.DataFrame,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Frente B: GLM Binomial (statsmodels) + LightGBM calibrado (Platt e Isotonic)."""
    train_mask = df["split"] == "train"
    val_mask = df["split"] == "val"
    test_mask = df["split"] == "test"

    y_all = df["alvo_risco"].to_numpy(dtype=int)
    y_train, y_val, y_test = y_all[train_mask], y_all[val_mask], y_all[test_mask]

    # 1. GLM Binomial (Regressão Logística)
    logger.info("Frente B — Treinando GLM Binomial (Regressão Logística) em %d voos...", int(train_mask.sum()))
    X_stat = build_stat_design_matrix(df)
    glm_fit = sm.GLM(
        y_train,
        X_stat.loc[train_mask],
        family=sm.families.Binomial(),
    ).fit()

    ci = glm_fit.conf_int()
    glm_or_df = pd.DataFrame(
        {
            "feature": glm_fit.params.index,
            "beta_logit": glm_fit.params.values,
            "odds_ratio": np.exp(glm_fit.params.values),
            "or_ic95_low": np.exp(ci[0].values),
            "or_ic95_high": np.exp(ci[1].values),
            "p_value": glm_fit.pvalues.values,
        }
    )

    p_glm_all = glm_fit.predict(X_stat).to_numpy()
    p_glm_val = p_glm_all[val_mask]
    p_glm_test = p_glm_all[test_mask]

    # 2. LightGBM
    logger.info("Frente B — Treinando LightGBM desafiante...")
    X_lgb = df[LGBM_NUMERIC_COLS + LGBM_CAT_COLS].copy()
    cat_categories: dict[str, list[str]] = {}
    for col in LGBM_CAT_COLS:
        X_lgb[col] = X_lgb[col].astype("category")
        cat_categories[col] = list(X_lgb[col].cat.categories)

    lgbm = lgb.LGBMClassifier(
        objective="binary",
        n_estimators=600,
        learning_rate=0.04,
        num_leaves=31,
        min_child_samples=100,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    lgbm.fit(
        X_lgb.loc[train_mask],
        y_train,
        eval_set=[(X_lgb.loc[val_mask], y_val)],
        callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)],
    )

    p_lgb_raw_all = lgbm.predict_proba(X_lgb)[:, 1]
    p_lgb_raw_val = p_lgb_raw_all[val_mask]
    p_lgb_raw_test = p_lgb_raw_all[test_mask]

    # Calibração 1: Platt Scaling (Logistic Regression sobre logit em `val`)
    eps = 1e-6
    logits_val = np.log(np.clip(p_lgb_raw_val, eps, 1 - eps) / (1 - np.clip(p_lgb_raw_val, eps, 1 - eps)))
    logits_all = np.log(np.clip(p_lgb_raw_all, eps, 1 - eps) / (1 - np.clip(p_lgb_raw_all, eps, 1 - eps)))
    platt = LogisticRegression(C=1e6, solver="lbfgs")
    platt.fit(logits_val.reshape(-1, 1), y_val)
    p_lgb_platt_all = platt.predict_proba(logits_all.reshape(-1, 1))[:, 1]

    # Calibração 2: Isotonic Regression em `val`
    iso = IsotonicRegression(out_of_bounds="clip")
    iso.fit(p_lgb_raw_val, y_val)
    p_lgb_iso_all = iso.predict(p_lgb_raw_all)

    # Seleciona melhor calibrador pelo Brier Score em `val` (sem olhar `test`)
    brier_platt_val = brier_score_loss(y_val, p_lgb_platt_all[val_mask])
    brier_iso_val = brier_score_loss(y_val, p_lgb_iso_all[val_mask])
    if brier_iso_val <= brier_platt_val:
        best_cal_name = "isotonic"
        best_cal_model = iso
        p_lgb_best_all = p_lgb_iso_all
    else:
        best_cal_name = "platt"
        best_cal_model = platt
        p_lgb_best_all = p_lgb_platt_all

    logger.info(
        "Calibração selecionada em val: %s (Brier Platt=%.5f | Brier Isotonic=%.5f)",
        best_cal_name,
        brier_platt_val,
        brier_iso_val,
    )

    metrics = {
        "glm_binomial": {
            "val": eval_clf_metrics(y_val, p_glm_val),
            "test": eval_clf_metrics(y_test, p_glm_test),
        },
        "lgbm_raw": {
            "best_iteration": int(lgbm.best_iteration_),
            "val": eval_clf_metrics(y_val, p_lgb_raw_val),
            "test": eval_clf_metrics(y_test, p_lgb_raw_test),
        },
        "lgbm_platt": {
            "val": eval_clf_metrics(y_val, p_lgb_platt_all[val_mask]),
            "test": eval_clf_metrics(y_test, p_lgb_platt_all[test_mask]),
        },
        "lgbm_isotonic": {
            "val": eval_clf_metrics(y_val, p_lgb_iso_all[val_mask]),
            "test": eval_clf_metrics(y_test, p_lgb_iso_all[test_mask]),
        },
        "selected_calibrator": best_cal_name,
    }

    # Importância de features do LightGBM
    feat_imp = pd.DataFrame(
        {
            "feature": LGBM_NUMERIC_COLS + LGBM_CAT_COLS,
            "importance_gain": lgbm.booster_.feature_importance(importance_type="gain"),
            "importance_split": lgbm.booster_.feature_importance(importance_type="split"),
        }
    ).sort_values("importance_gain", ascending=False)
    feat_imp.to_csv(REPORTS_DIR / "lgbm_feature_importance.csv", index=False)

    # Salva bundle do modelo para o app Streamlit
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "lgbm": lgbm,
            "calibrator_name": best_cal_name,
            "calibrator": best_cal_model,
            "numeric_cols": LGBM_NUMERIC_COLS,
            "cat_cols": LGBM_CAT_COLS,
            "cat_categories": cat_categories,
        },
        MODELS_DIR / "lgbm_calibrated.joblib",
    )

    preds_df = pd.DataFrame(
        {
            "prob_glm": p_glm_all,
            "prob_lgbm_raw": p_lgb_raw_all,
            "prob_lgbm_cal": p_lgb_best_all,
        },
        index=df.index,
    )
    return metrics, glm_or_df, preds_df


def run_training(gold_path: Path = GOLD_PATH) -> dict:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Carregando camada gold: %s", gold_path)
    df = pd.read_parquet(gold_path)

    metrics_a, ols_coef_df, vif_df, pred_ols_all = fit_frente_a_regression(df)
    metrics_b, glm_or_df, preds_b = fit_frente_b_classification(df)

    # Salva artefatos analíticos
    ols_coef_df.to_csv(REPORTS_DIR / "ols_coefficients.csv", index=False)
    vif_df.to_csv(REPORTS_DIR / "ols_vif.csv", index=False)
    glm_or_df.to_csv(REPORTS_DIR / "glm_odds_ratios.csv", index=False)

    summary = {
        "n_total": int(len(df)),
        "splits": df["split"].value_counts().to_dict(),
        "frente_a_regressao": metrics_a,
        "frente_b_classificacao": metrics_b,
    }
    (REPORTS_DIR / "metrics_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    # Salva previsões completas para monitoramento (PSI/drift) e app
    pred_out = df[
        [
            "ano",
            "mes",
            "data_partida",
            "split",
            "icao_empresa",
            "icao_origem",
            "icao_destino",
            "faixa_horaria",
            "alta_temporada",
            "voos_origem_hora",
            "duracao_prevista_min",
            "taxa_risco_empresa_30d",
            "taxa_risco_origem_30d",
            "taxa_risco_rota_30d",
            "alvo_atraso_min",
            "voo_cancelado",
            "alvo_risco",
        ]
    ].copy()
    pred_out["pred_atraso_min_ols"] = pred_ols_all.values
    pred_out["prob_glm"] = preds_b["prob_glm"].values
    pred_out["prob_lgbm_raw"] = preds_b["prob_lgbm_raw"].values
    pred_out["prob_lgbm_cal"] = preds_b["prob_lgbm_cal"].values

    PREDICTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
    pred_out.to_parquet(PREDICTIONS_PATH, index=False, compression="snappy")
    logger.info("Previsões salvas em %s (%d linhas)", PREDICTIONS_PATH, len(pred_out))
    logger.info("Resumo de métricas salvo em %s", REPORTS_DIR / "metrics_summary.json")
    return summary


if __name__ == "__main__":
    result = run_training()
    print(json.dumps(result, indent=2, ensure_ascii=False))
