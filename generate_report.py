#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Generate a publication-style model performance report from CV JSON results.

Expected input schema: the JSON emitted by run_models.py, containing
``fold_results`` rows with repetition, fold, model, and metrics (r2, rmse,
mape_percent). The report includes descriptive tables, a three-metric composite
score, repeated-CV statistical comparisons, and figures.

Usage:
    python generate_report.py
    python generate_report.py --input results/model_results.json --output-dir results/report
"""
from __future__ import annotations

import argparse
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent
DEFAULT_INPUTS = [
    ROOT / "results" / "model_results.json",
    ROOT / "results" / "model_results.JSON",
    ROOT / "model_results.json",
    ROOT / "results" / "run_models_results.json",
]
METRICS = ["r2", "rmse", "mape_percent"]
METRIC_LABELS = {"r2": "R²", "rmse": "RMSE", "mape_percent": "MAPE (%)"}
DIRECTIONS = {"r2": "higher", "rmse": "lower", "mape_percent": "lower"}
DISPLAY_NAMES = {
    "linear_regression": "Regressão linear",
    "knn_regressor": "KNN (k=5)",
    "support_vector_regressor": "SVR (RBF)",
    "random_forest_regressor": "Random Forest",
}


def display_name(model: str) -> str:
    return DISPLAY_NAMES.get(model, model.replace("_", " ").title())


def parse_args():
    parser = argparse.ArgumentParser(description="Gera relatorio comparativo e estatistico de modelos a partir de JSON.")
    parser.add_argument("--input", type=Path, default=None, help="Arquivo JSON de entrada (run_models_results.json ou model_results.json).")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "performance_report", help="Pasta de saida para Markdown e figuras.")
    parser.add_argument("--bootstrap-resamples", type=int, default=5000, help="Reamostragens bootstrap pareadas por repeticao para IC do score composto.")
    parser.add_argument("--seed", type=int, default=2026, help="Semente do bootstrap para reproducibilidade.")
    return parser.parse_args()


def choose_input(user_path: Path | None) -> Path:
    if user_path is not None:
        path = user_path if user_path.is_absolute() else ROOT / user_path
        if not path.is_file():
            raise FileNotFoundError(f"Arquivo de entrada nao encontrado: {path}")
        return path
    for candidate in DEFAULT_INPUTS:
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("Nao encontrei JSON de resultados. Informe --input, por exemplo --input results/run_models_results.json.")


def load_rows(path: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        payload = json.load(stream)
    rows = payload.get("fold_results")
    if not isinstance(rows, list) or not rows:
        raise ValueError("JSON nao contem uma lista nao vazia em 'fold_results'.")
    normalized = []
    for row in rows:
        metric_values = row.get("metrics", {})
        missing = [m for m in METRICS if metric_values.get(m) is None]
        if missing:
            raise ValueError(f"Registro sem metricas necessarias {missing}: {row}")
        normalized.append({
            "repetition": int(row["repetition"]),
            "fold": int(row["fold"]),
            "model": str(row["model"]),
            **{m: float(metric_values[m]) for m in METRICS},
        })
    df = pd.DataFrame(normalized)
    if df.duplicated(["repetition", "fold", "model"]).any():
        raise ValueError("Ha repeticoes de linhas para a mesma combinacao repeticao/fold/modelo.")
    models = sorted(df["model"].unique().tolist())
    keys = df.groupby(["repetition", "fold"])["model"].nunique()
    if len(models) < 2 or not (keys == len(models)).all():
        raise ValueError("Cada repeticao/fold deve conter resultado de todos os modelos; sao necessarios pelo menos dois modelos.")
    return df, payload


def add_composite_score(df: pd.DataFrame) -> pd.DataFrame:
    """Equal-weight score in [0,100], calculated within each matched fold.

    R2 utility is clipped to [0,1]; error utilities are best error / model error.
    This makes the score relative to the models evaluated in the same fold while
    retaining clear, monotone reward for better performance on each metric.
    """
    result = df.copy()
    result["r2_utility"] = result["r2"].clip(lower=0.0, upper=1.0)
    for metric in ("rmse", "mape_percent"):
        best = result.groupby(["repetition", "fold"])[metric].transform("min")
        denom = result[metric].replace(0, np.nan)
        ratio = best / denom
        # If all errors in a fold are exactly zero, all methods are perfect on it.
        result[f"{metric}_utility"] = ratio.where(denom.notna(), np.where(best.eq(0), 1.0, 0.0)).clip(0.0, 1.0)
    result["composite_score"] = 100.0 * result[["r2_utility", "rmse_utility", "mape_percent_utility"]].mean(axis=1)
    return result


def bh_holm(p_values: list[float]) -> list[float]:
    """Holm step-down adjusted p-values, returned in original order."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adjusted_sorted = np.empty(m, dtype=float)
    running = 0.0
    for rank, idx in enumerate(order):
        value = min(1.0, (m - rank) * p[idx])
        running = max(running, value)
        adjusted_sorted[rank] = running
    adjusted = np.empty(m, dtype=float)
    for rank, idx in enumerate(order):
        adjusted[idx] = adjusted_sorted[rank]
    return adjusted.tolist()


def paired_stat_tests(df: pd.DataFrame, models: list[str]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Friedman omnibus and paired Wilcoxon post-hoc on repeat-level means.

    Within each repetition, the five fold scores are averaged first. The repeated
    CV folds themselves are not treated as independent observations for tests.
    """
    repeat_means = df.groupby(["repetition", "model"], as_index=False)[METRICS + ["composite_score"]].mean()
    omnibus = {}
    pairwise_rows = []
    tested = METRICS + ["composite_score"]
    for metric in tested:
        arrays = [repeat_means.loc[repeat_means.model == m].sort_values("repetition")[metric].to_numpy() for m in models]
        if any(len(a) != len(arrays[0]) for a in arrays):
            raise ValueError(f"Numero de repeticoes inconsistente para {metric}.")
        if len(arrays) < 3:
            omnibus[metric] = {"statistic": None, "p_value": None, "note": "Friedman requer ao menos 3 modelos."}
        else:
            try:
                test = stats.friedmanchisquare(*arrays)
                omnibus[metric] = {"statistic": float(test.statistic), "p_value": float(test.pvalue), "n_repetitions": int(len(arrays[0]))}
            except ValueError as exc:
                omnibus[metric] = {"statistic": None, "p_value": None, "note": str(exc)}
        start = len(pairwise_rows)
        for i, model_a in enumerate(models):
            for model_b in models[i + 1:]:
                a = repeat_means.loc[repeat_means.model == model_a].sort_values("repetition")[metric].to_numpy()
                b = repeat_means.loc[repeat_means.model == model_b].sort_values("repetition")[metric].to_numpy()
                delta = a - b
                try:
                    test = stats.wilcoxon(a, b, alternative="two-sided", method="exact", zero_method="wilcox")
                    stat, pvalue = float(test.statistic), float(test.pvalue)
                except (ValueError, ZeroDivisionError):
                    stat, pvalue = 0.0, 1.0
                pairwise_rows.append({
                    "metric": metric,
                    "model_a": model_a,
                    "model_b": model_b,
                    "mean_difference_a_minus_b": float(np.mean(delta)),
                    "wilcoxon_statistic": stat,
                    "p_value": pvalue,
                    "n_paired_repetitions": int(len(a)),
                })
        adjusted = bh_holm([row["p_value"] for row in pairwise_rows[start:]])
        for offset, p_adj in enumerate(adjusted, start=start):
            pairwise_rows[offset]["p_holm"] = p_adj
            pairwise_rows[offset]["significant_0_05"] = bool(p_adj < 0.05)
    return pd.DataFrame(pairwise_rows), omnibus


def bootstrap_score_ci(df: pd.DataFrame, models: list[str], n_resamples: int, seed: int) -> dict[str, dict[str, float]]:
    """Paired bootstrap confidence intervals over repetition-level composite means."""
    pivot = df.groupby(["repetition", "model"])["composite_score"].mean().unstack("model").reindex(columns=models)
    values = pivot.to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    output = {}
    for j, model in enumerate(models):
        sample_means = np.empty(n_resamples)
        for b in range(n_resamples):
            indexes = rng.integers(0, len(values), size=len(values))
            sample_means[b] = values[indexes, j].mean()
        output[model] = {"mean": float(values[:, j].mean()), "ci95_low": float(np.quantile(sample_means, 0.025)), "ci95_high": float(np.quantile(sample_means, 0.975))}
    return output


def make_figures(df: pd.DataFrame, models: list[str], outdir: Path):
    plt.style.use("seaborn-v0_8-whitegrid")
    colors = ["#17365D", "#2F75B5", "#70AD47", "#ED7D31", "#8064A2", "#5B9BD5"]
    palette = {m: colors[i % len(colors)] for i, m in enumerate(models)}
    labels = {m: display_name(m) for m in models}

    # Figure 1: distributions of fold-level metrics, with all folds visible as points.
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.7), constrained_layout=True)
    for ax, metric in zip(axes, METRICS):
        data = [df.loc[df.model == m, metric].to_numpy() for m in models]
        bp = ax.boxplot(data, patch_artist=True, tick_labels=[labels[m] for m in models], showfliers=False)
        for patch, model in zip(bp["boxes"], models):
            patch.set_facecolor(palette[model]); patch.set_alpha(0.7)
        for i, model in enumerate(models, start=1):
            yy = df.loc[df.model == model, metric].to_numpy()
            # deterministic, small horizontal offsets to expose repeated observations
            offsets = np.linspace(-0.09, 0.09, len(yy)) if len(yy) > 1 else [0]
            ax.scatter(i + offsets, yy, s=10, alpha=0.35, color=palette[model], edgecolors="none")
        ax.set_title(METRIC_LABELS[metric], fontsize=12, fontweight="bold")
        ax.tick_params(axis="x", rotation=25, labelsize=8)
        ax.set_ylabel("Score por fold")
    fig.suptitle("Distribuição das métricas nos folds repetidos", fontsize=14, fontweight="bold")
    fig.savefig(outdir / "metric_distributions.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Figure 2: composite score with fold-level interval and repetition means.
    fig, ax = plt.subplots(figsize=(8.0, 4.8), constrained_layout=True)
    means = df.groupby("model")["composite_score"].mean().reindex(models)
    std = df.groupby("model")["composite_score"].std().reindex(models)
    bars = ax.bar([labels[m] for m in models], means.values, yerr=std.values, capsize=5,
                  color=[palette[m] for m in models], edgecolor="#243447", linewidth=0.6)
    ax.set_ylabel("Índice composto (0–100)")
    ax.set_title("Desempenho agregado — média ± DP entre folds", fontsize=13, fontweight="bold")
    ax.set_ylim(0, 105)
    for bar, value, error in zip(bars, means.values, std.values):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + error + 1.2, f"{value:.1f}", ha="center", va="bottom", fontsize=10)
    ax.tick_params(axis="x", rotation=18)
    fig.savefig(outdir / "composite_score.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Figure 3: metric means, direction-normalized to best model = 1 for compact comparison.
    norm = pd.DataFrame(index=models)
    for metric in METRICS:
        means_metric = df.groupby("model")[metric].mean().reindex(models)
        if DIRECTIONS[metric] == "higher":
            best = means_metric.max()
            norm[METRIC_LABELS[metric]] = means_metric / best if best != 0 else 1.0
        else:
            best = means_metric.min()
            norm[METRIC_LABELS[metric]] = best / means_metric.replace(0, np.nan)
    fig, ax = plt.subplots(figsize=(7.5, 4.7), constrained_layout=True)
    color_floor = max(0.0, float(np.nanmin(norm.to_numpy())) - 0.01)
    im = ax.imshow(norm.to_numpy(), cmap="Blues", vmin=color_floor, vmax=1, aspect="auto")
    ax.set_xticks(range(len(norm.columns)), labels=norm.columns)
    ax.set_yticks(range(len(models)), labels=[labels[m] for m in models])
    for i in range(norm.shape[0]):
        for j in range(norm.shape[1]):
            value = norm.iloc[i, j]
            ax.text(j, i, "—" if pd.isna(value) else f"{value:.3f}", ha="center", va="center", color="black", fontsize=10)
    ax.set_title("Qualidade relativa por métrica (1,0 = melhor média)", fontsize=13, fontweight="bold")
    fig.colorbar(im, ax=ax, label="Razão em relação ao melhor modelo")
    fig.savefig(outdir / "relative_performance_heatmap.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    return ["metric_distributions.png", "composite_score.png", "relative_performance_heatmap.png"]


def fmt_mean_std(series: pd.Series, digits: int = 4) -> str:
    return f"{series.mean():.{digits}f} ± {series.std(ddof=1):.{digits}f}"


def fmt_p(value: float | None) -> str:
    if value is None or not np.isfinite(value):
        return "—"
    if value < 0.001:
        return "< 0,001"
    return f"{value:.3f}".replace(".", ",")


def safe_md_table(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=False)
    except ImportError:
        headers = list(df.columns)
        lines = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
        for row in df.itertuples(index=False, name=None):
            lines.append("| " + " | ".join(str(x) for x in row) + " |")
        return "\n".join(lines)


def build_report(input_path: Path, df: pd.DataFrame, payload: dict[str, Any], outdir: Path,
                 n_bootstrap: int, bootstrap_seed: int) -> Path:
    df = add_composite_score(df)
    models = sorted(df.model.unique().tolist())
    metric_rows = []
    for model in models:
        part = df[df.model == model]
        metric_rows.append({
            "Modelo": display_name(model),
            "R² (média ± DP)": fmt_mean_std(part.r2),
            "RMSE (média ± DP)": fmt_mean_std(part.rmse),
            "MAPE % (média ± DP)": fmt_mean_std(part.mape_percent, 3),
            "Índice composto /100 (média ± DP)": fmt_mean_std(part.composite_score, 2),
            "Folds": len(part),
        })
    summary_table = pd.DataFrame(metric_rows)

    pairwise, omnibus = paired_stat_tests(df, models)
    bootstrap = bootstrap_score_ci(df, models, n_bootstrap, bootstrap_seed)
    comp_ci = pd.DataFrame([
        {"Modelo": display_name(model), "Média": f"{v['mean']:.2f}", "IC bootstrap 95%": f"[{v['ci95_low']:.2f}, {v['ci95_high']:.2f}]"}
        for model, v in bootstrap.items()
    ])

    omnibus_table = pd.DataFrame([
        {"Métrica": METRIC_LABELS.get(metric, "Índice composto"),
         "Teste": "Friedman χ²",
         "Estatística": "—" if info.get("statistic") is None else f"{info['statistic']:.3f}",
         "p-valor": fmt_p(info.get("p_value")),
         "n (repetições)": info.get("n_repetitions", df.repetition.nunique()),
         "Observação": info.get("note", "")}
        for metric, info in omnibus.items()
    ])

    pair_table = pairwise.copy()
    if not pair_table.empty:
        pair_table["Métrica"] = pair_table.metric.map({**METRIC_LABELS, "composite_score": "Índice composto"})
        pair_table["Comparação pareada"] = pair_table.model_a.map(display_name) + " vs. " + pair_table.model_b.map(display_name)
        pair_table["Diferença média A−B"] = pair_table.mean_difference_a_minus_b.map(lambda x: f"{x:.4f}")
        pair_table["p"] = pair_table.p_value.map(fmt_p)
        pair_table["p Holm"] = pair_table.p_holm.map(fmt_p)
        pair_table["Significativo (α=0,05)"] = pair_table.significant_0_05.map(lambda x: "Sim" if x else "Não")
        pair_table = pair_table[["Métrica", "Comparação pareada", "Diferença média A−B", "p", "p Holm", "Significativo (α=0,05)"]]

    figure_names = make_figures(df, models, outdir)
    config = payload.get("configuration", {})
    metadata = payload.get("metadata", {})
    repetitions = int(df.repetition.nunique())
    folds = int(df.fold.nunique())
    n_samples = metadata.get("n_samples", "não informado")
    seeds = config.get("seeds", "não informado")
    best_composite = df.groupby("model").composite_score.mean().idxmax()

    # Use relative image paths for portable Markdown rendering.
    figures_section = "\n\n".join([f"![{name.replace('_', ' ').replace('.png', '')}]({name})" for name in figure_names])
    model_definitions = config.get("models", {})
    model_notes = "\n".join([f"- **{display_name(m)}**: {model_definitions.get(m, 'definição não especificada no JSON de entrada')}" for m in models])

    report = f"""# Relatório comparativo de desempenho dos modelos

**Dataset:** {metadata.get('dataset_name', 'não informado')}  
**Variável-alvo:** {metadata.get('target', (metadata.get('target_names') or ['não informada'])[0])}  
**Amostras / atributos:** {n_samples} / {metadata.get('n_features', 'não informado')}  
**Validação:** {folds}-fold repetida {repetitions} vezes; sementes: `{seeds}`  
**Arquivo de entrada:** `{input_path.name}`  
**Gerado em (UTC):** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}

## Resumo executivo

O índice composto, definido como média igualmente ponderada de utilidades para R², RMSE e MAPE, classificou **{display_name(best_composite)}** em primeiro lugar na média dos folds. A tabela apresenta também as métricas originais; R² é melhor quanto maior, enquanto RMSE e MAPE são melhores quanto menores. A classificação composta é relativa aos modelos e folds avaliados e não deve ser interpretada como uma medida absoluta ou universal de qualidade.

## Modelos avaliados

{model_notes}

Para um alvo contínuo, o modelo de máquinas de vetores de suporte foi avaliado como **SVR** (regressão), e não SVC de classificação.

## Desempenho por modelo

Valores reportados como média ± desvio-padrão dos {repetitions * folds} resultados de fold por modelo. Os folds são reutilizados entre repetições; portanto, estes desvios são descritivos, não erros-padrão de observações independentes.

{safe_md_table(summary_table)}

### Intervalo bootstrap do índice composto

IC percentil de 95% calculado por bootstrap pareado sobre as médias por repetição ({n_bootstrap:,} reamostragens; semente {bootstrap_seed}). Com apenas {repetitions} repetições, os intervalos devem ser interpretados com cautela.

{safe_md_table(comp_ci)}

## Comparações estatísticas

O teste omnibus de Friedman foi aplicado às médias dos folds dentro de cada repetição, de modo que as cinco repetições — e não os 25 folds correlacionados — formam os blocos pareados. Nos contrastes pós-hoc, o teste de Wilcoxon pareado bilateral foi aplicado às médias por repetição; os p-valores foram corrigidos pelo método de Holm **separadamente para cada métrica**.

{safe_md_table(omnibus_table)}

### Contrastes pós-hoc (Wilcoxon pareado; Holm)

{safe_md_table(pair_table)}

**Limitação inferencial:** há somente {repetitions} unidades pareadas (repetições). O baixo número limita o poder estatístico; a ausência de significância não demonstra equivalência. A validação cruzada repetida também não torna os resultados completamente independentes. Interprete os testes como evidência exploratória, junto com os tamanhos e a consistência das diferenças.

## Figuras

{figures_section}

## Definição do índice composto

Para cada par repetição-fold, o escore varia de 0 a 100 e combina pesos iguais (1/3 cada):

1. **Utilidade de R²:** R² limitado ao intervalo [0, 1]; valores negativos recebem 0.
2. **Utilidade de RMSE:** menor RMSE observado entre os modelos no mesmo fold dividido pelo RMSE do modelo.
3. **Utilidade de MAPE:** menor MAPE observado entre os modelos no mesmo fold dividido pelo MAPE do modelo.

A fórmula é `100 × média(utilidade_R², utilidade_RMSE, utilidade_MAPE)`. Para erro zero, a utilidade é tratada como perfeita quando todos os modelos têm erro zero naquele fold. O método evita combinar diretamente grandezas em escalas distintas, mas depende do conjunto de modelos comparado. Os pesos iguais são uma escolha analítica explícita, não uma propriedade intrínseca dos algoritmos.

## Reprodutibilidade e escopo

- Entrada JSON lida integralmente; cada registro de fold e cada predição individual são preservados no arquivo de origem.
- Métricas analisadas: R², RMSE e MAPE; sem re-treinamento dos modelos.
- O relatório não altera os resultados nem recalcula previsões: resume os valores armazenados no JSON.
- Resultados baseados em sementes e configuração registrados no JSON de entrada.

---

**Nota editorial:** este relatório foi estruturado para apoiar revisão e edição para artigo. Verifique a descrição metodológica, as escolhas de métrica e as limitações antes de submissão científica.
"""
    output_path = outdir / "performance_report.md"
    output_path.write_text(report, encoding="utf-8")
    return output_path


def main() -> int:
    args = parse_args()
    input_path = choose_input(args.input)
    outdir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    outdir.mkdir(parents=True, exist_ok=True)
    frame, payload = load_rows(input_path)
    frame = add_composite_score(frame)
    report_path = build_report(input_path, frame, payload, outdir, args.bootstrap_resamples, args.seed)
    print(f"Entrada: {input_path}")
    print(f"Relatorio: {report_path}")
    print(f"Figuras: {outdir}")
    print(f"Modelos: {', '.join(sorted(frame.model.unique()))}")
    print(f"Fold records: {len(frame)}; repetitions: {frame.repetition.nunique()}; folds/repetition: {frame.fold.nunique()}")
    print("\nÍndice composto (maior é melhor):")
    print(frame.groupby("model").composite_score.mean().sort_values(ascending=False).to_string())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
