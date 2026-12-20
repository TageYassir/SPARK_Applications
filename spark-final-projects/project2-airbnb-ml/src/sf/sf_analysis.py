"""PCA, correlation, leakage tests, overfit/underfit diagnostics."""

import os
import numpy as np
from pyspark.ml import Pipeline
from pyspark.ml.feature import Imputer, VectorAssembler, StandardScaler, PCA
from pyspark.ml.stat import Correlation
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.sql import functions as F, Window

import sf_config as cfg
from sf_models import refit


# ------------------------------------------------------------------ helpers
def metrics(model, df):
    pred = model.transform(df).cache()
    out = {m: RegressionEvaluator(labelCol="price", predictionCol="prediction", metricName=m).evaluate(pred)
           for m in ("rmse", "mae", "r2")}
    pred.unpersist()
    return out


def baseline_rmse(fit_df, eval_df):
    """RMSE of the dumbest model (always predict the training mean): the underfit reference."""
    mean = fit_df.agg(F.avg("price")).first()[0]
    return eval_df.agg(F.sqrt(F.avg((F.col("price") - F.lit(mean)) ** 2))).first()[0]


def _prep(numeric_cols):
    imp = Imputer(strategy="mean", inputCols=[f"{c}_dbl" for c in numeric_cols],
                  outputCols=[f"{c}_imp" for c in numeric_cols])
    asm = VectorAssembler(inputCols=[f"{c}_imp" for c in numeric_cols], outputCol="num_vec")
    sc = StandardScaler(inputCol="num_vec", outputCol="num_scaled", withMean=True, withStd=True)
    return [imp, asm, sc]


def _plot(fn):
    """Run a plotting function; skip silently if matplotlib is missing."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
        fn(plt)
    except Exception as e:  # noqa
        print(f"  (plot skipped: {e})")


# ------------------------------------------------------------------ correlation
def correlation_report(fit_df, numeric_cols, top=12, pair_threshold=0.85):
    """Pearson correlations on the TRAINING split only (mean-imputed, EDA purpose)."""
    stages = [Imputer(strategy="mean", inputCols=[f"{c}_dbl" for c in numeric_cols],
                      outputCols=[f"{c}_imp" for c in numeric_cols])]
    cols = [f"{c}_imp" for c in numeric_cols] + ["price"]
    stages.append(VectorAssembler(inputCols=cols, outputCol="corr_vec"))
    d = Pipeline(stages=stages).fit(fit_df).transform(fit_df)
    corr = Correlation.corr(d, "corr_vec", "pearson").head()[0].toArray()
    names = list(numeric_cols) + ["price"]
    p = corr[-1, :-1]

    print("\nTop correlations with price:")
    for i in np.argsort(-np.abs(p))[:top]:
        print(f"  {names[i]:<45} r = {p[i]:+.3f}")

    pairs = [(abs(corr[i, j]), names[i], names[j], corr[i, j])
             for i in range(len(numeric_cols)) for j in range(i + 1, len(numeric_cols))
             if abs(corr[i, j]) >= pair_threshold]
    print(f"\nHighly correlated feature pairs (|r| >= {pair_threshold}) -> multicollinearity, PCA is justified:")
    for _, a, b, r in sorted(pairs, reverse=True)[:15]:
        print(f"  {a:<40} {b:<45} r = {r:+.3f}")
    print(f"  ({len(pairs)} pairs in total)")

    def heat(plt):
        fig, ax = plt.subplots(figsize=(11, 9))
        im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
        ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=90, fontsize=6)
        ax.set_yticks(range(len(names))); ax.set_yticklabels(names, fontsize=6)
        fig.colorbar(im); ax.set_title("Pearson correlation (training split)")
        fig.tight_layout(); fig.savefig(os.path.join(cfg.OUTPUT_DIR, "correlation_heatmap.png"), dpi=150)
    _plot(heat)
    return corr, names


# ------------------------------------------------------------------ PCA
def pca_analysis(fit_df, numeric_cols):
    """Fit PCA on the training split with k = all components, then pick k for 85 % and 90 %."""
    prepared = Pipeline(stages=_prep(numeric_cols)).fit(fit_df).transform(fit_df)
    model = PCA(k=len(numeric_cols), inputCol="num_scaled", outputCol="pc").fit(prepared)
    ev = model.explainedVariance.toArray()
    cum = np.cumsum(ev)
    ks = {t: int(np.searchsorted(cum, t - 1e-9) + 1) for t in cfg.PCA_TARGETS}

    print(f"\nPCA on {len(numeric_cols)} standardized numeric features (fitted on the training split):")
    print(f"  {'PC':>3} | {'variance':>9} | {'cumulative':>10}")
    for i in range(min(len(ev), max(ks.values()) + 2)):
        mark = "  <-- 85 %" if i + 1 == ks[0.85] else ("  <-- 90 %" if i + 1 == ks[0.90] else "")
        print(f"  {i + 1:>3} | {ev[i]:>9.4f} | {cum[i]:>10.4f}{mark}")
    for t, k in ks.items():
        print(f"  -> {k} components keep {cum[k - 1]:.1%} of the variance (target {t:.0%}), "
              f"i.e. {len(numeric_cols)} -> {k} numeric dimensions")

    pc = model.pc.toArray()
    print("\nWhat the first components mean (largest absolute loadings):")
    for j in range(3):
        top = np.argsort(-np.abs(pc[:, j]))[:5]
        print(f"  PC{j + 1}: " + ", ".join(f"{numeric_cols[i]} ({pc[i, j]:+.2f})" for i in top))

    def scree(plt):
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.bar(range(1, len(ev) + 1), ev, alpha=.6, label="per component")
        ax.plot(range(1, len(ev) + 1), cum, "o-", color="C3", label="cumulative")
        for t in cfg.PCA_TARGETS:
            ax.axhline(t, ls="--", color="gray", lw=.8)
        ax.set_xlabel("component"); ax.set_ylabel("explained variance"); ax.legend()
        fig.tight_layout(); fig.savefig(os.path.join(cfg.OUTPUT_DIR, "pca_scree.png"), dpi=150)
    _plot(scree)
    return ks, cum, pc


# ------------------------------------------------------------------ leakage tests
def leakage_scan(fit_df, numeric_cols, threshold=0.90):
    cols = list(numeric_cols) + cfg.LEAKY_COLS
    row = fit_df.agg(*[F.corr(c, "price").alias(c) for c in cols],
                     *[F.count(F.when(F.col(c).isNotNull(), 1)).alias(f"n_{c}") for c in cfg.LEAKY_COLS]).first()
    print("\n[Leakage 1] Correlation scan of every candidate feature against the label:")
    rs = sorted([(c, row[c]) for c in cols if row[c] is not None], key=lambda x: -abs(x[1]))
    for c, r in rs[:6]:
        tag = "  <-- LEAKY (derived from price), EXCLUDED" if c in cfg.LEAKY_COLS else ""
        print(f"  {c:<35} r = {r:+.3f}{tag}")
    suspicious = [c for c, r in rs if abs(r) >= threshold and c not in cfg.LEAKY_COLS]
    name_flags = [c for c in numeric_cols if "price" in c.lower()]
    for c in cfg.LEAKY_COLS:
        print(f"  {c}: r = {row[c]:+.3f} on {row['n_' + c]} non-null rows -> removed from the features")
    ok = not suspicious and not name_flags
    print(f"  Result: {'PASS' if ok else 'FAIL'} - no feature kept in the model has |r| >= {threshold} "
          f"or 'price' in its name")
    return ok


def overlap_report(fit_df, val_df, test_df):
    print("\n[Leakage 2] Train / test contamination:")
    train_ids = fit_df.select("id").union(val_df.select("id"))
    n_id = train_ids.intersect(test_df.select("id")).count()
    n_test = test_df.count()
    n_host = test_df.join(fit_df.select("host_key").distinct(), "host_key", "left_semi").count()
    print(f"  listings present in both train and test : {n_id}  -> {'PASS' if n_id == 0 else 'FAIL'}")
    print(f"  test rows whose HOST also appears in train: {n_host / n_test:.1%} "
          f"(soft leakage: a host prices his listings alike; see the host-grouped test below)")
    return n_id == 0


def shuffled_label_test(spec, params, fit_df, test_df):
    """Train on randomly permuted prices: a leak-free pipeline must NOT beat the mean (R2 <= ~0)."""
    base = fit_df.select("id", "price").withColumn("r", F.rand(cfg.SEED))
    a = base.withColumn("rn", F.row_number().over(Window.orderBy("r"))).select("rn", F.col("price").alias("p2"))
    b = base.withColumn("rn", F.row_number().over(Window.orderBy("id"))).select("rn", "id")
    shuf = fit_df.join(b.join(a, "rn").select("id", "p2"), "id").drop("price").withColumnRenamed("p2", "price")
    r2 = metrics(refit(spec, params, shuf), test_df)["r2"]
    ok = r2 < 0.05
    print(f"\n[Leakage 3] Shuffled-label test: test R2 with permuted training labels = {r2:+.4f} "
          f"-> {'PASS' if ok else 'FAIL'} (must be ~0 or negative)")
    return ok


def leaky_feature_demo(spec, params, fit_df, test_df):
    """Shows what leakage looks like. weekly/monthly price only exist for a few listings, so the demo
    uses those listings only: one model without the leaky columns, one with them."""
    has_leak = F.col("weekly_price").isNotNull() | F.col("monthly_price").isNotNull()
    tr, te = fit_df.filter(has_leak).cache(), test_df.filter(has_leak).cache()
    n_tr, n_te = tr.count(), te.count()
    clean = metrics(refit(spec, params, tr), te)
    leaky = metrics(refit(spec, params, tr, numeric_cols=cfg.NUMERIC_FEATURES + cfg.LEAKY_COLS), te)
    print(f"\n[Leakage 4] Demonstration ({n_tr} train / {n_te} test listings that have a weekly or monthly price):")
    print(f"  without the leaky columns: RMSE {clean['rmse']:.2f}   R2 {clean['r2']:.3f}")
    print(f"  WITH weekly/monthly price: RMSE {leaky['rmse']:.2f}   R2 {leaky['r2']:.3f}")
    if leaky["rmse"] < 0.7 * clean["rmse"]:
        print("  -> a huge, unrealistic gain: the model reads the answer. Both columns are EXCLUDED everywhere.")
    else:
        print("  -> gain is small on this subset, but both columns are still EXCLUDED: they are computed from "
              "the price, so they would not exist when pricing a NEW listing.")
    tr.unpersist(); te.unpersist()


def grouped_host_test(spec, params, df, random_split_rmse):
    """Split by HOST so no host appears on both sides; a big drop reveals host-level leakage."""
    h_tr, h_te = df.select("host_key").distinct().randomSplit([cfg.TRAIN_RATIO, 1 - cfg.TRAIN_RATIO], seed=cfg.SEED)
    g_tr, g_te = df.join(h_tr, "host_key"), df.join(h_te, "host_key")
    rmse = metrics(refit(spec, params, g_tr), g_te)["rmse"]
    ratio = rmse / random_split_rmse
    verdict = "PASS" if ratio < 1.15 else "WARN"
    print(f"\n[Leakage 5] Host-grouped split: test RMSE {rmse:.2f} vs random split {random_split_rmse:.2f} "
          f"(x{ratio:.2f}) -> {verdict}")
    if verdict == "WARN":
        print("  The model partly recognises hosts it has already seen; expect slightly worse results "
              "for a brand new host (which is our friend's case).")
    return verdict == "PASS", rmse


# ------------------------------------------------------------------ overfit / underfit
def verdict(train, val, base_rmse):
    gap = train["r2"] - val["r2"]
    if val["rmse"] >= 0.95 * base_rmse:
        return "UNDERFIT (barely better than predicting the mean)"
    if train["r2"] < 0.50 and gap < 0.10:
        return "UNDERFIT (high bias: low train AND validation R2, small gap)"
    if gap > 0.25:
        return "OVERFIT (train R2 exceeds validation R2 by more than 0.25)"
    if gap > 0.15:
        return "MILD OVERFIT"
    return "GOOD FIT"


def diagnostics_table(results, fit_df, val_df, test_df):
    base_val = baseline_rmse(fit_df, val_df)
    print(f"\n[Fit diagnostics] Baseline (always predict the mean price): validation RMSE = {base_val:.2f}")
    print(f"{'Model':<24} | {'Train RMSE':>10} | {'Val RMSE':>8} | {'Test RMSE':>9} | {'Train R2':>8} | "
          f"{'Val R2':>7} | {'Test R2':>7} | Verdict")
    print("-" * 140)
    for r in results:
        tr, va, te = metrics(r["model"], fit_df), metrics(r["model"], val_df), metrics(r["model"], test_df)
        r.update(train=tr, val=va, test=te, verdict=verdict(tr, va, base_val))
        print(f"{r['name']:<24} | {tr['rmse']:>10.2f} | {va['rmse']:>8.2f} | {te['rmse']:>9.2f} | "
              f"{tr['r2']:>8.3f} | {va['r2']:>7.3f} | {te['r2']:>7.3f} | {r['verdict']}")
    return base_val


def learning_curve(spec, params, fit_df, val_df, title):
    rows = []
    for frac in (0.2, 0.4, 0.6, 0.8, 1.0):
        sub = fit_df if frac == 1.0 else fit_df.sample(False, frac, seed=cfg.SEED)
        m = refit(spec, params, sub)
        rows.append((frac, sub.count(), metrics(m, sub)["rmse"], metrics(m, val_df)["rmse"]))
    print(f"\n[Learning curve] {title}")
    print(f"  {'fraction':>8} | {'rows':>6} | {'train RMSE':>10} | {'val RMSE':>8} | gap")
    for f, n, t, v in rows:
        print(f"  {f:>8.0%} | {n:>6} | {t:>10.2f} | {v:>8.2f} | {v - t:>6.2f}")
    gain = (rows[-2][3] - rows[-1][3]) / rows[-2][3]
    print(f"  Validation RMSE improved {gain:.1%} between 80 % and 100 % of the data -> "
          f"{'more data would still help' if gain > 0.02 else 'the curve has flattened: more data would help little'}")

    def draw(plt):
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot([r[1] for r in rows], [r[2] for r in rows], "o-", label="train")
        ax.plot([r[1] for r in rows], [r[3] for r in rows], "o-", label="validation")
        ax.set_xlabel("training rows"); ax.set_ylabel("RMSE ($)"); ax.set_title(title); ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(cfg.OUTPUT_DIR, "learning_curve_" + "".join(ch for ch in title if ch.isalnum()) + ".png"), dpi=150)
    _plot(draw)


def validation_curve_rf(spec, params, fit_df, val_df):
    depths = (2, 6, 10) if cfg.QUICK else (2, 4, 6, 8, 10, 12, 16)
    rows = []
    for d in depths:
        m = refit(spec, {**params, "maxDepth": d}, fit_df)
        rows.append((d, metrics(m, fit_df)["rmse"], metrics(m, val_df)["rmse"]))
    best = min(rows, key=lambda r: r[2])
    print("\n[Validation curve] RandomForest maxDepth (complexity): small depth = underfit, large = overfit")
    print(f"  {'maxDepth':>8} | {'train RMSE':>10} | {'val RMSE':>8}")
    for d, t, v in rows:
        print(f"  {d:>8} | {t:>10.2f} | {v:>8.2f}" + ("   <-- best validation" if d == best[0] else ""))

    def draw(plt):
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot([r[0] for r in rows], [r[1] for r in rows], "o-", label="train")
        ax.plot([r[0] for r in rows], [r[2] for r in rows], "o-", label="validation")
        ax.set_xlabel("maxDepth"); ax.set_ylabel("RMSE ($)"); ax.legend(); ax.set_title("Validation curve")
        fig.tight_layout(); fig.savefig(os.path.join(cfg.OUTPUT_DIR, "validation_curve_rf.png"), dpi=150)
    _plot(draw)


# ------------------------------------------------------------------ feature names / importances
def feature_names(model, uses_pca, numeric_cols):
    from pyspark.ml.feature import StringIndexerModel
    idx = [s for s in model.stages if isinstance(s, StringIndexerModel)][0]
    cat = [f"{c}={lab}" for c, labels in zip(cfg.CATEGORICAL_COLS, idx.labelsArray) for lab in labels]
    k = [s for s in model.stages if s.__class__.__name__ == "PCAModel"]
    num = [f"PC{i + 1}" for i in range(k[0].getK())] if uses_pca else list(numeric_cols)
    return num + cat


def print_importances(model, uses_pca, top=12):
    reg = model.stages[-1]
    if not hasattr(reg, "featureImportances"):
        return
    names, imp = feature_names(model, uses_pca, cfg.NUMERIC_FEATURES), reg.featureImportances.toArray()
    print(f"\nTop {top} feature importances:")
    for i in np.argsort(-imp)[:top]:
        print(f"  {names[i] if i < len(names) else f'f{i}':<50} {imp[i]:.4f}")
