"""Entry point.

    spark-submit --master spark://airbnb-spark-master:7077 /workspace/src/main.py
    spark-submit ... main.py /workspace/data/airbnb-data.csv        # custom file(s)
"""

import os
import sys

import config
from clean import load_and_clean
from models import get_models
from train import split_data, train_model, rmse_evaluator
from evaluate import compute_metrics, show_sample_predictions, print_feature_importances


def print_table(title, rows):
    line = "=" * 112
    print(f"\n{line}\n{title}\n{line}")
    print(f"{'Modèle':<18} | {'CV RMSE':>9} | {'Val RMSE':>9} | {'Test RMSE':>9} | {'Test MAE':>8} | {'Test R2':>7} | Paramètres")
    print("-" * 112)
    for r in rows:
        print(f"{r['model']:<18} | {r['cv']:>9.2f} | {r['val']:>9.2f} | {r['rmse']:>9.2f} | "
              f"{r['mae']:>8.2f} | {r['r2']:>7.4f} | {r['params']}")
    print(line)


def run_dataset(spark, name, path):
    df, raw_count, clean_count = load_and_clean(spark, path, name)

    print("\n=== 5 & 6. Division Train/Test (80/20) puis Train/Validation ===")
    fit_df, val_df, test_df = split_data(df)
    print(f"Fit : {fit_df.count()} | Validation : {val_df.count()} | Test : {test_df.count()}")

    print("\n=== 3, 4, 7 & 8. Pipeline + grille + validation croisée (RMSE) ===")
    rows, best_row = [], None
    for model_name, estimator, scale, grid in get_models():
        best_model, cv_rmse, params = train_model(model_name, estimator, scale, grid, fit_df, df.columns)
        val_rmse = rmse_evaluator().evaluate(best_model.transform(val_df))
        test_pred = best_model.transform(test_df)
        m = compute_metrics(test_pred)
        row = dict(model=model_name, cv=cv_rmse, val=val_rmse, rmse=m["rmse"], mae=m["mae"],
                   r2=m["r2"], params=params, best=best_model, pred=test_pred)
        rows.append(row)
        # selection uses VALIDATION only; the test set is never used to choose
        if best_row is None or val_rmse < best_row["val"]:
            best_row = row

    print_table(f"RÉSULTATS [{name}] (nettoyé : {clean_count}/{raw_count} lignes)", rows)

    print(f"\n=== 9. Meilleur modèle (validation) : {best_row['model']} ===")
    print(f"Test RMSE : {best_row['rmse']:.4f} | MAE : {best_row['mae']:.4f} | R² : {best_row['r2']:.4f}")
    show_sample_predictions(best_row["pred"])
    print_feature_importances(best_row["best"], best_row["pred"])

    for d in (fit_df, val_df, test_df, df):
        d.unpersist()


def main():
    spark = config.build_spark_session()
    datasets = ({os.path.basename(p): p for p in sys.argv[1:]}
                if len(sys.argv) > 1 else config.DATASETS)
    for name, path in datasets.items():
        run_dataset(spark, name, path)
    spark.stop()


if __name__ == "__main__":
    main()
