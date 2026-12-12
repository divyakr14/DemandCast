"""Temporal Fusion Transformer with pytorch-forecasting (quantile loss, built-in interpretability).

* static categoricals          : sku_id, category, region
* time-varying known           : promo, holiday, price, calendar
* time-varying unknown         : sales, web_trend, macro_index, competitor_price
Run on a GPU (SageMaker Studio Lab / Colab) for best results:  python -m demandcast.train_tft --epochs 20
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from .config import DATA_PATH, MAX_HORIZON, METRICS_PATH, REPORT_DIR, TFT_PATH
from .data_generator import generate
from .metrics import report


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df[df["sales"].notna()].sort_values(["sku_id", "date"])      # drop the future covariate rows
    df["time_idx"] = (df["date"] - df["date"].min()).dt.days
    df["dow"] = df["date"].dt.dayofweek.astype(str)
    df["month"] = df["date"].dt.month.astype(str)
    for c in ("promo", "holiday"):
        df[c] = df[c].astype(str)
    df["price_rel"] = df["price"] / df.groupby("sku_id")["price"].transform("mean")
    df["log_sales"] = np.log1p(df["sales"])
    return df.reset_index(drop=True)


def main(epochs: int = 10, encoder_len: int = 56, batch_size: int = 128, hidden: int = 32):
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import EarlyStopping
    from pytorch_forecasting import TemporalFusionTransformer, TimeSeriesDataSet
    from pytorch_forecasting.data import GroupNormalizer
    from pytorch_forecasting.metrics import QuantileLoss

    if not DATA_PATH.exists():
        generate().to_csv(DATA_PATH, index=False)
    data = prepare(pd.read_csv(DATA_PATH))
    training_cutoff = data["time_idx"].max() - MAX_HORIZON

    training = TimeSeriesDataSet(
        data[data["time_idx"] <= training_cutoff], time_idx="time_idx", target="sales", group_ids=["sku_id"],
        min_encoder_length=encoder_len // 2, max_encoder_length=encoder_len,
        min_prediction_length=1, max_prediction_length=MAX_HORIZON,
        static_categoricals=["sku_id", "category", "region"],
        time_varying_known_categoricals=["promo", "holiday", "dow", "month"],
        time_varying_known_reals=["time_idx", "price_rel"],
        time_varying_unknown_reals=["sales", "web_trend", "macro_index", "competitor_price"],
        target_normalizer=GroupNormalizer(groups=["sku_id"], transformation="softplus"),
        add_relative_time_idx=True, add_target_scales=True, add_encoder_length=True,
        allow_missing_timesteps=True)
    validation = TimeSeriesDataSet.from_dataset(training, data, predict=True, stop_randomization=True)
    train_dl = training.to_dataloader(train=True, batch_size=batch_size, num_workers=0)
    val_dl = validation.to_dataloader(train=False, batch_size=batch_size * 4, num_workers=0)

    tft = TemporalFusionTransformer.from_dataset(
        training, learning_rate=0.03, hidden_size=hidden, attention_head_size=2, dropout=0.1,
        hidden_continuous_size=hidden // 2, loss=QuantileLoss(), optimizer="adam", reduce_on_plateau_patience=3)
    print(f"TFT parameters: {tft.size() / 1e3:.1f}k")
    trainer = pl.Trainer(max_epochs=epochs, accelerator="auto", gradient_clip_val=0.1,
                         callbacks=[EarlyStopping(monitor="val_loss", patience=3, mode="min")],
                         enable_checkpointing=True, default_root_dir=str(REPORT_DIR.parent / "lightning_logs"))
    trainer.fit(tft, train_dataloaders=train_dl, val_dataloaders=val_dl)
    best = TemporalFusionTransformer.load_from_checkpoint(trainer.checkpoint_callback.best_model_path)
    trainer.save_checkpoint(TFT_PATH)

    # --- evaluation vs. moving-average baseline on the last 28 days ---
    preds = best.predict(val_dl, mode="prediction")                                 # [n, 28] (p50)
    actuals = np.concatenate([y[0].numpy() for _, y in iter(val_dl)])
    hist = data[data["time_idx"] <= training_cutoff].groupby("sku_id")["sales"].apply(lambda s: s.tail(28).mean())
    sku_order = validation.decoded_index["sku_id"].values if hasattr(validation, "decoded_index") else hist.index
    base = np.repeat(hist.reindex(sku_order).values[:, None], MAX_HORIZON, axis=1)
    p, a = preds.cpu().numpy(), actuals
    res = {"tft": report(a, p), "baseline_moving_avg": report(a, base)}
    res["wmape_improvement_pct"] = round((res["baseline_moving_avg"]["wmape"] - res["tft"]["wmape"])
                                         / res["baseline_moving_avg"]["wmape"] * 100, 1)
    print("TFT:", res)
    metrics = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}
    metrics["tft"] = res
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))

    # --- built-in interpretability: variable importance + attention ---
    try:
        import matplotlib
        matplotlib.use("Agg")
        raw, x = best.predict(val_dl, mode="raw", return_x=True)
        interp = best.interpret_output(raw, reduction="sum")
        figs = best.plot_interpretation(interp)
        for name, fig in figs.items():
            fig.savefig(REPORT_DIR / f"tft_{name}.png", dpi=130, bbox_inches="tight")
    except Exception as e:  # plotting must never fail the run
        print("interpretation plots skipped:", e)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--hidden", type=int, default=32)
    a = ap.parse_args()
    main(epochs=a.epochs, hidden=a.hidden)
