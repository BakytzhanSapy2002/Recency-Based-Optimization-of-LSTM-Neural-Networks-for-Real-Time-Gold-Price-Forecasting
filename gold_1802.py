# gold_direct_bot.py
# DIRECT multi-step LSTM forecasting (Baseline vs RW-Input vs RW-Loss)
# + true-future validation + CSV logging (metrics + train/val loss)
# + context plots for nice 1m/5m visualization
#
# Requirements:
# pip install pandas numpy websocket-client scikit-learn tensorflow python-telegram-bot matplotlib

import os
from datetime import datetime
import json
import pandas as pd
from websocket import create_connection
import numpy as np
import asyncio
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Input
from telegram import Update, InputFile
from telegram.ext import ApplicationBuilder, CommandHandler, ContextTypes
import matplotlib.pyplot as plt
import io

# =========================
# === Config (SAFE) =======
# =========================
# Set these in your OS environment:
# Windows (PowerShell):
#   setx BOT_TOKEN "xxxx"
#   setx CHAT_ID "yyyy"
# Then restart terminal.
# === Config ===
BOT_TOKEN = 
CHAT_ID = 

if not BOT_TOKEN:
    raise RuntimeError("BOT_TOKEN is empty. Set environment variable BOT_TOKEN.")
if not CHAT_ID:
    raise RuntimeError("CHAT_ID is empty. Set environment variable CHAT_ID.")

WINDOW = 150
FEATURES = 2  # close + volume
COMPARE_CSV_PATH = "compare_results_direct.csv"

# For plots: show last K minutes before forecast start
PLOT_CONTEXT = 60

# Loss weighting (RW-Loss)
LOSS_WEIGHT_MODE = "exp"   # "linear" or "exp"
LOSS_W_MIN = 0.10
LOSS_W_MAX = 1.00
LOSS_EXP_GAMMA = 3.0

# RW-Input weights
RW_INPUT_METHOD = "exp"
RW_INPUT_W_MIN = 0.10
RW_INPUT_W_MAX = 1.00
RW_INPUT_GAMMA = 3.0


# =========================
# === Helpers =============
# =========================
def build_sample_weights(n: int, mode="exp", w_min=0.1, w_max=1.0, gamma=3.0) -> np.ndarray:
    """Sample weights (n,) increasing towards newest samples (for sample_weight in fit)."""
    if n <= 1:
        return np.ones((n,), dtype=np.float32)
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)
    if mode == "linear":
        w = w_min + (w_max - w_min) * t
    else:
        denom = np.expm1(gamma)
        w = w_min + (w_max - w_min) * (np.expm1(gamma * t) / denom)
    return w.astype(np.float32)


def build_recency_weights_window(window: int, method="exp", w_min=0.1, w_max=1.0, gamma=3.0) -> np.ndarray:
    """Window weights (window,1) increasing toward newest timestep (for RW-Input)."""
    if window <= 1:
        return np.ones((window, 1), dtype=np.float32)
    t = np.linspace(0.0, 1.0, window, dtype=np.float32)
    if method == "linear":
        w = w_min + (w_max - w_min) * t
    else:
        denom = np.expm1(gamma)
        w = w_min + (w_max - w_min) * (np.expm1(gamma * t) / denom)
    return w.reshape(window, 1).astype(np.float32)


def compute_metrics_dict(actual, predicted) -> dict:
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    actual = np.array(actual, dtype=np.float64)
    predicted = np.array(predicted, dtype=np.float64)
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    # avoid /0
    denom = np.where(actual == 0, 1e-9, actual)
    mape = np.mean(np.abs((actual - predicted) / denom)) * 100
    r2 = r2_score(actual, predicted)
    return {"MAE": mae, "RMSE": rmse, "MAPE": mape, "R2": r2}


def append_compare_to_csv(horizon_minutes: int, results: dict, losses: dict, csv_path: str):
    row = {
        "timestamp_utc": datetime.utcnow().isoformat(timespec="seconds"),
        "horizon_minutes": int(horizon_minutes),
    }

    # metrics
    for key in ["Baseline", "RW-Input", "RW-Loss"]:
        k = key.lower().replace("-", "_")
        row[f"{k}_mae"] = results[key]["MAE"]
        row[f"{k}_rmse"] = results[key]["RMSE"]
        row[f"{k}_mape"] = results[key]["MAPE"]
        row[f"{k}_r2"] = results[key]["R2"]

    # losses
    for key in ["Baseline", "RW-Input", "RW-Loss"]:
        k = key.lower().replace("-", "_")
        row[f"{k}_train_loss"] = losses[key]["train_loss"]
        row[f"{k}_val_loss"] = losses[key]["val_loss"]

    df_row = pd.DataFrame([row])
    file_exists = os.path.exists(csv_path)
    df_row.to_csv(csv_path, mode="a", header=not file_exists, index=False)


def plot_compare_forecasts_with_context(
    ctx_times, ctx_prices,
    fut_times, fut_actual_prices,
    forecasts_dict,
    title="Forecast Comparison (+context)"
):
    plt.figure(figsize=(10, 5))

    plt.plot(ctx_times, ctx_prices, label="Actual (context)", linewidth=2)
    plt.plot(fut_times, fut_actual_prices, label="Actual (future)", linewidth=2)

    for name, preds in forecasts_dict.items():
        plt.plot(fut_times, preds, linestyle="--", linewidth=2, label=name)

    # vertical separator at forecast start
    try:
        plt.axvline(fut_times[0], linestyle=":", linewidth=2)
    except Exception:
        pass

    plt.title(title)
    plt.xlabel("Time")
    plt.ylabel("Price")
    plt.legend()
    plt.grid(True)
    plt.xticks(rotation=45)

    buf = io.BytesIO()
    plt.tight_layout()
    plt.savefig(buf, format="png")
    buf.seek(0)
    plt.close()
    return buf


# =========================
# === Real-time data ======
# =========================
def get_real_time_data():
    ws = create_connection("wss://data.tradingview.com/socket.io/websocket")

    def create_msg(fun, arg):
        ms = json.dumps({"m": fun, "p": arg})
        msg = f"~m~{len(ms)}~m~{ms}"
        ws.send(msg)

    create_msg("chart_create_session", ["cs_gold", ""])
    create_msg("resolve_symbol", ["cs_gold", "sds_sym_1",
                                 '={"adjustment":"splits","currency-id":"USD","session":"regular","symbol":"TVC:GOLD"}'])
    create_msg("create_series", ["cs_gold", "sds_1", "s1", "sds_sym_1", "1", 1000, ""])

    while True:
        res = ws.recv()
        if "series_completed" in res:
            break

    start = res.find('"s":[')
    end = res.find(',"ns":')
    final_data = json.loads(res[start + 4:end])
    fdata = [item["v"] for item in final_data]

    df = pd.DataFrame(fdata, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["datetime"] = pd.to_datetime(df["timestamp"], unit="s")
    return df[["datetime", "open", "high", "low", "close", "volume"]]


# =========================
# === Direct multi-step dataset builder
# =========================
def build_direct_xy(df: pd.DataFrame, horizon: int):
    """
    X shape: (N, WINDOW, 2)
    Y shape: (N, horizon)   # multi-output targets for close
    """
    df = df.dropna().reset_index(drop=True)
    features = df[["close", "volume"]].values.astype(np.float32)

    # IMPORTANT (scientific): scaler fit on TRAIN only -> we handle below by splitting first.
    # But we need indices first, so build raw sequences without scaling, then scale using train scaler.
    # We'll do this cleanly: construct raw X_raw, Y_raw first.
    X_raw, Y_raw = [], []
    for i in range(WINDOW, len(features) - horizon):
        X_raw.append(features[i - WINDOW:i])       # (WINDOW,2) raw
        Y_raw.append(features[i:i + horizon, 0])   # close only raw

    X_raw = np.array(X_raw, dtype=np.float32)
    Y_raw = np.array(Y_raw, dtype=np.float32)

    if len(Y_raw) < 30:
        raise ValueError("Not enough data for direct multi-step training. Reduce WINDOW/horizon or increase history.")

    # chronological split
    split = int(len(X_raw) * 0.8)
    X_train_raw, Y_train = X_raw[:split], Y_raw[:split]
    X_val_raw, Y_val = X_raw[split:], Y_raw[split:]

    # fit scaler ONLY on training data (no leakage)
    scaler = MinMaxScaler()
    train_flat = X_train_raw.reshape(-1, FEATURES)  # all timesteps in train
    scaler.fit(train_flat)

    # transform train/val
    X_train = scaler.transform(X_train_raw.reshape(-1, FEATURES)).reshape(-1, WINDOW, FEATURES).astype(np.float32)
    X_val = scaler.transform(X_val_raw.reshape(-1, FEATURES)).reshape(-1, WINDOW, FEATURES).astype(np.float32)

    # also scale Y targets using same scaler on "close" dimension
    # We scale closes by applying scaler to [close, volume_dummy]
    vol_dummy = np.zeros((len(Y_train) * horizon, 1), dtype=np.float32)
    Y_train_pairs = np.hstack([Y_train.reshape(-1, 1), vol_dummy])
    Y_val_pairs = np.hstack([Y_val.reshape(-1, 1), np.zeros((len(Y_val) * horizon, 1), dtype=np.float32)])

    Y_train_scaled = scaler.transform(Y_train_pairs)[:, 0].reshape(-1, horizon).astype(np.float32)
    Y_val_scaled = scaler.transform(Y_val_pairs)[:, 0].reshape(-1, horizon).astype(np.float32)

    # latest window for inference (last WINDOW raw points)
    x_last_raw = features[-WINDOW:].astype(np.float32)  # (WINDOW,2) raw
    x_last = scaler.transform(x_last_raw).reshape(1, WINDOW, FEATURES).astype(np.float32)

    return df, scaler, X_train, Y_train_scaled, X_val, Y_val_scaled, x_last


# =========================
# === Models: DIRECT multi-step
# =========================
def direct_baseline_lstm(df, horizon: int, epochs=100, return_losses=False):
    df, scaler, X_train, Y_train, X_val, Y_val, x_last = build_direct_xy(df, horizon=horizon)

    model = Sequential([
        Input(shape=(WINDOW, FEATURES)),
        LSTM(64, return_sequences=True),
        LSTM(32),
        Dense(horizon)
    ])
    model.compile(optimizer="adam", loss="mse")

    hist = model.fit(
        X_train, Y_train,
        validation_data=(X_val, Y_val),
        epochs=epochs, batch_size=32, verbose=0
    )
    train_loss = float(hist.history["loss"][-1])
    val_loss = float(hist.history["val_loss"][-1])

    preds_scaled = model.predict(x_last, verbose=0)[0]  # (horizon,)
    dummy = np.zeros((horizon, 2), dtype=np.float32)
    dummy[:, 0] = preds_scaled
    dummy[:, 1] = df["volume"].iloc[-1]
    preds = scaler.inverse_transform(dummy)[:, 0]

    if return_losses:
        return preds, train_loss, val_loss
    return preds


def direct_rw_input_lstm(df, horizon: int, epochs=100, return_losses=False):
    df, scaler, X_train, Y_train, X_val, Y_val, x_last = build_direct_xy(df, horizon=horizon)

    w = build_recency_weights_window(
        WINDOW, method=RW_INPUT_METHOD,
        w_min=RW_INPUT_W_MIN, w_max=RW_INPUT_W_MAX, gamma=RW_INPUT_GAMMA
    )
    X_train_w = X_train * w
    X_val_w = X_val * w
    x_last_w = x_last * w

    model = Sequential([
        Input(shape=(WINDOW, FEATURES)),
        LSTM(64, return_sequences=True),
        LSTM(32),
        Dense(horizon)
    ])
    model.compile(optimizer="adam", loss="mse")

    hist = model.fit(
        X_train_w, Y_train,
        validation_data=(X_val_w, Y_val),
        epochs=epochs, batch_size=32, verbose=0
    )
    train_loss = float(hist.history["loss"][-1])
    val_loss = float(hist.history["val_loss"][-1])

    preds_scaled = model.predict(x_last_w, verbose=0)[0]
    dummy = np.zeros((horizon, 2), dtype=np.float32)
    dummy[:, 0] = preds_scaled
    dummy[:, 1] = df["volume"].iloc[-1]
    preds = scaler.inverse_transform(dummy)[:, 0]

    if return_losses:
        return preds, train_loss, val_loss
    return preds


def direct_rw_loss_lstm(df, horizon: int, epochs=100, return_losses=False):
    df, scaler, X_train, Y_train, X_val, Y_val, x_last = build_direct_xy(df, horizon=horizon)

    sample_w = build_sample_weights(
        n=len(Y_train),
        mode=LOSS_WEIGHT_MODE,
        w_min=LOSS_W_MIN, w_max=LOSS_W_MAX, gamma=LOSS_EXP_GAMMA
    )

    model = Sequential([
        Input(shape=(WINDOW, FEATURES)),
        LSTM(64, return_sequences=True),
        LSTM(32),
        Dense(horizon)
    ])
    model.compile(optimizer="adam", loss="mse")

    hist = model.fit(
        X_train, Y_train,
        sample_weight=sample_w,
        validation_data=(X_val, Y_val),
        epochs=epochs, batch_size=32, verbose=0
    )
    train_loss = float(hist.history["loss"][-1])
    val_loss = float(hist.history["val_loss"][-1])

    preds_scaled = model.predict(x_last, verbose=0)[0]
    dummy = np.zeros((horizon, 2), dtype=np.float32)
    dummy[:, 0] = preds_scaled
    dummy[:, 1] = df["volume"].iloc[-1]
    preds = scaler.inverse_transform(dummy)[:, 0]

    if return_losses:
        return preds, train_loss, val_loss
    return preds


# =========================
# === True-future forecast command (default RW-Loss direct)
# =========================
async def forecast_direct_with_future(update, horizon: int):
    df_now = get_real_time_data()
    preds = direct_rw_loss_lstm(df_now, horizon=horizon, epochs=20, return_losses=False)
    current_price = float(df_now["close"].iloc[-1])

    msg = (
        f"📈 RW-Loss-LSTM DIRECT Forecast for {horizon} Minute(s)\n"
        f"➡️ Current Price: {current_price:.2f}\n"
        f"🔮 Predicted: {', '.join([f'{p:.2f}' for p in preds])}\n"
        f"⏳ Waiting for actual future prices..."
    )
    await update.message.reply_text(msg)

    await asyncio.sleep(horizon * 60)

    df_future_all = get_real_time_data()

    # context window right before future horizon
    df_ctx = df_future_all.tail(horizon + PLOT_CONTEXT).head(PLOT_CONTEXT)
    ctx_times = df_ctx["datetime"].values
    ctx_prices = df_ctx["close"].values

    # future actual
    df_future = df_future_all.tail(horizon)
    fut_times = df_future["datetime"].values
    fut_prices = df_future["close"].values

    metrics = compute_metrics_dict(fut_prices, preds)
    stats_text = (
        "📊 Metrics:\n"
        f"MAE: {metrics['MAE']:.4f}\n"
        f"RMSE: {metrics['RMSE']:.4f}\n"
        f"MAPE(%): {metrics['MAPE']:.4f}\n"
        f"R2: {metrics['R2']:.4f}"
    )

    buf = plot_compare_forecasts_with_context(
        ctx_times, ctx_prices,
        fut_times, fut_prices,
        {"RW-Loss": preds},
        title=f"DIRECT RW-Loss {horizon}M Forecast vs Actual (+{PLOT_CONTEXT}m context)"
    )

    await update.message.reply_text(f"✅ True-Future Results (DIRECT RW-Loss) {horizon}M\n{stats_text}")
    await update.message.reply_photo(photo=InputFile(buf, filename=f"direct_rw_loss_{horizon}m.png"))


# =========================
# === Compare command (direct multi-step)
# =========================
async def compare_direct(update: Update, horizon: int):
    await update.message.reply_text(f"🧪 DIRECT Compare {horizon}m: training 3 models...")

    try:
        df_now = get_real_time_data()

        pred_b, tr_b, va_b = direct_baseline_lstm(df_now, horizon=horizon, epochs=10, return_losses=True)
        pred_i, tr_i, va_i = direct_rw_input_lstm(df_now, horizon=horizon, epochs=10, return_losses=True)
        pred_l, tr_l, va_l = direct_rw_loss_lstm(df_now, horizon=horizon, epochs=10, return_losses=True)

        await update.message.reply_text(f"⏳ Waiting {horizon} minute(s) for true future actuals...")
        await asyncio.sleep(horizon * 60)

        df_future_all = get_real_time_data()

        df_ctx = df_future_all.tail(horizon + PLOT_CONTEXT).head(PLOT_CONTEXT)
        ctx_times = df_ctx["datetime"].values
        ctx_prices = df_ctx["close"].values

        df_future = df_future_all.tail(horizon)
        fut_times = df_future["datetime"].values
        fut_prices = df_future["close"].values

        results = {
            "Baseline": compute_metrics_dict(fut_prices, pred_b),
            "RW-Input": compute_metrics_dict(fut_prices, pred_i),
            "RW-Loss": compute_metrics_dict(fut_prices, pred_l),
        }
        losses = {
            "Baseline": {"train_loss": tr_b, "val_loss": va_b},
            "RW-Input": {"train_loss": tr_i, "val_loss": va_i},
            "RW-Loss": {"train_loss": tr_l, "val_loss": va_l},
        }

        append_compare_to_csv(horizon, results, losses, COMPARE_CSV_PATH)

        table = (
            f"{horizon}-Minute DIRECT Comparison (True-Future)\n\n"
            "Model     |   MAE   |  RMSE  |  MAPE% |    R2\n"
            "----------|---------|--------|--------|----------\n"
        )
        for name in ["Baseline", "RW-Input", "RW-Loss"]:
            m = results[name]
            table += f"{name:<9} | {m['MAE']:>7.4f} | {m['RMSE']:>6.4f} | {m['MAPE']:>6.3f} | {m['R2']:>8.4f}\n"

        await update.message.reply_text(f"```\n{table}\n```", parse_mode="Markdown")

        loss_msg = (
            "📉 Training vs Validation Loss (MSE)\n"
            f"Baseline: train={tr_b:.6f}, val={va_b:.6f}\n"
            f"RW-Input: train={tr_i:.6f}, val={va_i:.6f}\n"
            f"RW-Loss:  train={tr_l:.6f}, val={va_l:.6f}"
        )
        await update.message.reply_text(loss_msg)

        buf = plot_compare_forecasts_with_context(
            ctx_times, ctx_prices,
            fut_times, fut_prices,
            {"Baseline": pred_b, "RW-Input": pred_i, "RW-Loss": pred_l},
            title=f"{horizon}M DIRECT Forecast Comparison (+{PLOT_CONTEXT}m context)"
        )
        await update.message.reply_photo(photo=InputFile(buf, filename=f"direct_compare_{horizon}m.png"))
        await update.message.reply_text(f"💾 Saved DIRECT comparison to {COMPARE_CSV_PATH}")

    except Exception as e:
        await update.message.reply_text(f"❌ DIRECT compare failed: {e}")


# =========================
# === Commands
# =========================
async def forecast_1m(update, context): await forecast_direct_with_future(update, 1)
async def forecast_5m(update, context): await forecast_direct_with_future(update, 5)
async def forecast_15m(update, context): await forecast_direct_with_future(update, 15)
async def forecast_30m(update, context): await forecast_direct_with_future(update, 30)

async def compare_1m(update, context): await compare_direct(update, 1)
async def compare_5m(update, context): await compare_direct(update, 5)
async def compare_15m(update, context): await compare_direct(update, 15)
async def compare_30m(update, context): await compare_direct(update, 30)

async def price_1m(update, context):
    df = get_real_time_data().tail(1)
    await update.message.reply_text(f"Price now: {float(df['close'].iloc[-1]):.3f}")


async def startup(app):
    df = get_real_time_data().tail(1)
    await app.bot.send_message(chat_id=CHAT_ID, text=f"Bot started (DIRECT). Price: {float(df['close'].iloc[-1]):.3f}")


# =========================
# === Main
# =========================
if __name__ == "__main__":
    app = ApplicationBuilder().token(BOT_TOKEN).post_init(startup).build()

    app.add_handler(CommandHandler("forecast_1m", forecast_1m))
    app.add_handler(CommandHandler("forecast_5m", forecast_5m))
    app.add_handler(CommandHandler("forecast_15m", forecast_15m))
    app.add_handler(CommandHandler("forecast_30m", forecast_30m))

    app.add_handler(CommandHandler("compare_1m", compare_1m))
    app.add_handler(CommandHandler("compare_5m", compare_5m))
    app.add_handler(CommandHandler("compare_15m", compare_15m))
    app.add_handler(CommandHandler("compare_30m", compare_30m))

    app.add_handler(CommandHandler("price_1m", price_1m))

    print("✅ DIRECT bot running...")
    app.run_polling()