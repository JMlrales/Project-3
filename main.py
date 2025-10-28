# src/main.py
import pandas as pd
import numpy as np
from pathlib import Path
import tensorflow as tf
import mlflow
import mlflow.tensorflow

# Importar funciones del proyecto
from data_yfinance import get_data
from preprocessing import end_to_end_prepare
from model_mlp import build_mlp
from model_cnn import build_cnn
from model_lstm import build_lstm
from backtest import run_backtest
from metrics_perf import evaluate_performance
import matplotlib.pyplot as plt



# Configuración global
GLOBAL_SEED = 42
tf.keras.utils.set_random_seed(GLOBAL_SEED)

# ============================================================
# 🔧 MAIN PIPELINE
# ============================================================

def main():
    print("\n🚀 Iniciando pipeline de Deep Trading...\n")

    # --- 1️⃣ Descargar datos ---
    ticker = "AAPL"     # 🔹 Puedes cambiar a "BTC-USD", "MSFT", etc.
    df_raw = get_data(ticker)
    print(f"✅ Datos descargados para {ticker} -> {df_raw.shape[0]} filas")

    # --- 2️⃣ Normalizar columnas ---
    # (soluciona MultiIndex o nombres raros)
    if isinstance(df_raw.columns, pd.MultiIndex):
        df_raw.columns = [
            "_".join([str(lvl) for lvl in col if lvl]) for col in df_raw.columns
        ]
        print("🧹 Aplanadas columnas MultiIndex profundas:", df_raw.columns.tolist())

    rename_map = {}
    for col in df_raw.columns:
        col_lower = col.lower()
        if "close" in col_lower:
            rename_map[col] = "Close"
        elif "open" in col_lower:
            rename_map[col] = "Open"
        elif "high" in col_lower:
            rename_map[col] = "High"
        elif "low" in col_lower:
            rename_map[col] = "Low"
        elif "vol" in col_lower:
            rename_map[col] = "Volume"

    df_raw.rename(columns=rename_map, inplace=True)

    required_cols = {"Close", "High", "Low", "Open", "Volume"}
    missing = required_cols - set(df_raw.columns)
    if missing:
        raise ValueError(f"❌ Faltan columnas: {missing}. Columnas actuales: {df_raw.columns.tolist()}")

    print("✅ Columnas normalizadas:", df_raw.columns.tolist())
    print(df_raw.head())

    # --- 3️⃣ Preprocesamiento completo ---
    print("\n⚙️ Ejecutando end_to_end_prepare()...\n")
    (X_train, y_train,
     X_val, y_val,
     X_test, y_test,
     feature_cols,
     test_close) = end_to_end_prepare(df_raw)

    # --- 3.5️⃣ Remap de etiquetas (-1,0,1) → (0,1,2) ---
    remap = {-1: 0, 0: 1, 1: 2}
    y_train = np.vectorize(remap.get)(y_train)
    y_val   = np.vectorize(remap.get)(y_val)
    y_test  = np.vectorize(remap.get)(y_test)

    print(f"🔢 Distribución de etiquetas remapeadas:")
    for name, y in zip(["Train", "Val", "Test"], [y_train, y_val, y_test]):
        unique, counts = np.unique(y, return_counts=True)
        print(f"  {name}: {dict(zip(unique, counts))}")

    print("\n✅ Preprocesamiento completo")
    print(f"Train: {X_train.shape}, Val: {X_val.shape}, Test: {X_test.shape}")
    print(f"Features: {len(feature_cols)} -> {feature_cols[:5]}...\n")

    # --- 4️⃣ Seleccionar arquitectura ---
    arch = "mlp"  # 🔹 Cambia a "cnn" o "lstm" si deseas
    input_shape = X_train.shape[1:]
    num_classes = len(np.unique(y_train))

    print(f"🧠 Entrenando modelo {arch.upper()} con input_shape={input_shape}, num_classes={num_classes}")

    if arch == "mlp":
        model = build_mlp(input_shape, num_classes)
    elif arch == "cnn":
        model = build_cnn(input_shape, num_classes)
    elif arch == "lstm":
        model = build_lstm(input_shape, num_classes)
    else:
        raise ValueError("Modelo no válido. Usa: mlp | cnn | lstm")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss=tf.keras.losses.SparseCategoricalCrossentropy(),
        metrics=["accuracy"]
    )

    # --- 5️⃣ Entrenamiento ---
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=10,
        batch_size=64,
        verbose=1
    )

    # --- 6️⃣ Evaluación final ---
    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"\n🎯 Test Accuracy: {acc:.4f} | Loss: {loss:.4f}")
    # === 1. Predicciones discretas en test ===
    # Nota: y_test ya está mapeado a {0,1,2} antes. Igual para y_train/y_val.
    #       El modelo devuelve probs en ese mismo espacio [0,1,2].
    y_prob_test = model.predict(X_test, verbose=0)  # shape [N,3]
    y_pred_classes = y_prob_test.argmax(axis=1)  # 0,1,2

    # regresar a {-1,0,1}
    inv_map = {0: -1, 1: 0, 2: 1}
    signal_pred = np.vectorize(inv_map.get)(y_pred_classes)

    # === 2. Necesitamos las fechas y el Close reales alineados con X_test ===
    # IMPORTANTE:
    # end_to_end_prepare(...) debe conservar las fechas originales (índice) de test
    # y los precios de cierre correspondientes. Si todavía no lo devuelve,
    # modifícalo para que además de (X_train,...feature_cols) retorne:
    #   test_index, test_close_series
    #
    # Supongamos que ya lo modificaste y ahora tienes:
    #   X_test_index  -> índice datetime del test
    #   test_close    -> Serie de precios "Close" alineada al test
    #
    # Si aún no lo tienes, ese es el único cambio que necesitas hacer en preprocessing.

    bt_input = pd.DataFrame({
        "Close": test_close.values,  # precio real
        "signal_pred": signal_pred,  # señal del modelo
    }, index=test_close.index)

    # Limpieza final (por seguridad contra NaN desalineado)
    bt_input = bt_input.dropna()

    # === 3. Correr backtest en el periodo de TEST ===
    equity_df = run_backtest(
        df_prices_signals=bt_input,
        initial_capital=1_000_000.0,
        commission=0.00125,  # 0.125%
        borrow_rate_annual=0.0025,  # 0.25%
        sl_pct=0.03,
        tp_pct=0.06,
        exposure_frac=1.0
    )
    equity_df.columns = [c.lower() for c in equity_df.columns]  # convierte todo a minúsculas

    # --- Graficar curva de capital ---
    plt.figure(figsize=(10, 5))
    plt.plot(equity_df.index, equity_df["equity"], label="Capital (Equity Curve)", color="blue")
    plt.plot(equity_df.index, equity_df["close"] / equity_df["close"].iloc[0],
             '--', label="Precio Normalizado", color="orange")
    plt.title("Evolución del Capital vs Precio del Activo")
    plt.xlabel("Fecha")
    plt.ylabel("Valor")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.show()

    # === 4. Métricas de performance del sistema de trading ===
    perf = evaluate_performance(equity_df)

    print("\n📈 Resultados del Backtest (TEST set, out-of-sample):")
    for k, v in perf.items():
        print(f"{k}: {v:.4f}")

    print("\n📊 Últimos 5 puntos de la curva de equity:")
    print(equity_df.tail())

    # (Opcional) guarda la curva para graficarla luego en el reporte
    equity_df.to_csv("models/equity_curve_test.csv")
    print("\n💾 Equity curve guardada en models/equity_curve_test.csv")
    # --- 7️⃣ Guardar modelo ---
    Path("models").mkdir(exist_ok=True)
    model.save(f"models/{arch}_best.keras")
    print(f"💾 Modelo guardado en: models/{arch}_best.keras")

    print("\n✅ Pipeline completo y sin errores.")
    plt.figure(figsize=(12, 6))
    plt.plot(equity_df.index, equity_df["Equity"], label="Capital (Equity Curve)", linewidth=2)
    plt.plot(equity_df.index, equity_df["price"] * (equity_df["Equity"].iloc[0] / equity_df["price"].iloc[0]),
             label="Precio Normalizado", linestyle="--", alpha=0.7)

    plt.title("Evolución del Capital vs Precio del Activo")
    plt.xlabel("Fecha")
    plt.ylabel("Valor")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig("models/equity_curve_plot.png", dpi=300)
    plt.show()

    print("📊 Gráfica de capital guardada en: models/equity_curve_plot.png")

# ============================================================
# 🚀 EJECUCIÓN
# ============================================================
if __name__ == "__main__":
    main()
