# Complete pipeline script for S&P 500 Stock Performance (2014-2017)
from pathlib import Path
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
from scipy import stats
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from statsmodels.tsa.seasonal import seasonal_decompose

BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "S&P 500 Stock Prices 2014-2017.csv"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

SELECTED_SYMBOLS = ["AAPL", "JNJ", "JPM", "MSFT", "PG"]
ALPHA = 0.05


def main() -> None:
    # 1. Load and clean dataset
    df = pd.read_csv(CSV_PATH)
    df["date"] = pd.to_datetime(df["date"])
    df_clean = df.dropna(subset=["symbol", "date", "close", "volume"]).drop_duplicates(
        subset=["symbol", "date"]
    )

    # Identify symbols with full trading history
    day_counts = df_clean.groupby("symbol")["date"].nunique()
    max_days = int(day_counts.max())
    full_history_symbols = day_counts[day_counts == max_days].index.tolist()

    print(f"Total rows: {len(df)} | Unique symbols: {df['symbol'].nunique()}")
    print(f"Max trading days: {max_days} | Full-history symbols: {len(full_history_symbols)}")

    df_sub = (
        df_clean[df_clean["symbol"].isin(SELECTED_SYMBOLS)]
        .sort_values(["symbol", "date"])
        .copy()
    )

    # 2. Daily percentage returns and absolute returns per symbol
    df_sub["daily_return"] = df_sub.groupby("symbol")["close"].pct_change() * 100
    df_sub["abs_daily_return"] = df_sub["daily_return"].abs()

    # 3. Descriptive statistics & SciPy distribution/normality summary
    summary_stats = (
        df_sub.groupby("symbol")
        .agg(
            close_mean=("close", "mean"),
            close_median=("close", "median"),
            close_min=("close", "min"),
            close_max=("close", "max"),
            close_std=("close", "std"),
            close_var=("close", "var"),
            return_mean_pct=("daily_return", "mean"),
            return_volatility_pct=("daily_return", "std"),
        )
        .round(4)
    )
    summary_stats.to_csv(OUTPUT_DIR / "descriptive_summary.csv")
    print("\nDescriptive summary saved to outputs/descriptive_summary.csv")

    df_ret = df_sub.dropna(subset=["daily_return", "volume"]).copy()
    dist_rows = []
    for sym, grp in df_ret.groupby("symbol"):
        r = grp["daily_return"].to_numpy()
        desc = stats.describe(r)
        k2_stat, k2_p = stats.normaltest(r)
        iqr_val = float(np.percentile(r, 75) - np.percentile(r, 25))
        dist_rows.append({
            "symbol": sym,
            "ret_min_pct": desc.minmax[0],
            "ret_max_pct": desc.minmax[1],
            "ret_iqr_pct": iqr_val,
            "ret_skew": desc.skewness,
            "ret_kurtosis_excess": desc.kurtosis,
            "dagostino_k2": k2_stat,
            "dagostino_p": k2_p,
            "non_normal_at_5pct": bool(k2_p < ALPHA),
        })
    dist_df = pd.DataFrame(dist_rows).round(4)
    dist_df.to_csv(OUTPUT_DIR / "distribution_normality.csv", index=False)

    # 4. Hypothesis testing (Wilcoxon, Spearman, Kruskal-Wallis)
    hyp_rows = []
    for sym, grp in df_ret.groupby("symbol"):
        w_stat, w_p = stats.wilcoxon(grp["daily_return"])
        rho_ret, p_ret = stats.spearmanr(grp["volume"], grp["daily_return"])
        rho_abs, p_abs = stats.spearmanr(grp["volume"], grp["abs_daily_return"])
        hyp_rows.append({
            "symbol": sym,
            "wilcoxon_w": round(float(w_stat), 2),
            "wilcoxon_p": round(float(w_p), 6),
            "reject_h0_wilcoxon": bool(w_p < ALPHA),
            "spearman_vol_ret": round(float(rho_ret), 4),
            "spearman_vol_ret_p": float(p_ret),
            "spearman_vol_abs_ret": round(float(rho_abs), 4),
            "spearman_vol_abs_ret_p": float(p_abs),
        })
    hyp_df = pd.DataFrame(hyp_rows)
    hyp_df.to_csv(OUTPUT_DIR / "hypothesis_tests_per_symbol.csv", index=False)

    groups = [grp["daily_return"].to_numpy() for _, grp in df_ret.groupby("symbol")]
    kw_stat, kw_p = stats.kruskal(*groups)
    print(f"\nKruskal-Wallis across 5 symbols: H = {kw_stat:.4f}, p = {kw_p:.6f}")

    # 5. Time-series analysis on AAPL (moving averages, rolling volatility, ACF/PACF, decomposition)
    ts_aapl = (
        df_sub[df_sub["symbol"] == "AAPL"]
        .sort_values("date")
        .set_index("date")
        .copy()
    )
    ts_aapl["ma_20"] = ts_aapl["close"].rolling(window=20).mean()
    ts_aapl["ma_50"] = ts_aapl["close"].rolling(window=50).mean()
    ts_aapl["rolling_vol_20d"] = ts_aapl["daily_return"].rolling(window=20).std()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    ax1.plot(ts_aapl.index, ts_aapl["close"], label="Close Price", linewidth=1.5)
    ax1.plot(ts_aapl.index, ts_aapl["ma_20"], label="20-Day MA", linestyle="--")
    ax1.plot(ts_aapl.index, ts_aapl["ma_50"], label="50-Day MA", linestyle="-.")
    ax1.set_title("AAPL Close Price & Moving Averages")
    ax1.set_ylabel("Close Price")
    ax1.legend(loc="upper left")
    ax1.grid(True, linestyle="--", alpha=0.35)

    ax2.plot(ts_aapl.index, ts_aapl["rolling_vol_20d"], color="darkorange", label="20-Day Volatility (%)")
    ax2.set_title("AAPL 20-Day Rolling Volatility")
    ax2.set_ylabel("Volatility (%)")
    ax2.set_xlabel("Date")
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=6))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax2.legend(loc="upper left")
    ax2.grid(True, linestyle="--", alpha=0.35)
    plt.xticks(rotation=30)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "aapl_trends_volatility.png", dpi=200, bbox_inches="tight")
    plt.close(fig)

    ret_clean = ts_aapl["daily_return"].dropna()
    fig_acf, (ax_a, ax_p) = plt.subplots(1, 2, figsize=(11, 4))
    plot_acf(ret_clean, lags=20, ax=ax_a)
    plot_pacf(ret_clean, lags=20, ax=ax_p, method="ywm")
    plt.tight_layout()
    fig_acf.savefig(OUTPUT_DIR / "aapl_acf_pacf.png", dpi=200, bbox_inches="tight")
    plt.close(fig_acf)

    close_b = ts_aapl["close"].asfreq("B").interpolate(method="time")
    decomp = seasonal_decompose(close_b, model="additive", period=5)
    fig_dec = decomp.plot()
    fig_dec.set_size_inches(10, 6.5)
    plt.tight_layout()
    fig_dec.savefig(OUTPUT_DIR / "aapl_decomposition.png", dpi=200, bbox_inches="tight")
    plt.close(fig_dec)

    # 6. Correlation analysis with Spearman & Plotly exports
    returns_pivot = df_sub.pivot(index="date", columns="symbol", values="daily_return").dropna()
    ret_corr = returns_pivot.corr(method="spearman").round(4)
    ret_corr.to_csv(OUTPUT_DIR / "spearman_return_correlation.csv")

    fig_hm = px.imshow(
        ret_corr,
        text_auto=True,
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Spearman Correlation of Daily Returns Across Selected Stocks",
    )
    fig_hm.write_html(str(OUTPUT_DIR / "spearman_return_correlation.html"))

    vol_20d_pivot = returns_pivot.rolling(window=20).std().dropna()
    vol_corr = vol_20d_pivot.corr(method="spearman").round(4)
    vol_corr.to_csv(OUTPUT_DIR / "spearman_volatility_correlation.csv")

    print("\nPipeline completed successfully. Outputs saved in:", OUTPUT_DIR)


if __name__ == "__main__":
    main()