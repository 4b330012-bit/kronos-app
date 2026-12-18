import re
import requests
import streamlit as st
import pandas as pd
import yfinance as yf
import plotly.graph_objects as go
from model import Kronos, KronosTokenizer, KronosPredictor

st.set_page_config(page_title="Kronos 股價預測工具", layout="wide")
st.title("📈 Kronos K 線走勢預測")
st.caption("台股直接輸入數字如 2330、2303、0050（使用 FinMind 資料源，避開雲端限流）；美股輸入如 NVDA、AAPL；加密貨幣如 BTC-USD。僅供研究觀察，非投資建議。")

@st.cache_resource
def load_kronos():
    tokenizer = KronosTokenizer.from_pretrained("NeoQuasar/Kronos-Tokenizer-base")
    model = Kronos.from_pretrained("NeoQuasar/Kronos-small")
    return KronosPredictor(model, tokenizer, max_context=512)

def _download_finmind(stock_id: str):
    url = "https://api.finmindtrade.com/api/v4/data"
    params = {
        "dataset": "TaiwanStockPrice",
        "data_id": stock_id,
        "start_date": "2020-01-01",
    }
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    data = resp.json().get("data", [])
    if not data:
        return None, None
    raw = pd.DataFrame(data)
    df = pd.DataFrame({
        "timestamps": pd.to_datetime(raw["date"]),
        "open": raw["open"].astype(float),
        "high": raw["max"].astype(float),
        "low": raw["min"].astype(float),
        "close": raw["close"].astype(float),
        "volume": raw["Trading_Volume"].astype(float),
    })
    df["amount"] = df["close"] * df["volume"]
    df = df.dropna().reset_index(drop=True)
    if df.empty:
        return None, None
    return df, f"{stock_id} (FinMind)"

def _download_yfinance(symbol: str):
    t = yf.Ticker(symbol)
    raw = t.history(start="2020-01-01", auto_adjust=False)
    if raw is None or raw.empty:
        return None, None
    raw = raw.reset_index()
    ts = pd.to_datetime(raw["Date"]).dt.tz_localize(None)
    df = pd.DataFrame({
        "timestamps": ts,
        "open": raw["Open"],
        "high": raw["High"],
        "low": raw["Low"],
        "close": raw["Close"],
        "volume": raw["Volume"],
    })
    df["amount"] = df["close"] * df["volume"]
    df = df.dropna().reset_index(drop=True)
    if df.empty:
        return None, None
    return df, symbol

@st.cache_data(ttl=300)
def fetch_any_stock(user_input: str):
    sym = user_input.strip().upper()
    errors = []

    tw_match = re.match(r"^(\d{4,6}[A-Z]?)(\.TW|\.TWO)?$", sym)
    if tw_match:
        stock_id = tw_match.group(1)
        try:
            df, resolved = _download_finmind(stock_id)
            if df is not None:
                return df, resolved, None
            errors.append(f"FinMind {stock_id}: 無資料")
        except Exception as e:
            errors.append(f"FinMind {stock_id}: {e}")

    if "." in sym or "-" in sym:
        candidates = [sym]
    elif re.match(r"^\d{4,6}[A-Z]?$", sym):
        candidates = [f"{sym}.TW", f"{sym}.TWO", sym]
    else:
        candidates = [sym, f"{sym}.TW", f"{sym}.TWO"]

    for cand in candidates:
        try:
            df, resolved = _download_yfinance(cand)
            if df is not None:
                return df, resolved, None
            errors.append(f"yfinance {cand}: 回傳空資料")
        except Exception as e:
            errors.append(f"yfinance {cand}: {e}")

    return None, None, " | ".join(errors)

with st.sidebar:
    st.header("參數設定")
    user_ticker = st.text_input("輸入股票/標的代碼", value="0050", placeholder="例如：2330、2303、0050、NVDA、BTC-USD")
    lookback = st.slider("參考過去幾天 K 線 (lookback)", min_value=100, max_value=500, value=200, step=20)
    pred_len = st.slider("預測未來幾天 (pred_len)", min_value=5, max_value=40, value=10, step=5)
    sample_count = st.slider("採樣次數 (越高越穩定但較慢)", min_value=1, max_value=5, value=1)
    run_btn = st.button("開始預測", type="primary", use_container_width=True)

if run_btn:
    if not user_ticker.strip():
        st.warning("請先輸入代碼！")
    else:
        with st.spinner(f"正在抓取 {user_ticker.strip().upper()} 的歷史資料..."):
            df, resolved_symbol, err_msg = fetch_any_stock(user_ticker)
            if df is None:
                st.error(f"找不到 `{user_ticker}` 的資料。\n\n詳細原因：{err_msg}")
                st.stop()

            if len(df) < lookback:
                st.info(f"歷史資料共 {len(df)} 筆（少於設定的 {lookback} 筆），自動改用全部資料進行預測。")
                lookback = len(df)

            predictor = load_kronos()

        with st.spinner(f"正在使用 Kronos 預測 {resolved_symbol} 未來 {pred_len} 個工作日..."):
            x_df = df.tail(lookback)[["open", "high", "low", "close", "volume", "amount"]].reset_index(drop=True)
            x_timestamp = df.tail(lookback)["timestamps"].reset_index(drop=True)

            last_date = x_timestamp.iloc[-1]
            last_close = float(x_df["close"].iloc[-1])
            y_timestamp = pd.Series(pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=pred_len))

            pred_df = predictor.predict(
                df=x_df,
                x_timestamp=x_timestamp,
                y_timestamp=y_timestamp,
                pred_len=pred_len,
                T=1.0,
                top_p=0.9,
                sample_count=sample_count,
            )

        st.success(f"已取得資料：**{resolved_symbol}**（最新交易日：{last_date.strftime('%Y-%m-%d')}，收盤價：{last_close:.2f}）")

        recent_n = min(60, len(df))
        hist_df = df.tail(recent_n)

        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=hist_df["timestamps"],
            y=hist_df["close"],
            mode="lines",
            name="歷史收盤價",
            line=dict(color="#2962FF", width=2)
        ))

        pred_dates = [last_date] + list(y_timestamp)
        pred_prices = [last_close] + list(pred_df["close"].values)

        fig.add_trace(go.Scatter(
            x=pred_dates,
            y=pred_prices,
            mode="lines+markers",
            name="Kronos 預測走勢",
            line=dict(color="#FF6D00", width=2, dash="dash"),
            marker=dict(size=4)
        ))

        fig.update_layout(
            title=f"{resolved_symbol} 收盤價與未來 {pred_len} 個工作日預測",
            xaxis_title="日期",
            yaxis_title="價格",
            hovermode="x unified",
            height=500,
        )
        st.plotly_chart(fig, use_container_width=True)

        end_pred = float(pred_df["close"].iloc[-1])
        diff_pct = (end_pred - last_close) / last_close * 100
        st.metric(
            label=f"第 {pred_len} 天預測收盤價 ({y_timestamp.iloc[-1].strftime('%Y-%m-%d')})",
            value=f"{end_pred:.2f}",
            delta=f"{end_pred - last_close:+.2f} ({diff_pct:+.2f}%)"
        )

        result_df = pd.DataFrame({
            "日期": y_timestamp.dt.strftime("%Y-%m-%d"),
            "預測開盤": pred_df["open"].round(2).values,
            "預測最高": pred_df["high"].round(2).values,
            "預測最低": pred_df["low"].round(2).values,
            "預測收盤": pred_df["close"].round(2).values,
        })
        st.dataframe(result_df, use_container_width=True, hide_index=True)
