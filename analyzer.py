"""
Stock analysis engine: fetches data from yfinance, Alpha Vantage, and Finviz,
then computes valuation, growth, financials, technicals, risk score, and thesis.
"""
import os
import math
import json
import time
import warnings
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv

load_dotenv()
warnings.filterwarnings("ignore")

ALPHA_VANTAGE_KEY = os.getenv("ALPHA_VANTAGE_API_KEY", "")
AV_BASE = "https://www.alphavantage.co/query"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}

# ── helpers ──────────────────────────────────────────────────────────────────

def _safe(val, default=None):
    """Return val if it's a finite number, else default."""
    if val is None:
        return default
    try:
        f = float(val)
        return default if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return default


def _pct(new, old):
    if old and old != 0:
        return round((new - old) / abs(old) * 100, 2)
    return None


# ── technical indicators ─────────────────────────────────────────────────────

def _rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(com=period - 1, min_periods=period).mean()
    avg_loss = loss.ewm(com=period - 1, min_periods=period).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).round(2)


def _macd(series: pd.Series):
    ema12 = series.ewm(span=12, adjust=False).mean()
    ema26 = series.ewm(span=26, adjust=False).mean()
    macd_line = ema12 - ema26
    signal = macd_line.ewm(span=9, adjust=False).mean()
    hist = macd_line - signal
    return macd_line.round(4), signal.round(4), hist.round(4)


def _bollinger(series: pd.Series, period: int = 20):
    mid = series.rolling(period).mean()
    std = series.rolling(period).std()
    upper = mid + 2 * std
    lower = mid - 2 * std
    return upper.round(4), mid.round(4), lower.round(4)


def _compute_technicals(df: pd.DataFrame) -> dict:
    """Expects df with columns Open/High/Low/Close/Volume indexed by date."""
    if df is None or len(df) < 30:
        return {}
    close = df["Close"].squeeze()
    n = len(close)

    ma50 = close.rolling(50).mean().iloc[-1] if n >= 50 else None
    ma200 = close.rolling(200).mean().iloc[-1] if n >= 200 else None
    current = close.iloc[-1]

    rsi_series = _rsi(close) if n >= 15 else pd.Series(dtype=float)
    rsi_val = _safe(rsi_series.iloc[-1]) if len(rsi_series) else None

    macd_line, signal, hist = _macd(close)
    macd_val = _safe(macd_line.iloc[-1])
    macd_signal = _safe(signal.iloc[-1])
    macd_hist = _safe(hist.iloc[-1])

    bb_upper, bb_mid, bb_lower = _bollinger(close)
    bb_u = _safe(bb_upper.iloc[-1])
    bb_l = _safe(bb_lower.iloc[-1])

    week52_high = _safe(df["High"].squeeze().rolling(252).max().iloc[-1])
    week52_low = _safe(df["Low"].squeeze().rolling(252).min().iloc[-1])
    pct_from_high = _pct(current, week52_high) if week52_high else None
    pct_from_low = _pct(current, week52_low) if week52_low else None

    # build chart data – last 1 year OHLCV for candlestick
    chart_df = df.tail(252).copy()
    chart_df.index = chart_df.index.strftime("%Y-%m-%d")
    candle_data = {
        "dates": chart_df.index.tolist(),
        "open": chart_df["Open"].squeeze().round(2).tolist(),
        "high": chart_df["High"].squeeze().round(2).tolist(),
        "low": chart_df["Low"].squeeze().round(2).tolist(),
        "close": chart_df["Close"].squeeze().round(2).tolist(),
        "volume": chart_df["Volume"].squeeze().astype(int).tolist(),
    }

    # overlay MA lines for chart
    tail = df.tail(252)
    ma50_series = close.rolling(50).mean().tail(252)
    ma200_series = close.rolling(200).mean().tail(252)
    def _safe_list(lst):
        result = []
        for v in lst:
            if v is None:
                result.append(None)
            else:
                try:
                    f = float(v)
                    result.append(round(f, 2) if not math.isnan(f) else None)
                except (TypeError, ValueError):
                    result.append(None)
        return result

    ma50_data = _safe_list(ma50_series.tolist())
    ma200_data = _safe_list(ma200_series.tolist())

    # RSI series for chart
    rsi_tail = rsi_series.tail(252).tolist()
    rsi_chart = _safe_list(rsi_tail)

    # MACD chart
    macd_tail = macd_line.tail(252).tolist()
    signal_tail = signal.tail(252).tolist()
    hist_tail = hist.tail(252).tolist()

    bb_upper_tail = bb_upper.tail(252).tolist()
    bb_lower_tail = bb_lower.tail(252).tolist()
    bb_mid_tail = bb_mid.tail(252).tolist()

    def _clean(lst):
        return [round(v, 2) if v is not None and not math.isnan(v) else None for v in lst]

    return {
        "current_price": round(float(current), 2),
        "ma50": round(float(ma50), 2) if ma50 is not None and not math.isnan(ma50) else None,
        "ma200": round(float(ma200), 2) if ma200 is not None and not math.isnan(ma200) else None,
        "price_vs_ma50_pct": _pct(current, float(ma50)) if ma50 is not None and not math.isnan(ma50) else None,
        "price_vs_ma200_pct": _pct(current, float(ma200)) if ma200 is not None and not math.isnan(ma200) else None,
        "rsi": rsi_val,
        "macd": macd_val,
        "macd_signal": macd_signal,
        "macd_hist": macd_hist,
        "bb_upper": bb_u,
        "bb_lower": bb_l,
        "week52_high": week52_high,
        "week52_low": week52_low,
        "pct_from_52w_high": pct_from_high,
        "pct_from_52w_low": pct_from_low,
        "candle_data": candle_data,
        "ma50_series": ma50_data,
        "ma200_series": ma200_data,
        "rsi_series": rsi_chart,
        "macd_series": _clean(macd_tail),
        "signal_series": _clean(signal_tail),
        "hist_series": _clean(hist_tail),
        "bb_upper_series": _clean(bb_upper_tail),
        "bb_mid_series": _clean(bb_mid_tail),
        "bb_lower_series": _clean(bb_lower_tail),
    }


# ── yfinance ─────────────────────────────────────────────────────────────────

def _fetch_yfinance(ticker: str) -> dict:
    try:
        import yfinance as yf
        stock = yf.Ticker(ticker)
        try:
            info = stock.info or {}
        except Exception:
            info = {}
        if not info and not isinstance(info, dict):
            info = {}

        # Validate ticker exists (yfinance returns minimal dict for invalid tickers)
        if info and info.get("trailingPegRatio") is None and info.get("symbol") is None and len(info) < 5:
            return {"error": f"Ticker '{ticker}' not found or data unavailable"}

        # price history – 2 years for technicals, 5 years for financials chart
        try:
            hist_2y = stock.history(period="2y", auto_adjust=True)
        except Exception:
            hist_2y = pd.DataFrame()
        try:
            hist_5y = stock.history(period="5y", auto_adjust=True)
        except Exception:
            hist_5y = pd.DataFrame()

        # financials
        try:
            fin = stock.financials
        except Exception:
            fin = None
        try:
            cf = stock.cashflow
        except Exception:
            cf = None
        try:
            bs = stock.balance_sheet
        except Exception:
            bs = None

        # valuation
        pe = _safe(info.get("trailingPE"))
        fwd_pe = _safe(info.get("forwardPE"))
        ps = _safe(info.get("priceToSalesTrailing12Months"))
        pb = _safe(info.get("priceToBook"))
        ev = _safe(info.get("enterpriseValue"))
        ebitda = _safe(info.get("ebitda"))
        ev_ebitda = round(ev / ebitda, 2) if ev and ebitda and ebitda != 0 else None

        # growth – revenue YoY
        rev_growth = None
        eps_growth = None
        if fin is not None and not fin.empty and "Total Revenue" in fin.index:
            revs = fin.loc["Total Revenue"].sort_index()
            if len(revs) >= 2:
                rev_growth = _pct(revs.iloc[-1], revs.iloc[-2])
        if fin is not None and not fin.empty:
            eps_row = None
            for key in ["Basic EPS", "Diluted EPS", "Earnings Per Share"]:
                if key in fin.index:
                    eps_row = fin.loc[key].sort_index()
                    break
            if eps_row is not None and len(eps_row) >= 2:
                eps_growth = _pct(eps_row.iloc[-1], eps_row.iloc[-2])

        # FCF trend (last 4 years)
        fcf_trend = []
        if cf is not None and not cf.empty:
            op_key = next((k for k in ["Operating Cash Flow", "Total Cash From Operating Activities"] if k in cf.index), None)
            cap_key = next((k for k in ["Capital Expenditure", "Capital Expenditures"] if k in cf.index), None)
            if op_key:
                op_cf = cf.loc[op_key].sort_index()
                cap_ex = cf.loc[cap_key].sort_index() if cap_key else pd.Series(0, index=op_cf.index)
                cap_ex = cap_ex.reindex(op_cf.index).fillna(0)
                fcf = op_cf + cap_ex  # capex is negative in yfinance
                fcf_trend = []
                for d, v in fcf.items():
                    sv = _safe(v)
                    if sv is not None:
                        fcf_trend.append({"year": str(d.year), "fcf": round(sv / 1e9, 2)})
                fcf_trend = fcf_trend[-4:]

        # financial health
        de_ratio = _safe(info.get("debtToEquity"))
        # yfinance gives D/E as a percentage (e.g. 151 = 1.51x) for most tickers,
        # but occasionally returns a decimal already. Heuristic: divide by 100 only when > 5.
        if de_ratio is not None:
            de_ratio = round(de_ratio / 100, 2) if de_ratio > 5 else round(de_ratio, 2)
        current_ratio = _safe(info.get("currentRatio"))
        interest_coverage = None
        if fin is not None and not fin.empty:
            ebit_key = next((k for k in ["EBIT", "Operating Income"] if k in fin.index), None)
            int_key = next((k for k in ["Interest Expense", "Interest And Debt Expense"] if k in fin.index), None)
            if ebit_key and int_key:
                ebit_val = _safe(fin.loc[ebit_key].iloc[0])
                int_val = _safe(fin.loc[int_key].iloc[0])
                if int_val and abs(int_val) > 1e4:  # guard near-zero interest expense
                    interest_coverage = round(abs(ebit_val / int_val), 2)

        # revenue chart – last 5 years
        rev_chart = []
        if fin is not None and not fin.empty and "Total Revenue" in fin.index:
            rev_series = fin.loc["Total Revenue"].sort_index()
            for d, v in rev_series.items():
                sv = _safe(v)
                if sv is not None:
                    rev_chart.append({"year": str(d.year), "revenue": round(sv / 1e9, 2)})
            rev_chart = rev_chart[-5:]

        # short interest
        short_float = _safe(info.get("shortPercentOfFloat"))
        if short_float:
            short_float = round(short_float * 100, 2)

        # analyst consensus
        analyst_consensus = None
        rec = info.get("recommendationKey", "")
        if rec:
            analyst_consensus = rec.upper().replace("_", " ")

        return {
            "info": {
                "name": info.get("longName") or info.get("shortName") or ticker,
                "sector": info.get("sector", "N/A"),
                "industry": info.get("industry", "N/A"),
                "market_cap": _safe(info.get("marketCap")),
                "currency": info.get("currency", "USD"),
                "country": info.get("country", "N/A"),
                "website": info.get("website", ""),
                "description": (info.get("longBusinessSummary") or "")[:300],
            },
            "valuation": {
                "pe": pe,
                "forward_pe": fwd_pe,
                "ps": ps,
                "pb": pb,
                "ev_ebitda": ev_ebitda,
            },
            "growth": {
                "revenue_growth_yoy": rev_growth,
                "eps_growth_yoy": eps_growth,
                "fcf_trend": fcf_trend,
                "rev_chart": rev_chart,
            },
            "health": {
                "debt_to_equity": de_ratio,
                "current_ratio": current_ratio,
                "interest_coverage": interest_coverage,
            },
            "misc": {
                "short_float": short_float,
                "analyst_consensus": analyst_consensus,
                "earnings_growth": _safe(info.get("earningsGrowth")),
                "revenue_growth": _safe(info.get("revenueGrowth")),
                "profit_margin": _safe(info.get("profitMargins")),
                "beta": _safe(info.get("beta")),
            },
            "history_2y": hist_2y,
            "history_5y": hist_5y,
        }
    except Exception as exc:
        return {"error": str(exc)}


# ── Alpha Vantage ─────────────────────────────────────────────────────────────

def _fetch_av_news_sentiment(ticker: str) -> dict:
    if not ALPHA_VANTAGE_KEY:
        return {"error": "No API key"}
    try:
        params = {
            "function": "NEWS_SENTIMENT",
            "tickers": ticker,
            "apikey": ALPHA_VANTAGE_KEY,
            "limit": 10,
        }
        resp = requests.get(AV_BASE, params=params, timeout=10)
        data = resp.json()
        if "feed" not in data:
            info_msg = data.get("Information", "") or data.get("Note", "")
            if "rate limit" in info_msg.lower() or "api call frequency" in info_msg.lower():
                return {"error": "Alpha Vantage rate limit reached. Please wait 1 minute."}
            return {"error": info_msg or "No sentiment data"}
        articles = data["feed"][:10]
        if not articles:
            return {"score": None, "label": "N/A", "articles": []}
        # average relevance-weighted sentiment for ticker
        scores = []
        summaries = []
        for art in articles:
            for ts in art.get("ticker_sentiment", []):
                if ts.get("ticker", "").upper() == ticker.upper():
                    rel = float(ts.get("relevance_score", 0))
                    sen = float(ts.get("ticker_sentiment_score", 0))
                    scores.append(sen * rel)
            summaries.append({
                "title": art.get("title", ""),
                "source": art.get("source", ""),
                "url": art.get("url", ""),
                "time": art.get("time_published", "")[:10],
                "sentiment": art.get("overall_sentiment_label", ""),
            })
        avg = round(sum(scores) / len(scores), 4) if scores else None
        if avg is None:
            label = "N/A"
        elif avg > 0.15:
            label = "Bullish"
        elif avg > 0.05:
            label = "Somewhat Bullish"
        elif avg < -0.15:
            label = "Bearish"
        elif avg < -0.05:
            label = "Somewhat Bearish"
        else:
            label = "Neutral"
        return {"score": avg, "label": label, "articles": summaries}
    except Exception as exc:
        return {"error": str(exc)}


def _fetch_av_earnings(ticker: str) -> dict:
    if not ALPHA_VANTAGE_KEY:
        return {"error": "No API key"}
    try:
        params = {"function": "EARNINGS", "symbol": ticker, "apikey": ALPHA_VANTAGE_KEY}
        resp = requests.get(AV_BASE, params=params, timeout=10)
        data = resp.json()
        quarterly = data.get("quarterlyEarnings", [])[:8]
        if not quarterly:
            info_msg = data.get("Information", "") or data.get("Note", "")
            if info_msg and ("rate limit" in info_msg.lower() or "api call frequency" in info_msg.lower()):
                return {"error": "Alpha Vantage rate limit reached."}
            return {"error": info_msg or "No earnings data"}
        beats = sum(
            1 for q in quarterly
            if q.get("surprise") and float(q["surprise"] or 0) > 0
        )
        earnings_list = []
        for q in quarterly:
            earnings_list.append({
                "date": q.get("fiscalDateEnding", ""),
                "reported": _safe(q.get("reportedEPS")),
                "estimated": _safe(q.get("estimatedEPS")),
                "surprise_pct": _safe(q.get("surprisePercentage")),
            })
        return {
            "beat_rate": round(beats / len(quarterly) * 100, 1),
            "quarters": earnings_list,
        }
    except Exception as exc:
        return {"error": str(exc)}


# ── Finviz scraper ────────────────────────────────────────────────────────────

def _scrape_finviz(ticker: str) -> dict:
    url = f"https://finviz.com/quote.ashx?t={ticker.upper()}&p=d"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=12)
        if resp.status_code != 200:
            return {"error": f"HTTP {resp.status_code}"}
        soup = BeautifulSoup(resp.text, "lxml")

        # The snapshot table on Finviz
        table = soup.find("table", class_="snapshot-table2")
        if not table:
            # try alternate class name
            table = soup.find("table", {"class": lambda c: c and "snapshot" in c})
        if not table:
            return {"error": "Snapshot table not found"}

        cells = table.find_all("td")
        data = {}
        for i in range(0, len(cells) - 1, 2):
            key = cells[i].get_text(strip=True)
            val = cells[i + 1].get_text(strip=True)
            data[key] = val

        def parse_float(s):
            if not s or s in ("-", "N/A"):
                return None
            s = s.replace("%", "").replace("B", "e9").replace("M", "e6").replace("K", "e3").replace(",", "")
            try:
                return float(s)
            except ValueError:
                return None

        # analyst consensus from Finviz recos
        recos_raw = data.get("Recom", "")
        # Recom is a number 1.0 (strong buy) to 5.0 (strong sell)
        recom_num = parse_float(recos_raw)
        if recom_num is not None:
            if recom_num <= 1.5:
                consensus = "STRONG BUY"
            elif recom_num <= 2.5:
                consensus = "BUY"
            elif recom_num <= 3.5:
                consensus = "HOLD"
            elif recom_num <= 4.5:
                consensus = "SELL"
            else:
                consensus = "STRONG SELL"
        else:
            consensus = None

        short_float_raw = data.get("Short Float", data.get("Short Float / Ratio", ""))
        short_float = parse_float(short_float_raw.split("/")[0] if "/" in short_float_raw else short_float_raw)

        insider_own = parse_float(data.get("Insider Own", ""))
        insider_trans = data.get("Insider Trans", "")

        target_price = parse_float(data.get("Target Price", ""))
        price_raw = parse_float(data.get("Price", ""))
        upside = _pct(target_price, price_raw) if target_price and price_raw else None

        return {
            "analyst_consensus": consensus,
            "recom_score": recom_num,
            "short_float": short_float,
            "insider_ownership": insider_own,
            "insider_transactions_pct": parse_float(insider_trans) if insider_trans else None,
            "target_price": target_price,
            "upside_to_target": upside,
            "avg_volume": parse_float(data.get("Avg Volume", "")),
            "rel_volume": parse_float(data.get("Rel Volume", "")),
            "earnings_date": data.get("Earnings", ""),
        }
    except Exception as exc:
        return {"error": str(exc)}


# ── Risk Score ────────────────────────────────────────────────────────────────

def _compute_risk_score(valuation: dict, health: dict, technicals: dict, misc: dict) -> dict:
    """
    Composite 0–100 risk score. Higher = more risky.
    Components (each 0–20):
      1. Valuation excess (P/E, EV/EBITDA)
      2. Leverage (D/E ratio)
      3. Momentum weakness (RSI, MA crossover)
      4. Short interest
      5. Earnings volatility / beta
    """
    score = 0
    breakdown = {}

    # 1. Valuation (0–20)
    pe = valuation.get("pe") or 0
    ev_ebitda = valuation.get("ev_ebitda") or 0
    val_score = 0
    if pe > 60:
        val_score += 12
    elif pe > 40:
        val_score += 8
    elif pe > 25:
        val_score += 4
    if ev_ebitda > 40:
        val_score += 8
    elif ev_ebitda > 25:
        val_score += 5
    elif ev_ebitda > 15:
        val_score += 2
    val_score = min(val_score, 20)
    breakdown["valuation"] = val_score
    score += val_score

    # 2. Leverage (0–20)
    de = health.get("debt_to_equity") or 0
    lev_score = 0
    if de > 3:
        lev_score = 20
    elif de > 2:
        lev_score = 14
    elif de > 1:
        lev_score = 8
    elif de > 0.5:
        lev_score = 4
    cr = health.get("current_ratio") or 99
    if cr < 0.8:
        lev_score = min(lev_score + 8, 20)
    elif cr < 1.2:
        lev_score = min(lev_score + 4, 20)
    breakdown["leverage"] = lev_score
    score += lev_score

    # 3. Momentum (0–20)
    rsi = technicals.get("rsi") or 50
    vs_ma50 = technicals.get("price_vs_ma50_pct") or 0
    vs_ma200 = technicals.get("price_vs_ma200_pct") or 0
    mom_score = 0
    if rsi < 30:
        mom_score += 10  # oversold = potential weakness
    elif rsi > 80:
        mom_score += 6   # overbought = overextension risk
    if vs_ma200 < -10:
        mom_score += 10
    elif vs_ma200 < -5:
        mom_score += 5
    mom_score = min(mom_score, 20)
    breakdown["momentum"] = mom_score
    score += mom_score

    # 4. Short interest (0–20)
    short = misc.get("short_float") or 0
    short_score = 0
    if short > 20:
        short_score = 20
    elif short > 12:
        short_score = 14
    elif short > 7:
        short_score = 8
    elif short > 3:
        short_score = 4
    breakdown["short_interest"] = short_score
    score += short_score

    # 5. Beta / earnings volatility (0–20)
    beta = misc.get("beta") or 1
    beta_score = 0
    if beta > 2.5:
        beta_score = 20
    elif beta > 1.8:
        beta_score = 14
    elif beta > 1.3:
        beta_score = 8
    elif beta > 1.0:
        beta_score = 4
    elif beta < 0:
        beta_score = 10
    breakdown["beta"] = beta_score
    score += beta_score

    score = max(0, min(100, score))

    if score <= 33:
        color = "green"
        label = "Low Risk"
    elif score <= 66:
        color = "yellow"
        label = "Medium Risk"
    else:
        color = "red"
        label = "High Risk"

    return {"score": score, "color": color, "label": label, "breakdown": breakdown}


# ── Investment thesis ─────────────────────────────────────────────────────────

def _generate_thesis(ticker: str, info: dict, valuation: dict, growth: dict, health: dict, technicals: dict, risk: dict) -> str:
    name = info.get("name", ticker)
    sector = info.get("sector", "")
    parts = []

    # Valuation sentence
    pe = valuation.get("pe")
    fwd_pe = valuation.get("forward_pe")
    if pe and fwd_pe:
        if fwd_pe < pe * 0.85:
            parts.append(f"{name} trades at {pe:.1f}x trailing P/E with forward P/E of {fwd_pe:.1f}x, suggesting expected earnings expansion.")
        elif pe > 40:
            parts.append(f"{name} carries a premium valuation at {pe:.1f}x trailing P/E, requiring strong growth execution to justify current prices.")
        else:
            parts.append(f"{name} trades at a moderate {pe:.1f}x trailing P/E, leaving room for multiple expansion if earnings accelerate.")
    elif pe:
        parts.append(f"{name} is valued at {pe:.1f}x trailing earnings" + (" in the " + sector + " sector" if sector else "") + ".")

    # Growth sentence
    rev_g = growth.get("revenue_growth_yoy")
    eps_g = growth.get("eps_growth_yoy")
    if rev_g is not None and eps_g is not None:
        if rev_g > 15 and eps_g > 15:
            parts.append(f"The company demonstrates strong momentum with {rev_g:.1f}% YoY revenue growth and {eps_g:.1f}% EPS growth.")
        elif rev_g > 0 and eps_g < 0:
            parts.append(f"Revenue grew {rev_g:.1f}% YoY but EPS contracted {abs(eps_g):.1f}%, signaling margin pressure worth monitoring.")
        elif rev_g < 0:
            parts.append(f"Revenue declined {abs(rev_g):.1f}% YoY, raising questions about near-term demand trends.")
        else:
            parts.append(f"Revenue growth of {rev_g:.1f}% YoY with {eps_g:.1f}% EPS growth reflects steady but unspectacular execution.")
    elif rev_g is not None:
        if rev_g > 10:
            parts.append(f"Revenue is growing at a solid {rev_g:.1f}% annually.")
        elif rev_g < 0:
            parts.append(f"Revenue declined {abs(rev_g):.1f}% YoY, which warrants caution.")

    # Risk sentence
    risk_score = risk.get("score", 50)
    de = health.get("debt_to_equity")
    if risk_score >= 67:
        parts.append(f"The composite risk score of {risk_score}/100 (High) reflects" +
                     (f" elevated leverage ({de:.1f}x D/E)" if de and de > 1 else " technical weakness and valuation concerns") +
                     ", warranting close position sizing discipline.")
    elif risk_score <= 33:
        parts.append(f"A risk score of {risk_score}/100 (Low) indicates solid fundamentals and controlled downside, making it suitable for core portfolio allocation.")
    else:
        parts.append(f"With a medium risk score of {risk_score}/100, the stock offers a balanced risk/reward proposition for investors with moderate conviction.")

    if not parts:
        parts.append(f"{name} requires further analysis as key financial data is limited.")

    return " ".join(parts[:3])


# ── Main analysis entry point ─────────────────────────────────────────────────

def analyze_ticker(ticker: str, csv_df: pd.DataFrame = None) -> dict:
    ticker = ticker.upper().strip()
    result = {
        "ticker": ticker,
        "timestamp": datetime.utcnow().isoformat(),
        "error": None,
    }

    # 1. yfinance
    yf_data = _fetch_yfinance(ticker)
    if "error" in yf_data and len(yf_data) == 1:
        result["error"] = f"yfinance error: {yf_data['error']}"
        return result

    info = yf_data.get("info", {})
    valuation = yf_data.get("valuation", {})
    growth = yf_data.get("growth", {})
    health = yf_data.get("health", {})
    misc = yf_data.get("misc", {})

    # 2. Technicals from price history
    hist = yf_data.get("history_2y")
    if csv_df is not None and not csv_df.empty:
        # merge CSV override
        try:
            csv_df.index = pd.to_datetime(csv_df.index)
            hist = csv_df
        except Exception:
            pass

    technicals = _compute_technicals(hist) if hist is not None and not hist.empty else {}

    # 3. Alpha Vantage
    av_sentiment = _fetch_av_news_sentiment(ticker)
    av_earnings = _fetch_av_earnings(ticker)

    # 4. Finviz
    finviz = _scrape_finviz(ticker)
    # Merge finviz consensus / short float into misc if yfinance didn't have them
    if not finviz.get("error"):
        if not misc.get("short_float") and finviz.get("short_float"):
            misc["short_float"] = finviz["short_float"]
        if not misc.get("analyst_consensus") and finviz.get("analyst_consensus"):
            misc["analyst_consensus"] = finviz["analyst_consensus"]

    # 5. Risk score
    risk = _compute_risk_score(valuation, health, technicals, misc)

    # 6. Investment thesis
    thesis = _generate_thesis(ticker, info, valuation, growth, health, technicals, risk)

    result.update({
        "info": info,
        "valuation": valuation,
        "growth": growth,
        "health": health,
        "technicals": {k: v for k, v in technicals.items() if not isinstance(v, (list, dict))},
        "charts": {
            "candle": technicals.get("candle_data"),
            "ma50_series": technicals.get("ma50_series"),
            "ma200_series": technicals.get("ma200_series"),
            "rsi_series": technicals.get("rsi_series"),
            "macd_series": technicals.get("macd_series"),
            "signal_series": technicals.get("signal_series"),
            "hist_series": technicals.get("hist_series"),
            "bb_upper": technicals.get("bb_upper_series"),
            "bb_mid": technicals.get("bb_mid_series"),
            "bb_lower": technicals.get("bb_lower_series"),
            "fcf_trend": growth.get("fcf_trend", []),
            "rev_chart": growth.get("rev_chart", []),
            "earnings": av_earnings.get("quarters", []),
        },
        "sentiment": av_sentiment,
        "earnings": av_earnings,
        "finviz": finviz if not finviz.get("error") else {},
        "misc": misc,
        "risk": risk,
        "thesis": thesis,
    })
    return result


def analyze_multiple(tickers: list[str], csv_df: pd.DataFrame = None) -> list[dict]:
    results = []
    for t in tickers:
        results.append(analyze_ticker(t.strip(), csv_df))
        time.sleep(0.3)  # light rate-limit guard
    return results
