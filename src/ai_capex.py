"""AI 資本支出報酬監控：資本投入是否能被終端需求與自由現金流支撐。

量化部分（自動，SEC 財報經 yfinance）：
  ② 資本回收：大型雲端業者 CapEx / OCF / FCF / 折舊 / 負債
  ⑤ 總體經濟：FRED（BLS 生產力、勞動份額、實質薪資、就業；BEA 實質消費）
  反向 DCF：目前企業價值隱含的未來 10 年 FCF 年成長率
研究部分（Hermes + web，盡力而為，缺口必須明確標示）：
  ① 終端需求  ③ 算力供需  ④ 單位經濟
"""
import io
import json
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests
import yfinance as yf

from src.qualitative import _build_hermes_command, _decode_json

HYPERSCALERS = ["MSFT", "GOOGL", "AMZN", "META", "ORCL"]
COMPUTE_PROVIDERS = ["CRWV"]
SUPPLIERS = ["NVDA"]

# AI 分層：依「營收是否依賴 AI 資本支出」分類，而非「有沒有用 AI」
#   A 賣鏟子：營收來自別人的 AI CapEx（晶片、記憶體、網通、伺服器、資料中心電力/機電）
#   B 出錢蓋：自己承擔 AI CapEx 的雲端業者
#   C AI 應用：營收不依賴 CapEx，但估值含 AI 溢價（AI 情緒退燒時被一起殺估值）
# A+B 才是資本支出報酬風險的直接曝險；C 另計。VOO 等指數的間接曝險不計。
_TIER_A = {
    "NVDA", "AMD", "AVGO", "MU", "SNDK", "WDC", "STX", "LITE", "MRVL", "TER", "AMAT", "LRCX",
    "KLAC", "DELL", "HPE", "SMCI", "ANET", "TSM", "COHR", "CRDO", "CIEN", "GLW", "INTC", "VRT",
    "FLEX", "JBL", "CLS", "NRG", "VST", "CEG", "TLN", "FIX", "EME", "GNRC", "PWR", "ETN",
}
_TIER_B = {"MSFT", "GOOG", "GOOGL", "AMZN", "META", "ORCL", "CRWV"}
_TIER_C = {"APP", "PLTR", "NOW", "CRM", "ADBE", "SNOW", "DDOG", "RDDT"}
AI_TIERS = {**{s: "A" for s in _TIER_A}, **{s: "B" for s in _TIER_B}, **{s: "C" for s in _TIER_C}}
AI_CAPEX_TIERS = {"A", "B"}
AI_CAPEX_EXPOSURE_CAP = 40.0   # A+B 曝險超過此比例 → 價值池暫停推薦 A/B 標的
AI_VALUE_MAX_PICKS = 2         # 平時價值池候選中 A/B 層最多幾檔

DISCOUNT_RATE = 0.09     # 反向 DCF 折現率（假設，非市場觀測值）
TERMINAL_GROWTH = 0.03
DCF_YEARS = 10

FRED_SERIES = {
    "OPHNFB": "非農勞動生產力（BLS）",
    "PRS85006173": "非農部門勞動所得份額（BLS）",
    "LES1252881600Q": "實質週薪中位數（BLS，1982-84 美元）",
    "PCEC96": "實質個人消費支出（BEA）",
    "PAYEMS": "非農就業人數（BLS）",
    "UNRATE": "失業率（BLS）",
}

_ROWS = {
    "capex": "Capital Expenditure",
    "ocf": "Operating Cash Flow",
    "fcf": "Free Cash Flow",
    "da": "Depreciation And Amortization",
}


def _contiguous(dates):
    """季度日期（新→舊）是否每期相隔約一季；缺季時 yfinance 常把兩季合併成一筆。"""
    return all(70 <= (a - b).days <= 110 for a, b in zip(dates, dates[1:]))


def fetch_company_quarters(symbol):
    """最近 5 季現金流 + 營收 + 負債；季度不連續時標示 data_gap，不納入計算。"""
    t = yf.Ticker(symbol)
    cf, inc, bs = t.quarterly_cashflow, t.quarterly_income_stmt, t.quarterly_balance_sheet
    cols = [c for c in cf.columns if pd.notna(cf.loc[_ROWS["capex"], c])][:5] if _ROWS["capex"] in cf.index else []
    quarters = []
    for c in cols:
        q = {"date": c.date().isoformat()}
        for key, row in _ROWS.items():
            v = cf.loc[row, c] if row in cf.index else None
            q[key] = None if v is None or pd.isna(v) else float(v)
        rev = inc.loc["Total Revenue", c] if "Total Revenue" in inc.index and c in inc.columns else None
        q["revenue"] = None if rev is None or pd.isna(rev) else float(rev)
        debt = bs.loc["Total Debt", c] if "Total Debt" in bs.index and c in bs.columns else None
        q["debt"] = None if debt is None or pd.isna(debt) else float(debt)
        if q["capex"] is not None:
            q["capex"] = abs(q["capex"])
        quarters.append(q)
    gap = len(quarters) < 5 or not _contiguous([c.date() for c in cols])
    info = t.info
    annual = t.cashflow
    annual_fcf = (
        [float(v) for v in annual.loc["Free Cash Flow"].tolist() if pd.notna(v)]
        if "Free Cash Flow" in annual.index else []
    )
    return {
        "symbol": symbol,
        "quarters": quarters,
        "data_gap": gap,
        "market_cap": info.get("marketCap"),
        "total_debt": info.get("totalDebt"),
        "total_cash": info.get("totalCash"),
        "annual_fcf": annual_fcf,  # 新→舊
    }


def _yoy(new, old):
    if new is None or old in (None, 0):
        return None
    return (new / old - 1) * 100


def reverse_dcf(enterprise_value, fcf_ttm, r=DISCOUNT_RATE, tg=TERMINAL_GROWTH, years=DCF_YEARS):
    """反推讓 DCF 現值 = 企業價值的未來 N 年 FCF 年成長率（%）；FCF ≤ 0 時無解。"""
    if not enterprise_value or not fcf_ttm or fcf_ttm <= 0:
        return None

    def value(g):
        pv, cf = 0.0, fcf_ttm
        for t in range(1, years + 1):
            cf *= 1 + g
            pv += cf / (1 + r) ** t
        return pv + cf * (1 + tg) / (r - tg) / (1 + r) ** years

    lo, hi = -0.5, 1.5
    if value(hi) < enterprise_value:
        return hi * 100
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if value(mid) < enterprise_value else (lo, mid)
    return (lo + hi) / 2 * 100


def company_metrics(raw):
    """最新一季 YoY（需要 5 季連續資料）、TTM FCF、反向 DCF 隱含成長 vs 歷史 FCF CAGR。"""
    q = raw["quarters"]
    m = {"symbol": raw["symbol"], "data_gap": raw["data_gap"], "latest_quarter": q[0]["date"] if q else None}
    if raw["data_gap"]:
        return m
    latest, year_ago = q[0], q[4]
    for key in ("capex", "ocf", "fcf", "da", "revenue"):
        m[f"{key}_q"] = latest[key]
        m[f"{key}_yoy"] = _yoy(latest[key], year_ago[key])
    m["debt"] = latest["debt"]
    m["debt_yoy"] = _yoy(latest["debt"], year_ago["debt"])
    m["capex_to_ocf"] = latest["capex"] / latest["ocf"] if latest["ocf"] else None
    ttm = [x["fcf"] for x in q[:4]]
    m["fcf_ttm"] = sum(ttm) if all(v is not None for v in ttm) else None
    ev = None
    if raw["market_cap"]:
        ev = raw["market_cap"] + (raw["total_debt"] or 0) - (raw["total_cash"] or 0)
    m["enterprise_value"] = ev
    m["implied_fcf_growth"] = reverse_dcf(ev, m["fcf_ttm"])
    fcfs = raw["annual_fcf"]
    if len(fcfs) >= 4 and fcfs[0] > 0 and fcfs[3] > 0:
        m["hist_fcf_cagr_3y"] = ((fcfs[0] / fcfs[3]) ** (1 / 3) - 1) * 100
    else:
        m["hist_fcf_cagr_3y"] = None
    return m


def aggregate(metrics):
    """大型雲端業者合計（只計連續資料完整者）。"""
    ok = [m for m in metrics if not m["data_gap"] and m["symbol"] in HYPERSCALERS]
    out = {"included": [m["symbol"] for m in ok],
           "excluded": [m["symbol"] for m in metrics if m["data_gap"] and m["symbol"] in HYPERSCALERS]}
    for key in ("capex", "ocf", "fcf", "da", "revenue"):
        now = sum(m[f"{key}_q"] for m in ok)
        # 由 YoY 回推去年同季，避免另存一份
        prev = sum(m[f"{key}_q"] / (1 + m[f"{key}_yoy"] / 100) for m in ok if m[f"{key}_yoy"] is not None)
        out[f"{key}_q"] = now
        out[f"{key}_yoy"] = _yoy(now, prev)
    return out


def fetch_macro():
    out = {}
    for sid, label in FRED_SERIES.items():
        try:
            text = requests.get(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}", timeout=20).text
            df = pd.read_csv(io.StringIO(text)).dropna()
            df.columns = ["date", "value"]
            df = df[pd.to_numeric(df["value"], errors="coerce").notna()]
            df["value"] = df["value"].astype(float)
            df["date"] = pd.to_datetime(df["date"])
            latest = df.iloc[-1]
            year_ago = df[df["date"] <= latest["date"] - pd.DateOffset(years=1)].iloc[-1]
            change = latest["value"] - year_ago["value"] if sid == "UNRATE" else (latest["value"] / year_ago["value"] - 1) * 100
            out[sid] = {"label": label, "date": latest["date"].date().isoformat(),
                        "value": latest["value"], "yoy": change, "yoy_unit": "pp" if sid == "UNRATE" else "%"}
        except Exception as exc:
            out[sid] = {"label": label, "error": str(exc)[:80]}
    return out


def pick_value_candidates(ranked, slots, max_ai_picks):
    """依上檔排序取價值候選，A/B 層 AI 標的最多 max_ai_picks 檔，其餘由非 AI 遞補。"""
    picked, ai_left = [], max_ai_picks
    for cand in ranked:
        tier = AI_TIERS.get(cand["symbol"])
        if tier in AI_CAPEX_TIERS:
            if ai_left <= 0:
                continue
            ai_left -= 1
        picked.append({**cand, "ai_tier": tier})
        if len(picked) >= slots:
            break
    return picked


def portfolio_exposure(portfolio, prices):
    rows, total = [], portfolio.get("cash", 0)
    holdings = {**{s: p["shares"] for s, p in portfolio.get("positions", {}).items()},
                **{s: p["shares"] for s, p in portfolio.get("value_positions", {}).items()}}
    for sym, shares in holdings.items():
        value = shares * prices.get(sym, 0)
        total += value
        rows.append({"symbol": sym, "value": value, "tier": AI_TIERS.get(sym)})
    capex_value = sum(r["value"] for r in rows if r["tier"] in AI_CAPEX_TIERS)
    app_value = sum(r["value"] for r in rows if r["tier"] == "C")
    for r in rows:
        r["weight"] = r["value"] / total * 100 if total else 0
    return {"total": total,
            "capex_value": capex_value, "capex_weight": capex_value / total * 100 if total else 0,
            "app_value": app_value, "app_weight": app_value / total * 100 if total else 0,
            "holdings": sorted(rows, key=lambda r: -r["value"])}


# ── 研究部分 ─────────────────────────────────────────────

_RESEARCH_DOMAINS = {
    "demand": (
        "① 終端需求",
        "Microsoft、Alphabet、Amazon 最新季度財報與法說會中揭露的 AI 營收、AI run-rate、雲端成長率、"
        "RPO/backlog；Menlo Ventures 等企業 AI 支出研究的企業採用率與支出。"
        "盡可能區分『獨立終端客戶付費』與『產業內部交易』（例如雲端業者投資 AI Labs 後回流的雲端支出、"
        "供應商融資或循環採購）。",
    ),
    "compute": (
        "③ 算力供需",
        "Silicon Data 等 GPU 租賃價格指數（H100/H200/B200 每小時租金）近期與前一季比較；"
        "CoreWeave 與大型雲端業者揭露的產能、使用率、backlog、資本支出指引；是否出現供給過剩或租金下滑。"
        "另輸出 gpu_price_change_qoq_pct（H100 類租金季變動%，無可靠來源則為 null）。",
    ),
    "unit_economics": (
        "④ 單位經濟",
        "Artificial Analysis 等平台的模型 API 價格、推論效率、單位任務成本趨勢；"
        "OpenAI、Anthropic 等 AI Labs 可取得的營收、虧損、毛利與推論成本資訊。"
        "無法取得的實際毛利與推論成本必須列入 gaps，不可用推估值當作財報事實。",
    ),
}

_KINDS = {"reported", "estimate"}
_CONFIDENCE = {"high", "medium", "low"}
_TRENDS = {"improving", "stable", "deteriorating", "unknown"}


def _research_prompt(title, scope, date):
    return f"""
你是嚴謹的產業財務研究員，研究日期 {date}。主題：AI 產業資本支出能否被真實需求與現金流支撐 — {title}。
研究範圍：{scope}

使用 web 工具查最新資料。規則：
- 每個 data_point 必須含 metric, value, period, source(URL), published_at, source_type, kind, confidence, note。
- kind 只能是 reported（公司財報/官方揭露/指數原始數據）或 estimate（研究機構、媒體或你的推估）。
- confidence 只能是 high、medium、low；estimate 必須在 note 寫明估算方法。
- 找不到的資料放進 gaps（說明缺什麼、為什麼缺），不可捏造數字。
- trend 只能是 improving、stable、deteriorating、unknown（相對前一季，對『資本投入能否獲得回報』而言）。
- summary 2-4 句繁體中文，重點是對投資報酬假設的意涵，不是 AI 營收能多大。

嚴格只輸出 JSON：
{{"domain_title":"{title}","data_points":[...],"gaps":[...],"trend":"...","summary":"...","gpu_price_change_qoq_pct":null}}
"""


def _validate_research(data):
    if not isinstance(data, dict) or data.get("trend") not in _TRENDS:
        return "trend 缺失或不合法"
    for dp in data.get("data_points", []):
        if dp.get("kind") not in _KINDS or dp.get("confidence") not in _CONFIDENCE:
            return f"data_point kind/confidence 不合法：{dp.get('metric')}"
        if not str(dp.get("source", "")).strip() or not str(dp.get("published_at", "")).strip():
            return f"data_point 缺少 source/published_at：{dp.get('metric')}"
    if not isinstance(data.get("gaps", []), list):
        return "gaps 必須是 list"
    return None


def _research_one(key, date, attempts=2):
    """LLM 偶爾輸出格式錯誤的 JSON；失敗重試一次。"""
    for _ in range(attempts):
        key, data = _research_attempt(key, date)
        if "error" not in data:
            break
    return key, data


def _research_attempt(key, date):
    import subprocess
    title, scope = _RESEARCH_DOMAINS[key]
    try:
        result = subprocess.run(_build_hermes_command(_research_prompt(title, scope, date)),
                                text=True, capture_output=True, timeout=900)
    except Exception as exc:
        return key, {"error": f"Hermes 執行失敗：{str(exc)[:100]}"}
    if result.returncode != 0:
        return key, {"error": f"Hermes 失敗：{result.stderr[-150:]}"}
    data, err = _decode_json(result.stdout)
    err = err or _validate_research(data)
    return key, ({"error": err} if err else data)


def run_research(date, domains=None):
    """各研究面向平行呼叫 Hermes；失敗的面向回傳 error（報告中標示為資訊缺口，不中斷）。"""
    domains = domains or list(_RESEARCH_DOMAINS)
    with ThreadPoolExecutor(len(domains)) as pool:
        return dict(pool.map(lambda k: _research_one(k, date), domains))


# ── 警示規則 ─────────────────────────────────────────────

def evaluate_signals(agg, metrics, research, previous=None):
    """回傳 (flags, level)。flags 為觸發的警示；2 項以上 → 🔴 重新評估 AI 資產比重。"""
    flags = []
    capex_g, ocf_g = agg.get("capex_yoy"), agg.get("ocf_yoy")
    if capex_g is not None and ocf_g is not None and capex_g > ocf_g:
        prev_hit = bool(previous and previous.get("capex_outpaces_ocf"))
        flags.append({
            "rule": "capex_outpaces_ocf",
            "text": f"CapEx 年增 {capex_g:+.0f}% > OCF 年增 {ocf_g:+.0f}%"
                    + ("（連續兩季）" if prev_hit else "（首季；需下季確認是否連續）"),
            "confirmed": prev_hit,
        })
    if agg.get("fcf_yoy") is not None and agg["fcf_yoy"] < 0:
        flags.append({"rule": "fcf_declining", "text": f"合計 FCF 年增 {agg['fcf_yoy']:+.0f}%（轉負）", "confirmed": True})
    if agg.get("da_yoy") is not None and agg.get("revenue_yoy") is not None and agg["da_yoy"] > agg["revenue_yoy"]:
        flags.append({"rule": "depreciation_outpaces_revenue",
                      "text": f"折舊年增 {agg['da_yoy']:+.0f}% > 營收年增 {agg['revenue_yoy']:+.0f}%", "confirmed": True})
    gpu = (research.get("compute") or {}).get("gpu_price_change_qoq_pct")
    if isinstance(gpu, (int, float)) and gpu <= -15:
        flags.append({"rule": "gpu_price_drop", "text": f"GPU 租金季變動 {gpu:+.0f}%", "confirmed": True})
    stretched = [
        m["symbol"] for m in metrics
        if m.get("implied_fcf_growth") is not None and m.get("hist_fcf_cagr_3y") is not None
        and m["hist_fcf_cagr_3y"] > 0 and m["implied_fcf_growth"] > 1.5 * m["hist_fcf_cagr_3y"]
    ]
    if stretched:
        flags.append({"rule": "valuation_stretched",
                      "text": f"隱含 FCF 成長 > 1.5× 歷史 3 年 CAGR：{', '.join(stretched)}", "confirmed": True})
    worsening = [research[k]["domain_title"] for k in ("demand", "unit_economics")
                 if isinstance(research.get(k), dict) and research[k].get("trend") == "deteriorating"]
    if worsening:
        flags.append({"rule": "research_deteriorating", "text": f"研究面向轉差：{', '.join(worsening)}", "confirmed": True})

    n = sum(f["confirmed"] for f in flags)  # 首季 CapEx>OCF 只提示，連續兩季才計入
    level = "🔴 重新評估 AI 資產比重" if n >= 2 else "🟡 留意" if n == 1 else "🟢 假設未改變"
    return flags, level
