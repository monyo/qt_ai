"""AI 資本支出報酬監控報告

使用方式:
    python ai_capex_main.py              # 季度完整報告（量化 + 三面向研究），寄 Email
    python ai_capex_main.py --gpu-only   # 月度：只追蹤算力供需（GPU 租金）
    python ai_capex_main.py --no-research --no-email   # 只看量化部分

輸出:
    data/ai_capex_YYYYMMDD.json     本次完整資料
    data/ai_capex_history.json      各季警示狀態（判斷「連續兩季」用）
"""
import argparse
import html
import json
import os
from datetime import date

import yfinance as yf

from src.ai_capex import (
    COMPUTE_PROVIDERS, DISCOUNT_RATE, HYPERSCALERS, SUPPLIERS, TERMINAL_GROWTH,
    aggregate, company_metrics, evaluate_signals, fetch_company_quarters, fetch_macro,
    portfolio_exposure, run_research,
)
from src.notifier import GmailNotifier

HISTORY_PATH = "data/ai_capex_history.json"
_CONF = {"high": "高", "medium": "中", "low": "低"}
_TREND = {"improving": "改善", "stable": "持平", "deteriorating": "轉差", "unknown": "不明"}
_TIER_LABEL = {"A": "A 賣鏟子", "B": "B 出錢蓋", "C": "C AI 應用"}


def _b(v):
    return "—" if v is None else f"${v / 1e9:,.1f}B"


def _p(v):
    return "—" if v is None else f"{v:+.0f}%"


def _format_research(research):
    lines = []
    for key, data in research.items():
        if "error" in data:
            lines.append(f"\n【{key}】⚠ 研究失敗，整個面向視為資訊缺口：{data['error']}")
            continue
        lines.append(f"\n【{data.get('domain_title', key)}】趨勢：{_TREND.get(data['trend'], data['trend'])}")
        lines.append(f"  {data.get('summary', '')}")
        for dp in data.get("data_points", []):
            tag = "財報/官方" if dp["kind"] == "reported" else "估算"
            lines.append(f"  • {dp.get('metric')}：{dp.get('value')}（{dp.get('period', '')}）"
                         f" [{tag}｜可信度{_CONF[dp['confidence']]}]")
            lines.append(f"      來源：{dp.get('source')}（{dp.get('published_at')}）")
            if dp["kind"] == "estimate" and dp.get("note"):
                lines.append(f"      估算方法：{dp['note']}")
        if data.get("gaps"):
            lines.append("  ❓ 資訊缺口：")
            lines.extend(f"     - {g if isinstance(g, str) else json.dumps(g, ensure_ascii=False)}" for g in data["gaps"])
    return lines


def build_report(result):
    L = [f"=== AI 資本支出報酬監控 {result['date']} ===", ""]
    if result.get("level"):
        L.append(f"結論：{result['level']}")
        for f in result["flags"]:
            L.append(f"  {'⚠' if f['confirmed'] else '·'} {f['text']}")
        if not result["flags"]:
            L.append("  （無警示觸發）")
        L.append("")

    exp = result.get("exposure")
    if exp:
        L.append(f"--- 投組 AI 資本支出曝險（A+B）：{exp['capex_weight']:.0f}%"
                 f"（${exp['capex_value']:,.0f} / ${exp['total']:,.0f}）  AI 應用（C）：{exp['app_weight']:.0f}% ---")
        for h in exp["holdings"]:
            L.append(f"  {h['symbol']:<6} {h['weight']:5.1f}%  {_TIER_LABEL.get(h['tier'], '')}")
        L.append("  A 賣鏟子（營收來自 AI CapEx）／B 出錢蓋（自擔 CapEx）／C AI 應用（估值含 AI 溢價）")
        L.append("  （VOO 等指數內含的大型科技股屬間接曝險，未計入）")
        L.append("")

    agg = result.get("aggregate")
    if agg:
        L.append(f"--- ② 資本回收：大型雲端業者合計（最新一季 vs 去年同季）---")
        L.append(f"  納入：{', '.join(agg['included'])}"
                 + (f"   排除（季度資料不連續）：{', '.join(agg['excluded'])}" if agg["excluded"] else ""))
        for key, label in (("capex", "CapEx"), ("ocf", "營運現金流"), ("fcf", "自由現金流"),
                           ("da", "折舊攤銷"), ("revenue", "營收")):
            L.append(f"  {label:<8} {_b(agg[f'{key}_q']):>10}  年增 {_p(agg[f'{key}_yoy'])}")
        L.append("")
        L.append(f"  {'標的':<6}{'季度':>11}{'CapEx':>10}{'年增':>7}{'OCF年增':>8}{'CapEx/OCF':>10}"
                 f"{'FCF TTM':>10}{'負債年增':>8}")
        for m in result["metrics"]:
            if m["data_gap"]:
                L.append(f"  {m['symbol']:<6}{m['latest_quarter'] or '':>11}  ⚠ 季度資料不連續（資訊缺口，不納入）")
                continue
            ratio = f"{m['capex_to_ocf']:.0%}" if m["capex_to_ocf"] else "—"
            L.append(f"  {m['symbol']:<6}{m['latest_quarter']:>11}{_b(m['capex_q']):>10}{_p(m['capex_yoy']):>7}"
                     f"{_p(m['ocf_yoy']):>8}{ratio:>10}{_b(m['fcf_ttm']):>10}{_p(m['debt_yoy']):>8}")
        L.append("")
        L.append(f"--- 股價已反映多少成長（反向 DCF：折現率 {DISCOUNT_RATE:.0%}、永續成長 {TERMINAL_GROWTH:.0%}、10 年）---")
        L.append(f"  {'標的':<6}{'企業價值':>10}{'FCF TTM':>10}{'隱含FCF年成長':>14}{'歷史3年CAGR':>12}")
        for m in result["metrics"]:
            if m["data_gap"]:
                continue
            implied = "FCF≤0 無解" if m["implied_fcf_growth"] is None else f"{m['implied_fcf_growth']:+.1f}%"
            hist = "—" if m["hist_fcf_cagr_3y"] is None else f"{m['hist_fcf_cagr_3y']:+.1f}%"
            L.append(f"  {m['symbol']:<6}{_b(m['enterprise_value']):>10}{_b(m['fcf_ttm']):>10}{implied:>14}{hist:>12}")
        L.append("  解讀：隱含成長 = 市場要求未來 10 年 FCF 每年成長多少，目前價格才合理。")
        L.append("        遠高於歷史 → 價格已預支成長；FCF≤0 → 價格完全建立在未來現金流轉正。")
        L.append("")

    macro = result.get("macro")
    if macro:
        L.append("--- ⑤ 總體經濟（FRED）---")
        for sid, v in macro.items():
            if "error" in v:
                L.append(f"  {v['label']}：⚠ 取得失敗")
            else:
                L.append(f"  {v['label']}：{v['value']:,.1f}（{v['date']}，年增 {v['yoy']:+.1f}{v['yoy_unit']}）")
        L.append("  關注：生產力上升但勞動份額/實質薪資下降 → 生產力紅利未轉為消費需求")
        L.append("")

    if result.get("research"):
        L.append("--- ① 終端需求 / ③ 算力供需 / ④ 單位經濟（研究，盡力而為）---")
        L.extend(_format_research(result["research"]))
    return "\n".join(L)


def main():
    parser = argparse.ArgumentParser(description="AI 資本支出報酬監控")
    parser.add_argument("--gpu-only", action="store_true", help="月度：只研究算力供需")
    parser.add_argument("--no-research", action="store_true", help="跳過 Hermes 研究")
    parser.add_argument("--no-email", action="store_true")
    args = parser.parse_args()

    today = date.today().isoformat()
    result = {"date": today}

    if args.gpu_only:
        result["research"] = run_research(today, ["compute"])
    else:
        print("正在取得大型雲端業者季度財報...")
        raws = [fetch_company_quarters(s) for s in HYPERSCALERS + COMPUTE_PROVIDERS + SUPPLIERS]
        metrics = [company_metrics(r) for r in raws]
        agg = aggregate(metrics)
        print("正在取得 FRED 總體數據...")
        macro = fetch_macro()

        with open("data/portfolio.json", encoding="utf-8") as f:
            portfolio = json.load(f)
        symbols = list(portfolio.get("positions", {})) + list(portfolio.get("value_positions", {}))
        closes = yf.download(symbols, period="5d", progress=False, auto_adjust=True)["Close"].ffill().iloc[-1]
        exposure = portfolio_exposure(portfolio, {s: float(closes[s]) for s in symbols})

        research = {}
        if not args.no_research:
            print("正在研究終端需求 / 算力供需 / 單位經濟（Hermes 平行）...")
            research = run_research(today)

        history = {}
        if os.path.exists(HISTORY_PATH):
            with open(HISTORY_PATH, encoding="utf-8") as f:
                history = json.load(f)
        quarter = max((m["latest_quarter"] for m in metrics if m["symbol"] in agg["included"]), default=None)
        previous = next((history[q] for q in sorted(history, reverse=True) if q != quarter), None)
        flags, level = evaluate_signals(agg, metrics, research, previous)

        history[quarter] = {"date": today, "level": level, **{f["rule"]: True for f in flags},
                            **{k: agg[k] for k in agg if k.endswith("_yoy")}}
        with open(HISTORY_PATH, "w", encoding="utf-8") as f:
            json.dump(history, f, ensure_ascii=False, indent=2)
        result.update(metrics=metrics, aggregate=agg, macro=macro, exposure=exposure,
                      research=research, flags=flags, level=level)

    out_path = f"data/ai_capex_{today.replace('-', '')}{'_gpu' if args.gpu_only else ''}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2, default=str)
    report = build_report(result)
    print(report)
    print(f"\n已儲存：{out_path}")

    if not args.no_email:
        notifier = GmailNotifier()
        subject = f"[AI 資本支出監控] {today}" + (" GPU 月報" if args.gpu_only else f" {result.get('level', '')}")
        body = f"<pre style='font-family:Menlo,Consolas,monospace;font-size:13px'>{html.escape(report)}</pre>"
        if notifier.is_configured() and notifier._send_email(subject, report, body):
            print(f"Email 已發送至 {notifier.recipient}")


if __name__ == "__main__":
    main()
