# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Environment Setup

**Python 3.12 + conda 環境 `qt_env`**（首次或新機器時）

```bash
conda create -n qt_env python=3.12 -y
conda activate qt_env
pip install -r requirements.txt
```

每次執行前確認在 `qt_env` 中（`conda activate qt_env`）。

## Running the Application

```bash
# Install dependencies（已建立環境後）
pip install -r requirements.txt

# Set up API keys in .env file
GEMINI_API_KEY=<your_key>

# === 盤前建議系統（主要使用） ===
# 首次使用：互動建立投資組合
python premarket_main.py --init

# 盤前：產出 actions 建議 → data/actions_YYYYMMDD.json
python premarket_main.py

# 新增白名單標的
python premarket_main.py --watch PLTR COIN

# 測試用（不發 Email）
python premarket_main.py --no-email

# 盤後：確認執行了哪些 actions → 更新 portfolio.json
python confirm_main.py 2026-01-28

# === 舊工具（仍可用） ===
# 歷史壓力測試
python main.py

# 獨立掃描器
python scanner_main.py

# === 風控工具 ===
# 停損策略回測比較（單股）
python stop_loss_compare.py NVDA SHOP TSLA GOOG MU

# 投組層級回測（6 種策略 + SPY B&H，10Y S&P500 全市場）
python portfolio_backtest.py

# 追蹤停損門檻敏感度掃描（-10% 至 -40%）
python research/_trailing_sensitivity.py

# 板塊相對強弱獨立檢查
python -c "from src.sector_monitor import print_sector_report; print_sector_report()"
```

There is no test suite, linter, or CI/CD configured.

## Architecture

Quantitative stock scanning + position management system. Combines technical analysis (MA60+RSI) with LLM sentiment analysis.

### Daily workflow

```
盤前: premarket_main.py → actions_YYYYMMDD.json (建議)
盤後: confirm_main.py   → 標記已執行的 actions → 更新 portfolio.json
```

### Entry points

| File | Purpose |
|---|---|
| `premarket_main.py` | 盤前建議主入口。載入持倉 → 報價 → 風控 → 掃描候選 → AI 情緒 → 輸出 actions |
| `confirm_main.py` | 確認入口。讀取 actions 檔 → 逐筆確認/跳過 → 更新持倉 |
| `scanner_main.py` | 獨立掃描器（可被 premarket_main 呼叫） |
| `main.py` | 歷史壓力測試 |

### Core modules in `src/`

| Module | Role |
|---|---|
| `portfolio.py` | 持倉狀態管理。讀寫 `data/portfolio.json`（含 avg_price, cost_basis, transactions, tranches, favorite），白名單 `data/watchlist.json` |
| `risk.py` | 風控：Fixed -15% → 追蹤停損（高點 -25%）→ MA200 → 極端 -35%，持倉上限 30 檔；含 TRANCHE_PARAMS 差異停損設定 |
| `premarket.py` | 決策引擎。產出 HOLD/EXIT/ADD/ROTATE actions，含 source 和 version 欄位 |
| `data_loader.py` | yfinance 資料取得（含快取）、S&P 500 ticker 列表、批次最新報價 |
| `strategy.py` | 技術訊號：buy when Price > MA60 AND RSI < 70, sell when Price < MA60 OR RSI > 85 |
| `momentum.py` | 混合動能排名（50% 短期21天 + 50% 長期252天）、RSI、1Y/3Y Alpha、趨勢狀態 |
| `backtester.py` | 回測引擎。Signal → Position 狀態機，計算 Return%, MDD%, WinRate% |
| `ai_analyst.py` | 新聞抓取 + Gemini 2.0 Flash 情緒分析 (-1.0 to +1.0) |
| `indicators.py` | SMA, RSI 指標（pandas_ta） |
| `visualizer.py` | 策略 vs 大盤累積報酬圖 |
| `sector_monitor.py` | 板塊相對強弱監控。追蹤 XLK/IGV/SMH vs SPY，板塊跑輸 -5% 時警告 |
| `stop_loss_backtester.py` | 停損策略回測。支援 fixed / trailing stop-loss 比較 |
| `market_environment.py` | VIX + USO 油價 → 4 種市場體制（平靜牛市/健康風險偏好/恐慌下跌/滯脹恐慌） |
| `ml_scorer.py` | XGBoost ML 評分器。對 ADD 候選計算「打敗 SPY 機率（ML%）」+ SHAP 解釋。首次自動訓練並快取至 `data/_ml_model.pkl` |
| `breadth_monitor.py` | S&P500 廣度監控（% 股票 > MA50），回測驗證廣度加權 ADD 數量有效 |
| `wave_scanner.py` | 波浪偵測：量縮量增突破掃描 |
| `notifier.py` | Gmail SMTP 通知。發送 HTML 摘要（本文）+ 完整 PDF（附件）|
| `deviation_tracker.py` | 偏離成本追蹤。比較系統建議 vs 實際執行，量化「沒買的 ADD」和「延遲進場」的機會成本 |
| `ai_capex.py` | AI 資本支出報酬監控（`ai_capex_main.py` 每季；`--gpu-only` 每月）：雲端業者 CapEx/FCF/折舊、反向 DCF、FRED 總體、Hermes 研究終端需求/算力/單位經濟；AI 分層 A/B/C |
| `value_pool.py` | 價值實驗池（v0.11.0）。與主動能池相反的因子：篩選基本面便宜、動能還沒起來的標的，真金白銀前瞻實驗（無法回測，見下方說明） |

### Key design details

- **Actions 狀態流**：`pending` → `confirmed`/`skipped`，HOLD 為 `auto`
- **停損機制**（四層，依優先順序）：
  - **波動率分層停損**（`vol_adjusted_stops` in `risk.py`，回測驗證 `research/_vol_stop_sensitivity.py`）：
    - 低波動（<35%）：固定 -15%、追蹤 -25%（標準）
    - 中波動（35–60%）：固定 -16%、追蹤 -24%（緊停損作品質過濾，Calmar 12.845 vs -22%的 11.391）
    - 高波動（>60%）：固定 -25%、追蹤 -35%（寬停損避免雜訊）
    - Firstrade 掛單 = max(固定停損價, 追蹤停損價)，哪個高用哪個
  - 追蹤停損：從進場後最高點（`high_since_entry`）計算，回測 Calmar 0.882
  - MA200 停損：跌破 200 日均線
  - 極端停損 -35%：最後防線
  - HOLD 欄位顯示距高接近度：🔴 > -20%、🟡 > -10%
- **持倉保護層級**：
  - `core=true`：核心持倉（如 VOO），永遠只產出 HOLD
  - `favorite=true`：偏愛標的（如 TSLA, NVDA），不參與 ROTATE 換股
- **ROTATE 汰弱留強**：
  - 觸發條件：動能差距 >10% 且持有 >30 天
  - 主動建議換股，不限於現金不足時
  - 排除 core 和 favorite 標的
  - confirm 時可輸入實際股數（支援部分賣出/買入），sell/buy 獨立設定
- **特殊池輪動策略（Winner Cycle）**（回測：平均 +102.5% vs 單純持有 +33.1%）：
  - **入池條件**：持倉 1Y alpha > 100%（股票本身超強，與進場時機無關）。每日盤前 `update_winner_cycle_highs()` 更新，高點初始化取各批次 `tranche["high"]` 最大值
  - **出場**：從 `winner_cycle_high` 回落 ≥ -10% → 產出 `source="winner_cycle"` 的 EXIT action。**無兩日確認**（異於一般追蹤停損），立即執行
  - **觀察期**：出場後寫入 `data/winner_cycle_watch.json`，追蹤賣出後最低點，冷卻 5 日
  - **回補**：從最低點反彈 ≥ +10%（`WINNER_CYCLE_RECOVERY`）→ 產出 `source="winner_cycle_reentry"` 的 ADD action
  - **壓制衝突**：同標的若已有 winner_cycle EXIT，對應的 ADD（含金字塔加碼）自動標記 `wc_suppressed=True`，不顯示於建議清單
  - **Firstrade 操作方式**：掛 Stop-Market 止損單，止損價 = `wc_high × 0.90`。開盤漲回則單子不觸發（自動跳過本次輪動）。待辦清單顯示各標的的止損掛單價
  - **執行確認**：`confirm_main.py` 確認 EXIT 後呼叫 `confirm_winner_cycle_exit()`；確認回補 ADD 後呼叫 `confirm_winner_cycle_reentry()`
  - **相關常數**（`src/risk.py`）：`WINNER_CYCLE_PULLBACK=0.10`、`WINNER_CYCLE_RECOVERY=0.10`、`WINNER_CYCLE_COOLDOWN=5`、`WINNER_CYCLE_ALPHA_THRESHOLD=100.0`
- **金字塔加碼**（v0.10.0，回測 Calmar 0.386 vs 標準 0.291）：
  - 持倉動能 > 0 且批次數 < 5 時，可建議加碼（ADD action 含 `is_pyramid=True`）
  - `portfolio.json` 每個持倉有 `tranches` 陣列，記錄每批進場價/日期/停損類型
  - 差異停損：第1批 -15%/-25%，第2批 -10%/-15%，第3批+ -7%/-10%（越晚越緊）
  - 保護期（30/15/7 天）只阻擋**系統建議的 EXIT/ROTATE**，不阻擋加碼 ADD，也**不阻擋 Firstrade 手動停損單**
  - 回調後加碼（後批價格 < 前批）用標準停損，入場價本身是保護
  - **stop_type 校正**：`apply_confirmed_actions` 用實際成交價 vs 前批成本重算（而非盤前推薦當時的市價），確保「越貴的批次有越高的固定停損價」
- **停損單更新提醒**（`_get_stop_update_reminders` in `premarket_main.py`）：
  - 每日盤前計算各持倉批次的追蹤停損價（高點 × trailing%）vs 固定停損價（成本 × fixed%）
  - 追蹤停損 > 固定停損時，在 HOLD 區段後顯示「📌 停損單需更新」，列出需調整的 Firstrade 掛單價格
  - **VIX 展寬同步**（2026-11-26）：VIX ≥25 時掛單價與 `check_all_exit_conditions` 一樣展寬（×1.5 / ≥35 ×2.0），全部持倉列出並附「平常」價位；避免掛單比系統出場判斷更緊，在恐慌盤中被跳空洗出場
  - Firstrade 每個標的只能掛一張停損單：**從最緊批次（批3）開始掛，只掛該批股數**；觸發後手動改掛批2，再改批1。批次越新、入場越貴 → 停損越緊 → 應越早觸發。保護期不影響停損單設置。
- **今日待辦清單**：盤前報告末尾以框線顯示優先順序摘要
  - 🔴 EXIT（立即執行）→ 📌 停損單更新 → 🔄 ROTATE → 🟢 ADD
  - 設計目的：降低「看到建議但沒執行」的操作漏洞，EXIT 是策略紀律，當天必須執行
- **ADD 清單**：
  - 同時顯示「現金」與「ROTATE 後」兩種股數建議（`suggested_shares_post_rotate`）
  - TOPUP 機制已移除，統一用金字塔邏輯管理加碼
- **RSI 警告**：🔴 RSI > 80 極度超買、🟡 RSI > 75 超買（只警告不過濾，讓使用者決定）
  - **設計理由**：動能策略中 RSI 高 = 強者恆強，不應成為排除或推遲買入的理由。
    RSI 均值回歸適用於短線反轉交易，與本系統中期動能策略方向相反。
- **趨勢狀態**（回測驗證月差 +2.14%）：
  - ↗️ 轉強：40 日低點反彈 >20% 且距高點 <5%（V 轉格局）
  - ↘️ 轉弱：距 40 日高點 >15%（倒 V 格局）
  - → 盤整：其他
  - 特殊警告：動能正 + 轉弱 = ⚠️ 倒V警告、動能負 + 轉強 = 💡 V轉回升中
- **ADD 主清單 Alpha 過濾**（`_alpha_qualifies` in `premarket.py`）：
  - 規則：1Y alpha > 0 AND 3Y alpha > -30%（相對 SPY 超額報酬）
  - **為何 3Y 用 -30% 而非 0%**：3Y alpha 區分「結構性衰退」vs「宏觀打趴後反彈」。
    -30% 以上（如 APP/PLTR/WDC 歷史）屬宏觀打趴，仍允許進主清單；
    深度負值（LYB -75%、OXY -76%）屬結構衰退，排除。
  - **Alpha 分組邏輯**：A-雙優（1Y>0, 3Y>-30%）進主清單；B1（1Y>0, 3Y≤-30%）排除；
    不足 5 名時從排除池按 1Y alpha 降序補位，補位標的標示 ⚠️
  - **回測發現**（2024 年 S&P500 505 支）：B1 平均報酬被 APP(+317%)/PLTR(+113%) 等拉高，
    移除後 B1 vs A 的 3M 風險分佈幾乎相同；過濾深度 3Y 負值標的不顯著傷害報酬。
- **候選池**：S&P 500 全部（505 支）+ `data/watchlist.json` 白名單
- **Sizing**：等權重 cash / available_slots；TOPUP 增持目標為 total_value / 30（等權重）
- **報價定義**：前一交易日收盤價（盤前 yfinance 最後一筆 Close）
- Signal 是事件（1/-1/0），backtester 轉為 Position（0/1）狀態機
- AI 情緒在 API 額度用完時降級為中性 (0.0)
- **板塊監控**：盤前報告顯示科技/軟體/半導體/金融/能源/醫療 vs SPY 相對強弱，當板塊跑輸 >5% 時警告
- **曝險警告**：當持股科技比例高 + 科技板塊走弱時，會特別提醒
- **市場廣度**：S&P500 % 股票 > MA50，分 5 級（健康/偏弱/弱/危險/極危險），建議 ADD ≤ 對應支數
- **市場環境**：VIX + WTI 油價（USO ETF）組合判斷 4 種體制，滯脹恐慌時能源族群 ML% 高
- **ML% 評分**：XGBoost 預測「打敗 SPY 的機率」（>50% = 模型看好）。首次使用自動訓練（~3-5 分鐘），之後讀快取 <1 秒。不需每日重訓，建議每季更新一次（刪 `data/_ml_model.pkl` 強制重訓）
- **盤前質化分析（每次必做）**：質化分析不只針對動能矛盾訊號；候選集合必須包含 RSI >75、趨勢「轉弱」、ADD 備選、ROTATE 換入與賣出兩端，以及所有 `VALUE_ADD`。`VALUE_ADD` 是獨立的估值/基本面策略，與主動能池無關，即使動能已轉正也必須分析；完成分析並寫入 `data/qualitative_YYYYMMDD.json` 後才能寄送完整報告
- **價值實驗池（Value Experiment Pool）**（v0.11.0，`src/value_pool.py`，2026-09-02 上線）：
  - **動機**：主池是純動能（強者恆強），刻意不做「低估但動能未起」的選股。此為相反因子的真金白銀前瞻實驗，**不做歷史回測**——yfinance 基本面（PE/PEG/目標價）只有「現在」快照，無 point-in-time 歷史資料，回測等於用未來函數騙自己
  - **篩選**（`screen_value_candidates`）：完整掃描候選宇宙，動能只作結果標籤，不作價值池入池門檻；所有候選皆須通過 3Y alpha > -20%（排除結構性衰退）+ forward PE < 25 + PEG < 1.5 + 分析師目標價上檔 > 15% + 營收成長 ≥0，按上檔空間排序，最多同時 5 檔，不設總金額上限（逐檔決定）
  - **掃描範圍與成本控制**：動能排名先掃 S&P 500 全部（加白名單與持倉）；價值池對完整候選宇宙計算 3Y alpha，再對 alpha 合格宇宙抓基本面快照（7 天快取），不預先用動能排名截斷，避免漏掉動能尚未反應的低估標的
  - **AI 分層配額**（`src/ai_capex.py` `AI_TIERS`）：A 賣鏟子（營收來自 AI CapEx）/ B 出錢蓋（雲端業者）/ C AI 應用（估值含 AI 溢價）。景氣高峰的 AI 硬體股 forward PE 偏低會佔滿價值池（週期股價值陷阱），故候選中 A/B 層最多 2 檔，其餘由非 AI 遞補；投組 A+B 曝險 > 40% 時 A/B 完全跳過
  - **基本面快取**：`get_fundamentals_batch()`（`src/data_loader.py`）存 `data/_fundamentals_cache.json`，7 天內不重抓
  - **四層出場**（`check_value_exits`，依序檢查、互斥）：硬停損 -20% → 停利（達目標價 90%）→ 基本面轉壞（目標價下修 >15%）→ 時間停損（6個月內 ±10% 盤整）
  - **畢業機制**（`check_value_graduation`）：動能轉強到符合主池雙 alpha 門檻（1Y>0 且 3Y>-30%）且排名進前 50 → 內部轉籍進主池 `positions`（標準批次），不經過 confirm、不是真實交易，同時記一筆 `exit_reason="graduated"` 到 log
  - **獨立持倉**：`portfolio.json` 的 `value_positions` / `value_transactions`，共用主池 `cash`（不另開資金池）
  - **永久績效帳本**：`data/value_pool_log.json`，記錄每筆已平倉回合的 pnl% / 同期 SPY 報酬% / alpha%，用於長期驗證「打贏大盤了沒」
  - **質化分析強制觸發**：`VALUE_ADD` 是質化分析的必做條件之一（`.claude/commands/premarket.md`），無例外——真金白銀新策略，把關比一般 ADD 更嚴
  - **confirm 流程**：`confirm_main.py` 新增 `=== 💎 價值池確認 ===` 區塊（`_apply_value_actions`），比照台股確認模式，EXIT 確認時自動寫入 `value_pool_log.json`

## Portfolio Baseline (2026)

| 日期 | 事件 | 數值 |
|------|------|------|
| 2026-01-01 | 年初基準值 | $126,970.93 |
| 2026-02-13 | Firstrade 實際值 | $125,150 |
| 2026-02-13 | YTD P&L | -$1,821 (-1.43%) |
| 2026-02-26 | Firstrade 實際值 | $128,587 |
| 2026-02-26 | YTD P&L | +$1,616 (+1.3%) |

**注意**：投組總值以 Firstrade 實際數字為準，yfinance 報價可能有微小差異。
