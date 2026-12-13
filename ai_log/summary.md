# AI 開發紀錄總覽

本專案的規格、實作、修復與彙整均採用多工具協作。以下依時間順序整理紀錄來源與用途。

## 1. Gemini 網頁版：規格生成

以下四份 Markdown 記錄了網頁版 Gemini 使用個人 Google 帳戶免費方案、逐步產生及修訂 `docs/spec.md` 的完整討論。

| 檔案 | 內容摘要 |
|---|---|
| [`gemini-1.md`](./logs/gemini-1.md) | 初始需求；將專案目標、AI agent 開發流程、GitHub Actions 與 CodeRabbit 要求轉成可貼給新對話的 prompt。 |
| [`gemini-2.md`](./logs/gemini-2.md) | Gemini 查核 MMMU 官方規格後，進行 scope、公平比較與驗收標準的 grilling；最後收斂成規格內容。 |
| [`gemini-3.md`](./logs/gemini-3.md) | 針對初版 `spec.md` 審查內部矛盾及與 MMMU 官方評測實務的差異。 |
| [`gemini-4.md`](./logs/gemini-4.md) | 根據審查意見修訂完整規格，包含重試上限、prompt、雙軌準確率、續跑與驗收條件。 |

工具：Gemini 網頁版；方案：個人 Google 帳戶免費方案。產出：[規格書](../docs/spec.md)。

## 2. Antigravity：第一個 MVP（PR #1）

- 記錄檔：[`antigravity.jsonl`](./logs/antigravity.jsonl)
- 工具：Antigravity
- 帳戶方案：個人 Google 帳戶免費方案
- 模型設定：Gemini 4 Hydrogen（Low）
- 本機來源：`~/.gemini/antigravity/brain/f94f63ae-3869-4846-8c28-8b4b3284b9d7/.system_generated/logs/transcript_full.jsonl`
- GitHub：合併的 [PR #1](https://github.com/ubereats9482/mmmu-benchmark/pull/1)

該會話負責建立第一個可執行 MVP。主要完成：

- 建立分支、規格提交、`.gitignore`、`AGENTS.md` 與 `.env.example`
- 實作資料載入、分層抽樣、Prompt 與多圖對齊
- 實作 Gemini、Ollama provider、動態 MCQ 選項解析及 open-ended 正規化
- 實作雙軌準確率、6 大領域／30 科目彙總、JSONL 續跑與成本控制
- 建立 GitHub Actions 與 pytest/ruff 驗收流程
- 依 CodeRabbit 審查修正問題並重新通過 CI

## 3. Copilot：Transformers provider（PR #2）

- 記錄檔：[`copilot-1.jsonl`](./logs/copilot-1.jsonl)
- 工具：GitHub Copilot
- 帳戶方案：個人 GitHub 帳戶免費方案
- 模型模式：Auto（無法選擇模型）
- 本機會話：`764a8499-7b3e-4afc-9f35-48d3eb52bb1c`
- GitHub：合併的 [PR #2](https://github.com/ubereats9482/mmmu-benchmark/pull/2)

該對話主要新增 Hugging Face `transformers` provider 與 `Muse-Glimmer-30B` 路徑，並保留既有 CLI、測試、續跑與評分流程。包含：

- 新增 optional Transformers 依賴與假模型測試
- 驗證本機 checkpoint 載入與正式 smoke test
- 實作 5 題正式 MMMU 評測並核對逐題結果
- 更新 README 執行方式
- 修正 CodeRabbit 指出之與模型載入／測試相關問題

## 4. Copilot：程式審查與結果統計（PR #3 開發前）

- 記錄檔：[`copilot-2.jsonl`](./logs/copilot-2.jsonl)
- 工具：GitHub Copilot（Copilot CLI / Auto 模式）
- 帳戶方案：個人 GitHub 帳戶免費方案
- 本機會話：`98b00b88-d572-4e02-aec2-6e0d50d1424e`
- 工作類型：唯讀程式審查與實際結果統計

這是 PR #3 開發前的會話：先討論有哪些問題，再整理成修復清單。主要內容包括：

- 掃描 `results/` 中四組主要紀錄及三種模型的 parse-failed、API-error 分布
- 比對原始 JSONL 重複列與去重後 summary，確認續跑與最新紀錄的差異
- 抽查正常／異常題目，確認 parse-failed 多來自模型沒有最終答案或產生推理後達到輸出上限
- Muse smoke test 的 2 題 parse-failed 中，1 題為 MCQ（可依官方口徑 seeded fallback），1 題為 open-ended（直接判錯）
- 回頭檢查 PR #1、PR #2 的未處理 review、目前邊界 bug 與殘留設定
- 人工逐段核對核心流程後，整理出 PR #3 的九項修復清單及 Gemma output_tokens 問題
- 視為 PR #3 開發前的人機審查（Human-in-the-loop）證據

## 5. Copilot：可靠性修復（PR #3 實作）

- 記錄檔：[`copilot-3.jsonl`](./logs/copilot-3.jsonl)
- 工具：GitHub Copilot
- 帳戶方案：個人 GitHub 帳戶免費方案
- 模型模式：Auto（無法選擇模型）
- 本機會話：`b3fc5eee-9339-4416-b4e4-f76f8d0277bd`
- 分支：`fix/pr3-reliability`
- GitHub：合併的 [PR #3](https://github.com/ubereats9482/mmmu-benchmark/pull/3)

該對話從分支建立與基線測試開始，實作並驗證先前審查整理出的可靠性修復，包括：

- 區分 Gemini 安全阻擋與一般解析失敗
- 修正裸選項 I、CLI 數值參數及實際 attempts
- 補齊未知模型價格估算、推論身份與 checkpoint revision
- 防止並行寫入／中斷造成 JSONL 與 summary 不一致
- 將 Transformers 全域啟動失敗升級為整次執行失敗
- 修正 Gemma thinking/output-token 記錄並補齊 pytest
- 對既有結果離線重算、重跑 Ruff／pytest、執行實際模型 sanity check
- 處理後續 CodeRabbit review 並確認 PR #3 合併

## 6. 本次 Copilot：紀錄與報告彙整

- 記錄檔：[`copilot-4.jsonl`](./logs/copilot-4.jsonl)
- 工具：GitHub Copilot（VS Code / Copilot SDK）
- 帳戶方案：個人 GitHub 帳戶免費方案
- 模型模式：Auto（無法選擇模型）

本次工作負責盤點本地 Antigravity/Copilot 日誌、匯出對話、彙整開發與測試證據、撰寫 [summary.md](./summary.md) 與 [technical-report.md](./technical-report.md)，並渲染不超過三頁的 PDF。

## 其他工具

- **GitHub Actions**：PR #1、#2、#3 均執行 lint/test；合併前的驗收結果於本報告記錄為 CI pass。
- **CodeRabbit**：個人免費方案，用於 PR #1、#2、#3 自動 code review；Agent 與 Human-in-the-loop review 共同處理相應意見。
- **Google AI Studio**：免費 Google 帳戶 API，提供 Gemini/Gemma 雲端推論與真實模型煙霧測試。
- **Ollama**：本機推論服務，提供 Qwen 模型評測及與雲端／Transformers provider 相同的 CLI 評估流程。
- **Hugging Face Transformers**：本機模型推論工具，實際測試 Muse Glimmer checkpoint。
