User:
你現在擔任我的技術規格與工程流程顧問。我要建立一個 **MMMU benchmark pipeline**，讓其他人也能用同一套程式自動評估不同模型。 核心目標： **Implement a benchmark pipeline that can automatically evaluate different models on “MMMU” dataset** 我目前可用的測試模型： - 雲端模型：Google AI Studio 上的 `gemma4-26b` - 本地模型：本機透過 Hugging Face `transformers` 執行的 `Qwen/Qwen2.5-VL-3B-Instruct` 開發與驗收模式： - 程式碼主要由 AI coding agent 撰寫。 - 從 **第一個 PR** 開始，每個 PR 都必須有 **GitHub Actions** 跑自動化測試，並搭配 **CodeRabbit** 對 PR 進行 AI code review；我希望 AI agent 能自行查看 CI / review 結果、修正並重跑，不需要我每次逐步提醒。 - 最終希望讓**沒有參與這場討論的 AI agent** 也能僅靠規格文件就知道要做什麼、怎麼實作與怎麼驗收；特別是**計分規則**與**答案解析（answer extraction / parsing）**，務必附上**具體例子**。 請嚴格照以下流程進行，並**從你的第一輪問題開始**： 1. **先查官方資料再發問**：先自行查詢 MMMU dataset 的官方說明、資料結構、科目/題型分類與官方評測/計分方式。凡是查得到的事實自己查清楚，不要拿查得到的基礎規格來問我。 2. **只問關鍵問題（Grilling）**：針對會影響**交付範圍（scope）**、**不同模型如何公平比較**、**怎樣算通過驗收**的議題向我 grilling。相關問題可以整組一起問，不要零碎追問。 3. **給出建議與理由**：針對每個問題，請先說明你的建議選項與原因（trade-off），再請我表態或補充。 4. **工程細節自己決定與延後**：一般工程細節請你自行決定；硬體裝置規格、本機環境、既有 repo 結構等現況，留給之後 AI agent 撰寫實作計畫時自行檢查，不要在這一階段問我。 5. **收斂與產出 `spec.md`**：當討論足夠開工時，請先跟我確認並統整一次關鍵取捨；確認後，交付一份可直接存成 `spec.md` 的完整規格書（包含目標、範圍、模型介面抽象、資料載入與抽樣/切分、prompt 與答案解析策略含具體範例、計分邏輯含具體範例、PR / GitHub Actions / CodeRabbit 自動化驗收標準與 edge cases）。 現在請先完成官方資料查詢，並直接提出你的第一輪問題。

Gemini:
一、MMMU 官方規格摘要（已查證事實）
資料規模與階層：共約 11,550 題（常稱 11.5K），涵蓋 6 大領域（Art and Design、Business、Science、Health and Medicine、Humanities and Social Science、Tech and Engineering）、30 個科目（Hugging Face MMMU/MMMU 以 30 個 subject 為獨立 subset/config）與 183 個子領域。
資料切分（Splits）：dev（150 題，每科 5 題）、validation（900 題，每科 30 題）、test（10,500 題）。官方過去將 test 答案放在 EvalAI 評測，2026 年 2 月起亦已釋出本地 test 答案檔供離線計分。
多模態結構與題型：題目文字中穿插圖片佔位符（如 <image 1>），單題可含多張圖（最多可達 7 張），涵蓋圖表、電路/結構圖、表格、地圖、樂譜等 30 種圖像類型。question_type 分為 multiple-choice（約 94%）與 open（約 6%）。
官方評測慣例：以 zero-shot 為主（必要時於 dev/validation 調 prompt），採用規則式解析與比對（非 LLM-as-a-judge），回報整體與各科目/領域的 micro-averaged accuracy。官方實作在解析失敗或格式不一致時存在邊界狀況（例如未固定隨機種子導致 fallback 猜測結果浮動、或輸出格式未嚴格約束時抽取失準）。
二、第一輪關鍵問題（Grilling）
以下針對交付範圍（Scope）、跨模型公平比較、PR / CI 驗收標準提出第一組關鍵決策；每個問題先給建議與 trade-off，再請你表態。

1. 交付範圍：資料切分、抽樣與題型支援
問題：第一版 pipeline 預設跑哪些 split 與題型？是否需要支援子集抽樣（例如快速 smoke test 用 dev 或每科抽 N 題）？open 題（約 6%）要完整實作數值/字串正規化比對，還是先聚焦 multiple-choice 並將 open 明確列為支援或延後？
建議：第一版支援全部 30 個 subject 的 validation（900 題）與 test（10,500 題），並內建 deterministic sampling（例如 --max-samples-per-subject 或 --split dev）供快速驗證；題型上同時支援 multiple-choice 與 open（open 先做數值公差＋文字正規化規則比對，不引入昂貴的 LLM judge）。
Trade-off：全量跑 Qwen/Qwen2.5-VL-3B-Instruct 與 gemma4-26b 各 10,500 題耗時較久，但有抽樣參數就能兼顧「日常快速跑通」與「完整重現指標」；若一開始砍掉 open 題，跨模型總分會與官方全量定義有微小偏差（約 6% 題目）。
2. 跨模型公平比較：Prompt、推論參數與解析失敗處理
問題（gemma4-26b 雲端 API vs. 本機 Qwen/Qwen2.5-VL-3B-Instruct）：
兩個模型是否使用同一套統一 Prompt 模板（強制最後一行輸出固定格式，如 Answer: A / Answer: 12.5），還是允許各模型各自微調 prompt？
推論超參數（如 temperature=0 / do_sample=False、最大輸出 token 數、圖片解析度/縮放上限）是否鎖定一致？
當模型拒答、輸出超長截斷或完全無法解析出合法選項/答案時，計分算 0 分（答錯），還是保留官方的隨機猜測 fallback？
建議：
統一 Prompt 契約（Zero-shot，要求清楚作答並在結尾給出明確答案標記），確保比較的是模型能力而非 prompt 工程差異；若未來要支援 model-specific prompt，應顯式記錄在 run manifest 中。
鎖定確定性推論預設值（temperature=0 / 貪婪解碼、明確 max_new_tokens / max_output_tokens），並把每次執行的完整設定與 raw response 存檔。
解析失敗一律計為 0 分（不隨機猜測），並單獨統計 parse_failed_count / parse_fail_rate。
Trade-off：統一 prompt 與零溫度能最大化實驗可重現性與公平性，但可能不是某個模型「最擅長」的 prompt 寫法；解析失敗計 0 分（而非隨機猜測）會讓原始準確率略低約 1 / K 的期望值，但能避免運氣成分干擾模型除錯與回歸測試，且解析率指標能直接揪出 parser 或 prompt 問題。
3. 驗收標準：CI 測試、CodeRabbit 與「新 AI Agent 零交接開工」
問題：
GitHub Actions 在每個 PR 上跑哪些檢查才算通過？由於 CI runner 通常沒有本機 GPU 也不一定能直接打外部付費/配額受限的雲端 API，PR CI 應以 mocked model adapter + fixture 資料單元測試 + 整合測試 + lint/typecheck 為主，還是包含真實模型呼叫？
CodeRabbit 審查後，你希望 AI agent 自動修正的範圍是什麼（例如所有 critical/major 意見與明顯 bug/型別/測試缺口，還是連純風格建議都自動修，並設定最大重跑輪數避免無窮迴圈）？
除了「程式碼能跑、測試通過」，你對 spec.md 的驗收還有哪些硬性門檻（例如固定測試向量、明確的 CLI 合約與輸出 JSON/CSV schema）？
建議：
PR CI 預設跑確定性離線測試（Mock Provider + 合成/抽樣 MMMU fixture、Schema 驗證、Parser/Scorer 單元測試、Linter/Typechecker），確保每次 PR 幾分鐘內穩定完成；真實的 gemma4-26b 與 Qwen/Qwen2.5-VL-3B-Instruct 端對端測試可設為手動觸發（workflow_dispatch）或排程/本機驗收步驟。
AI agent 收到 CodeRabbit 評論後，自動處理所有 blocker / bug / 邏輯錯誤 / 測試不足 / spec 不一致項目，最多迭代 3 輪（若仍卡住或涉及高風險架構變更則停下回報）；純主觀美學建議若與 spec 衝突，以 spec 為準。
在 spec.md 中明定 CLI 介面、輸出檔案格式、Parser/Scorer 黃金測試案例（Golden Test Cases），讓任何沒參與討論的新 AI agent 都能據此寫出可驗收的實作與測試。
Trade-off：CI 用 Mock Adapter 換來快速、穩定、零 API 費用與免 GPU 依賴，但無法在 PR 階段直接捕捉第三方 API 欄位變更或模型權重載入問題；因此需要搭配明確的 Adapter 契約測試與手動/本機 smoke 驗證。
請告訴我你對以上 3 組問題的看法與調整（直接回覆 1A / 2B / 3... 或補充你的想法即可）。確認後我們就進入下一輪（或直接收斂並產出 spec.md）。

User:
1. 預設跑validation 900題，也提供test 10500題的選項, 開發中的小規模端到端測試用validation跑5-10題即可，不用浪費時間和api預算，最後總測試跑validation 900題。題型上都要支援 
2. 統一prompt、推論超參數確保比較公平，預設用zero-shot跑，但保留用dev dataset做few-shot的選項；預設使用官方的隨機猜測fallback，但保留「解析失敗一律計為 0 分（不隨機猜測）」的評測選項，兩者都要統計解析失敗的數量和占比
3.github actions跑確定性離線測試，小規模端到端測試做為git push前的最終確認；coderabbit審查與修正照你的建議，但改為最多只能迭代2輪；spec可以

Gemini:
我將根據你確認的所有需求與工程規範，為你撰寫這份專案規格書 spec.md。

這份 spec.md 已經涵蓋了資料集規模、公平性超參數控制、官方對齊解析與雙模式計分、API 重試機制，以及 CI/CD 與 CodeRabbit 的迭代限制。你可以直接在右側編輯器微調內容，確認沒問題後，我們就可以開始建置專案架構與程式碼！

User:
修改： 1. md中要點明要跑通我們預設要測的兩個模型：雲端gemma-4-26b-a4b-it 和本地 Qwen/Qwen2.5-VL-3B-Instruct 2. 請定義好accuracy成績的計算方式，避免因api錯誤導致accuracy與實際模型能力不符，報告中「有回答題答對率」和「預定題單端到端答對率」都應該要有，讓使用者能區分模型能力與服務可靠性 3. 解析時應考慮有些模型會有<thinking>或<reasoning>的部分，另外max_tokens也拉高到4096比較保險 4. smoke小規模端到端測試時應確保涵蓋不同種類的題目，包含不同的題形和領域 5. 寫清楚重要行為與可驗證的預期結果，例如續跑後每題只計一次

Gemini:
我將根據你的五項修改意見，更新 spec.md，補齊目標模型規格、雙軌準確率定義、思考標籤（Thinking/Reasoning）剝離與 max_tokens: 4096 設定、多元化的 Smoke Test 抽樣規則，以及系統核心行為與可驗證的預期結果。

我已經將這五點完整融入 spec.md 中：

目標模型明確化：在第 1.1 節與 CLI 範例中指定了雲端 gemma-4-26b-a4b-it 與本地 Qwen/Qwen2.5-VL-3B-Instruct。
雙軌準確率定義：在第 4.2 節明確給出 $\text{Accuracy}{\text{answered}}$（模型能力）與 $\text{Accuracy}{\text{e2e}}$（端到端服務可靠性）的數學公式與報告欄位。
推理標籤與 Token 上限：將 max_tokens 調整為 4096，並在第 4.1 節加入 <thinking> 與 <reasoning> 區塊的預處理剝離規則。
多元化 Smoke Test：在第 2.1 節規定採用確定性分層抽樣，確保 5–10 題能同時覆蓋不同題型、學科領域與單/多圖樣本。
可驗證的行為規範：新增第 5 節表格，明確列出續跑去重計分、標籤剝離、重試隔離等系統行為與驗收標準，直接對應後續的離線測試案例。
請檢視內容，若確認無誤，我們就可以開始動手建立專案目錄與基礎程式碼！