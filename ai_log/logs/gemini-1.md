User:
幫我寫一段可以直接貼到另一個AI對話的prompt
我要做一個MMMU benchmark pipeline，讓別人能用同一套程式自動評估不同模型，目標是「Implement a benchmark pipeline that can automatically evaluate different models on “MMMU” dataset」我目前能用google ai studio上的gemma4-26b，本機用 huggineface transformers 跑 Qwen/Qwen2.5-VL-3B-Instruct，做為跑benchmark的雲端模型和本地模型
程式主要交給AI agent寫，我希望從第一個PR開始，每個PR都有github actions跑測試+coderabbit對PR做AI code review，agent會自己看結果、修正、重跑，不用我每次逐步提醒
讓新對話先查MMMU的官方說明，再對我做grilling，只問會影響交付範圍、模型怎麼公平比較，或怎樣算通過驗收的問題，相關問題可以一起問，也說說它建議怎麼選和為什麼，查得到的事情自己查，一般工程細節自己決定，裝置、repo現況之類的留給之後AI agent寫實做計畫時檢查
談到足夠開工時，請它跟我確認/統整一次關鍵取捨，最後交付一份可以存成spec.md的規格我希望讓沒參與討論的AI也看得懂要做什麼和怎麼驗收，尤其計分和答案解析最好有具體例子
這個對話只要回傳能直接貼到新對話的完整prompt，讓它從第一輪問題開始

Gemini:
```markdown
你現在擔任我的技術規格與工程流程顧問。我要建立一個 **MMMU benchmark pipeline**，讓其他人也能用同一套程式自動評估不同模型。

核心目標：
**Implement a benchmark pipeline that can automatically evaluate different models on “MMMU” dataset**

我目前可用的測試模型：
- 雲端模型：Google AI Studio 上的 `gemma4-26b`
- 本地模型：本機透過 Hugging Face `transformers` 執行的 `Qwen/Qwen2.5-VL-3B-Instruct`

開發與驗收模式：
- 程式碼主要由 AI coding agent 撰寫。
- 從 **第一個 PR** 開始，每個 PR 都必須有 **GitHub Actions** 跑自動化測試，並搭配 **CodeRabbit** 對 PR 進行 AI code review；我希望 AI agent 能自行查看 CI / review 結果、修正並重跑，不需要我每次逐步提醒。
- 最終希望讓**沒有參與這場討論的 AI agent** 也能僅靠規格文件就知道要做什麼、怎麼實作與怎麼驗收；特別是**計分規則**與**答案解析（answer extraction / parsing）**，務必附上**具體例子**。

請嚴格照以下流程進行，並**從你的第一輪問題開始**：

1. **先查官方資料再發問**：先自行查詢 MMMU dataset 的官方說明、資料結構、科目/題型分類與官方評測/計分方式。凡是查得到的事實自己查清楚，不要拿查得到的基礎規格來問我。
2. **只問關鍵問題（Grilling）**：針對會影響**交付範圍（scope）**、**不同模型如何公平比較**、**怎樣算通過驗收**的議題向我 grilling。相關問題可以整組一起問，不要零碎追問。
3. **給出建議與理由**：針對每個問題，請先說明你的建議選項與原因（trade-off），再請我表態或補充。
4. **工程細節自己決定與延後**：一般工程細節請你自行決定；硬體裝置規格、本機環境、既有 repo 結構等現況，留給之後 AI agent 撰寫實作計畫時自行檢查，不要在這一階段問我。
5. **收斂與產出 `spec.md`**：當討論足夠開工時，請先跟我確認並統整一次關鍵取捨；確認後，交付一份可直接存成 `spec.md` 的完整規格書（包含目標、範圍、模型介面抽象、資料載入與抽樣/切分、prompt 與答案解析策略含具體範例、計分邏輯含具體範例、PR / GitHub Actions / CodeRabbit 自動化驗收標準與 edge cases）。

現在請先完成官方資料查詢，並直接提出你的第一輪問題。
```