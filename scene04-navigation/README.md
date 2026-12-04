# 04 停車導引展示

## 50 個場景版

[開啟離線展示](all-50/dist/index.html)可切換 L1～L5 的 50 個場景，並比較即時計算的 A* 與預先計算的 Neural A*。涵蓋範圍、真值比對、數據和圖表見[路徑規劃成果](all-50/README.md)。

在具備 NumPy、OpenCV、PyTorch 與 Matplotlib 的 Anaconda 環境，從工作區根目錄依序執行下列指令。重建會讀取已保存的 50 張融合底圖、辨識輸出、Blender 車格真值及既有的小型 Neural A* 權重。

```powershell
python scene04-navigation/prepare_batch.py
python scene04-navigation/evaluate_routes.py --input scene04-navigation/all-50/metrics/navigation-input.json --out scene04-navigation/all-50/metrics
python scene04-navigation/report_batch.py
```

## Scene 1–5 版

用 Chrome 或 Edge 開啟 `dist/index.html` 即可離線展示。初始畫面示範 Scene 1 前往 `R04_S02`。可以切換場景、直接點選地圖車格，或用清單選擇車格。

- 車格狀態使用隊友已匯出的 04 辨識結果。沒有配對到車格的結果或互相衝突的辨識會標成未知。
- 只有辨識為空位的車格會產生路線。A* 從 `ENTRY` 沿有向車道求最短距離，經過指定車格的進入點，最後停在格內中心。距離採場景單位。
- 目前的辨識檔包含 15 個誤判為空位的案例。地圖呈現的是這批影像的離線辨識狀態，使用時需依現場狀態確認。

## 更新辨識資料

更新 `predictions.json` 後，自專案根目錄執行下列指令。`--geometry` 指向 Scene 1–5 初始化投影所用的 `results/geometry.json`。省略 `--predictions` 時會使用目前工作區留存的 04 辨識檔。

```powershell
python scene04-navigation/prepare_data.py --geometry "path/to/results/geometry.json" --predictions "path/to/predictions.json"
```

辨識檔沿用隊友的格式。每筆包含 `image` 和 `slots`，每個辨識車格包含 `quad` 與 `occupancy`，影像路徑的上一層為 `04-homography-sena-corner-repair`。更新後重新開啟地圖即可。

## 獨立導航驗證

`validation/` 保存辨識輸入、車道圖、A* 和 Neural A* 的結果。重新匯入辨識結果後，可在有 NumPy、OpenCV 和 PyTorch 的 Anaconda 環境中執行 `python scene04-navigation/evaluate_routes.py` 重跑驗證。`--checkpoint` 可指定新的 Neural A* 權重。[驗證資料說明](validation/README.md)
