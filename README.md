# 視覺式停車導引系統

**Vision-Based Parking Guidance** 是三人共同整理程式、實驗與文件的專案。計畫以固定攝影機取得的停車場影像為起點，辨識停車格與使用狀態，轉換成 2D 地圖，並引導使用者前往選定的空車位。

## 執行 Lot 4 整合展示

在 repository 根目錄執行以下 PowerShell 指令。建議使用 Python 3.10 至 3.13。

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m parking_guidance
```

程式會在終端顯示五個執行步驟，並在 `outputs/lot4-<時間>/` 產生 `index.html`。用瀏覽器開啟即可切換原圖、俯視拼接、相機覆蓋、車位和路線。選擇不同空位會即時更新路線。使用 `--slot R01_S01` 可以在執行時指定車位，使用 `--output outputs/my-lot4` 可以指定新的輸出資料夾。

預設讀取 `samples/lot4/` 的四張 Blender 渲染圖、場景真值和 `routes_v4.json`。路線由原本的 Blender Lot 4 規劃程式沿有向車道圖產生，從 `ENTRY` 經過車位入口後抵達車位中心。展示程式依占用狀態挑出可用路線。首次執行可得到 48 格車位，其中 10 格為可到達空位。報告也保留 `slots.json`、`routes.json`、`lot-4-map.json` 與靜態路線圖。

### 用模型或既有偵測結果更新占用狀態

安裝額外套件並提供組員訓練的 MultiTask U-Net 與 ConvNeXt-Tiny 權重。

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-detector.txt
.\.venv\Scripts\python.exe -m parking_guidance `
  --model path\to\best_multitask_unet.pt `
  --convnext path\to\convnext_tiny.pt
```

已有同一組原圖的推論輸出時，可改用 `--predictions path\to\predictions.json`。程式將各相機的車位框投影到 BEV，與場景車位多邊形比對並取得固定 ID。沒有分類、信心不足或相機間分類衝突的車位會標成未知。省略 `--convnext` 仍能產生車位框和熱圖，此時占用狀態為未知。

若要重建範例輸入，可使用 Blender 5.2 或相容版本。建議匯出到新資料夾，再以 `--scene` 指到該資料夾，讓相機圖、場景 CSV 和規劃結果使用同一次匯出的資料。

```powershell
blender --background --factory-startup --python-exit-code 1 `
  --python blender_simulation/blender_parking_lot_v4_all_in_one_fixed.py -- `
  --output-dir outputs/lot4-source --hide-example-route
.\.venv\Scripts\python.exe -m parking_guidance --scene outputs/lot4-source
```

## 計畫目標

計畫書提出以下流程；這些是預定功能，並非目前都已完成：

1. **停車格與占用辨識**：研究 U-Net 停車格定位與 ConvNeXt-Tiny 占用分類，結合幾何影像處理。
2. **2D 地圖**：透過單應性轉換對應影像與平面座標，呈現停車格位置與狀態。
3. **路線規劃**：在共同的停車場地圖上比較傳統 A* 與 Neural A*，規劃入口到所選空位入口點的路線。
4. **操作介面**：選擇空位、顯示路線，並處理車位狀態變更或無法到達等情況。

初期以 Blender 模擬的單層停車場、固定攝影機與預先定義的車道網路為範圍；車輛定位、動態避障與自動停車不在初期範圍。計畫書仍在修訂，停車格定位與占用分類將採用深度學習方法，路線規劃則比較傳統 A* 與 Neural A*。

## 目前進度

| 內容 | 狀態 |
| --- | --- |
| Lot 4 整合展示 | 可從原始相機圖產生俯視圖與車位狀態，再疊上 Blender 匯出的導引路線 |
| [停車格與占用推論](experiments/occupancy-detection/README.md) | 支援模型權重或既有 JSON。預設展示採 Blender 場景真值 |
| [Neural A* 停車網格實驗](experiments/neural-astar/README.md) | 已有初步訓練與結果檢視程式，用於確認流程可執行 |

Neural A* 實驗對應計畫書中規劃的路徑搜尋研究，目前仍是初步流程測試，結果不能代表完整系統效能。

## 專案結構

```text
.
├── blender_simulation/       # Blender 場景生成與歷史版本
├── parking_guidance/         # 整合入口、資料對應、規劃與成果頁
├── samples/lot4/             # 可重現的四相機範例
├── experiments/
│   ├── occupancy-detection/   # 停車格與占用推論
│   ├── parking-bev/           # 多相機投影與拼接
│   └── neural-astar/          # 停車網格探索實驗
└── .gitignore                # 排除快取、環境與訓練輸出
```

其他組員可依功能或實驗在 `experiments/` 新增資料夾，並附上 README，說明用途、依賴套件、資料來源及執行方式。

## 開始使用

接受 repository 邀請後，在終端機下載專案：

```bash
git clone --branch integration/parking-guidance https://github.com/YuShen-H/vision-based-parking-guidance.git
cd vision-based-parking-guidance
```

下載後請依 [Lot 4 整合展示](#執行-lot-4-整合展示) 執行。

## 合作方式

1. 開始工作前，先更新本機 `main`：`git switch main`、`git pull`。
2. 為工作建立分支，例如 `git switch -c feature/occupancy-detection`。
3. 完成後提交並推送分支，在 GitHub 開啟 Pull request，說明修改內容及測試方式。
4. 邀請組員檢查，確認後合併至 `main`；下次開始前再次更新 `main`。

請避免提交個人環境、密碼及大型資料集或模型檔；資料來源與取得方式可記錄在各模組 README。`outputs/` 是可重新產生的訓練輸出，預設不納入版本控制。

## 參考來源

- [Neural A* 官方實作](https://github.com/omron-sinicx/neural-astar)：現有探索實驗使用的上游程式與授權資訊，詳見實驗說明。
- 計畫方向整理自小組目前修訂中的 `proposal_group05.docx`。計畫內容及分工可隨小組討論更新。
