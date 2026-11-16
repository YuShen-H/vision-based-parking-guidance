# 視覺式停車導引系統

**Vision-Based Parking Guidance** 是三人共同整理程式、實驗與文件的專案。計畫以固定攝影機取得的停車場影像為起點，辨識停車格與使用狀態，轉換成 2D 地圖，並引導使用者前往選定的空車位。

## 計畫目標

計畫書提出以下流程；這些是預定功能，並非目前都已完成：

1. **停車格與占用辨識**：研究 U-Net 停車格定位與 ConvNeXt-Tiny 占用分類，結合幾何影像處理。
2. **2D 地圖**：透過單應性轉換對應影像與平面座標，呈現停車格位置與狀態。
3. **路線規劃**：在共同的停車場地圖上比較傳統 A* 與 Neural A*，規劃入口到所選空位入口點的路線。
4. **操作介面**：選擇空位、顯示路線，並處理車位狀態變更或無法到達等情況。

初期以 Blender 模擬的單層停車場、固定攝影機與預先定義的車道網路為範圍；車輛定位、動態避障與自動停車不在初期範圍。計畫書仍在修訂，其中部分段落保留了傳統視覺與 Dijkstra 的早期描述，與深度學習及 A* 比較的章節尚待小組統一。

## 目前進度

| 內容 | 狀態 |
| --- | --- |
| [Neural A* 停車網格實驗](experiments/neural-astar/README.md) | 已有初步訓練與結果檢視程式，用於確認流程可執行 |
| 停車格辨識、2D 地圖、完整路線規劃與介面 | 計畫中，尚未在此 repository 實作 |

Neural A* 實驗對應計畫書中規劃的路徑搜尋研究，目前仍是初步流程測試，結果不能代表完整系統效能。

## 專案結構

```text
.
├── README.md                 # 計畫概覽與合作方式
├── experiments/
│   └── neural-astar/         # 現有的停車網格探索實驗
└── .gitignore                # 排除快取、環境與訓練輸出
```

其他組員可依功能或實驗在 `experiments/` 新增資料夾，並附上 README，說明用途、依賴套件、資料來源及執行方式。等模組介面確定後，再共同規劃整合程式的位置。

## 開始使用

接受 repository 邀請後，在終端機下載專案：

```bash
git clone https://github.com/YuShen-H/vision-based-parking-guidance.git
cd vision-based-parking-guidance
```

目前可執行的程式及安裝步驟請參考 [Neural A* 實驗說明](experiments/neural-astar/README.md)。

## 合作方式

1. 開始工作前，先更新本機 `main`：`git switch main`、`git pull`。
2. 為工作建立分支，例如 `git switch -c feature/occupancy-detection`。
3. 完成後提交並推送分支，在 GitHub 開啟 Pull request，說明修改內容及測試方式。
4. 邀請組員檢查，確認後合併至 `main`；下次開始前再次更新 `main`。

請避免提交個人環境、密碼及大型資料集或模型檔；資料來源與取得方式可記錄在各模組 README。`outputs/` 是可重新產生的訓練輸出，預設不納入版本控制。

## 參考來源

- [Neural A* 官方實作](https://github.com/omron-sinicx/neural-astar)：現有探索實驗使用的上游程式與授權資訊，詳見實驗說明。
- 計畫方向整理自小組目前修訂中的 `proposal_group05.docx`。計畫內容及分工可隨小組討論更新。
