# 視覺式停車導引系統

**Vision-Based Parking Guidance** 把固定相機影像投影並融合成 RGB 俯視圖，將車格定位與占用結果對應到 2D 地圖，再沿車道規劃前往空位的路線。

**第 05 組｜黃御珅、陸薏如、蔡咏學**

## 正式網站

下載專案後，用 Chrome 或 Edge 開啟 [中大停車導引｜index.html](ncu-parking-guidance/index.html)。可以按最短行車路徑、距離入口或距離指定建築推薦車位，也可以在地圖上選格。網站使用 1778 × 1125 的實拍 RGB 俯視圖，以及 39 格的離線辨識快照，其中 11 格空位、28 格占用。[操作與車位資料說明](ncu-parking-guidance/README.md)

```bash
git clone https://github.com/YuShen-H/vision-based-parking-guidance.git
cd vision-based-parking-guidance
```

## 展示與實驗

| 成果 | 內容 |
| --- | --- |
| [競賽展示影片](demo-video2/README.md) | 45 秒成片、同版預覽與可重渲染的剪輯專案。 |
| [Blender 50 場景展示](scene04-navigation/all-50/dist/index.html) | 離線切換不同占用等級的場景，比較傳統 A* 和 Neural A* 的路線。 |
| [多相機 RGB 俯視融合](experiments/parking-bev/README.md) | 影像校正、拼接、接縫處理與 Scene 1–5 展示，檢視車格線、道路標線及車頂外觀。 |
| [停車格定位與占用辨識](experiments/occupancy-detection/README.md) | MultiTask U-Net、ConvNeXt-Tiny、推論 JSON 格式與隊友的實拍／Blender 版本。 |
| [Blender 場景與相機匯出](blender_simulation/README.md) | 場景產生程式、車道圖、相機資訊及 Lot 4 小型範例。 |
| [Neural A* 網格實驗](experiments/neural-astar/README.md) | 合成網格訓練與路徑比較程式。 |

## Blender 路徑比較

50 個場景共有 2,135 次空位候選，兩個規劃器都產生符合車道方向的路線。A* 全數為最短路線，Neural A* 平均少擴展 21.61% 的節點，路線平均長 12.47%。候選中有 28 次經 Blender 真值核對實際有車。詳細數字、評估口徑與逐筆資料見[路徑規劃成果](scene04-navigation/all-50/README.md)。

## 重現方式

- **Lot 4 整合**：使用 `samples/lot4/` 的四相機範例，搭配同一組影像的辨識 JSON，或提供模型權重執行推論。[執行指令](parking_guidance/README.md)
- **50 場景評估**：使用已保存的融合圖、辨識結果、Blender 標註與小型 Neural A* checkpoint。[重建步驟](scene04-navigation/README.md)
- **訓練資料與權重**：各實驗 README 記錄輸入格式及來源。訓練輸出請存入 `outputs/` 或各實驗的 `runs/`。

## 合作方式

從最新的 main 建立功能分支，完成後以 Pull Request 說明變更、資料來源與測試方法。合併後請更新本機 main，再開始下一項工作。
