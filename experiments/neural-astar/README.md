# Neural A* 停車網格實驗

此實驗合成簡化停車場網格，以傳統 A* 產生專家路徑，再訓練 Neural A* 的 CNN 與 Differentiable A*。目的是確認環境與訓練流程可執行，並非正式論文重現或真實停車場效能評估。此實驗支援計畫書中 A* 與 Neural A* 的比較方向，距離完整評估仍有後續工作。

## 安裝與執行

建議使用 Python 3.10，在 repository 根目錄執行：

```powershell
cd experiments/neural-astar
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch
python -m pip install -r requirements.txt
python train.py
python inspect_result.py
```

PyTorch 安裝版本與 CUDA 支援取決於個人環境；上述指令可先用於基本安裝。預設使用可用的 CUDA，否則使用 CPU。可透過 `python train.py --help` 查看選項，例如 `--epochs 3 --batch-size 4 --train-count 200`。

預設產生 100 筆訓練資料與 20 筆驗證資料，使用 16×16 網格、batch size 4、訓練 1 epoch。

## 輸出與限制

結果儲存於本資料夾的 `outputs/`，不會提交到 Git：

- `train.npz`、`val.npz`：地圖、起點、終點與 A* 專家路徑。
- `model.pt`：模型參數與設定；`metrics.json`：訓練及驗證 loss、裝置與時間。
- `example.png`、`example.json`：單筆驗證範例的視覺化與路徑檢查。

每次執行會覆寫同名輸出，需保留的結果請另行備份。訓練與驗證使用不同亂數種子，但單筆範例不代表整體成功率；正式評估仍需獨立測試集及成功率、路徑長度、搜尋節點和規劃時間等指標。

此網格允許八方向移動、斜向與直向皆為一步，且允許通過障礙物角落；專家 A* 採相同規則。此簡化模型不包含車輛寬度、轉彎半徑或實際可行軌跡。

## 上游來源

`neural-astar-upstream/` 包含 [Neural A* 官方專案](https://github.com/omron-sinicx/neural-astar) `minimal` 分支的 Python 原始碼與 LICENSE，版本為 `473edbbd7d20df3e2440b55989f87e720be2d06e`。本專案資料夾將 `segmentation_models_pytorch` 延遲到使用 Unet 時載入，並允許 Lot 4 推論時傳入有向車道連線。`train.py` 和 `inspect_result.py` 仍以原有八鄰網格執行。

`compare_lot_routes.py` 將場景節點映射到格網供現有模型讀取，並保留車道的有向連線及各節點的獨立身分。A* 以場景邊權重計算距離，Neural A* 沿相同連線使用模型的成本圖。整合以相同場景距離與搜尋節點數呈現兩條路線。合成網格的 checkpoint 可用於流程測試，正式結果需在選定的場景與起終點驗證。
