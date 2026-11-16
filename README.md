# 停車場 Neural A*：第一次訓練

此專案以 [Neural A* 官方實作](https://github.com/omron-sinicx/neural-astar) 的 CNN 與 Differentiable A* 為模型，以程式合成停車場網格，使用傳統 A* 產生專家路徑，再以搜尋歷史和專家路徑間的 L1 loss 訓練。這是確認環境和訓練流程可執行的初步實驗，不是正式的論文重現或真實停車場效能評估。

## 執行方式（Windows PowerShell）

```powershell
cd 'C:\Users\johnn\Desktop\master\computer vision\Neural'
& '.\env\python.exe' .\train.py
& '.\env\python.exe' .\inspect_result.py
```

預設產生 100 筆訓練資料與 20 筆驗證資料、16×16 網格、batch size 4、訓練 1 epoch；有 CUDA 時自動使用 GPU。可用 `& '.\env\python.exe' .\train.py --help` 查看參數，例如 `--epochs 3 --batch-size 4 --train-count 200`。每次執行會覆寫 `outputs` 下同名檔案，需要保留的實驗請先自行複製。

`env` 是使用 Conda 建立的獨立環境（Python 3.10），可直接使用上述路徑執行，無須啟動 base。此電腦既有 `conda.bat`／`conda.exe` 的啟動器目前有錯誤，但 base 的 Python 模組 `C:\Users\johnn\Anaconda3\python.exe -m conda` 可運作；本專案不修改原安裝。新環境透過 pip 安裝 PyTorch 2.5.1 + CUDA 12.4 及 `requirements.txt`。

## 輸出

- `outputs/train.npz`、`outputs/val.npz`：每筆的地圖、起點、終點與 A* 專家路徑；1 表示可通行，0 表示障礙物。
- `outputs/model.pt`：訓練好的模型參數及設定。
- `outputs/metrics.json`：訓練和驗證 loss、使用裝置及每個 epoch 時間。
- `outputs/example.png`、`outputs/example.json`：單筆驗證範例的視覺化及路徑檢查；這不是整體成功率。

訓練集與驗證集使用不同亂數種子生成；目前生成器只提供簡化的停車格、車道和障礙物。正式測試時應另外建立獨立且具有不同佈局的測試集，確認沒有重複場景，再統計成功率、路徑長度、搜尋節點及規劃時間。單一 smoke test 不能證明泛化能力或優於 A*。

官方實作使用八方向移動、斜向和水平／垂直移動均為一步，且允許通過障礙物角落；專家 A* 以相同規則產生最短路徑。這只是網格上的簡化假設，不代表車輛寬度、轉彎半徑或實際可行軌跡。

## 上游來源

`neural-astar-upstream/` 複製官方專案 `minimal` 分支的 Python 原始碼與 LICENSE，版本 `473edbbd7d20df3e2440b55989f87e720be2d06e`。為減少首次安裝套件，僅將 `segmentation_models_pytorch` 的 import 移到 Unet 使用時才載入；目前訓練使用 CNN，不需要 Unet。`train.py` 與 `inspect_result.py` 是本專案另外建立的資料及執行流程。
