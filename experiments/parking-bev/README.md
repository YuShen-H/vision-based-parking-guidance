# 多視角停車場俯視圖

每組固定攝影機的 PNG 轉成同一張 2D 俯視圖。第 1 組使用八個視角，第 2 至 4 組各使用四個視角。第 1 組以 Blender 相機參數建立初始投影，再用八張原始照片估計相機間的對齊修正。輸出的正反向單應性矩陣可把地面標註投影到圖上，也能把圖上的區域投回原影像。

## 執行

在 `experiments/parking-bev` 使用 Python 3.10 或更新版本。`$dataset` 指向包含 `1`、`2`、`3`、`4` 子資料夾的原圖目錄。

```powershell
$dataset = 'path/to/parking lot'
python -m pip install -r requirements.txt
python build_map.py $dataset --lots 2 3 4
```

第 1 組需要 LoFTR，在已有 PyTorch 2.5 或更新版本的環境再執行以下指令。程式在 CUDA 可用時使用 GPU，否則使用 CPU。 [LoFTR 官方實作](https://github.com/zju3dv/LoFTR) · [Kornia 權重](https://huggingface.co/kornia/loftr)

```powershell
python -m pip install kornia==0.8.2
New-Item -ItemType Directory -Force outputs | Out-Null
curl.exe -fL -o outputs/loftr_outdoor.ckpt https://huggingface.co/kornia/loftr/resolve/main/loftr_outdoor.ckpt
python build_map.py $dataset --checkpoint outputs/loftr_outdoor.ckpt
```

主程式接受 `--lots 1 4` 和 `--output <目錄>`。校正點採用原圖像素座標，適用於目前的 1280×720 影像。若攝影機移動或影像被裁切，需更新該組 `lot-N.json` 的相機設定。

## 影像校正

第 1 組從 Blender 生成腳本取得相機位置、朝向、焦距和地面範圍。初始投影採用 36 mm 感光元件寬度、中心主點與平坦地面。融合輸入是八張 RGB 照片和這些相機初值。

LoFTR 在重疊的俯視區域配對，前後向光流檢查排除不一致的配對。程式用其餘區塊的位移同時解八台相機的平移修正，並保留部分區塊驗證。相機配對必須把八個視角連起來，且保留區塊的對齊誤差通過檢查，才會輸出第 1 組的融合圖。標記的斑馬線點只用於核對輸出。

`lot-1-map.json` 同時記錄初始矩陣 `prior_camera_to_map`、最終矩陣 `camera_to_map`、影像區塊驗證 `image_registration` 與人工核對 `manual_landmark_alignment`。誤差單位是俯視圖像素。

第 2 組用可見外緣和中央斑馬線建立近似矩形。第 3 組用地面消失點及中央斑馬線校正並保留不規則外輪廓。第 4 組用矩形外緣，包含延長可見邊求得的畫面外角點。

## 第 1 組接縫測試

在本資料夾執行下列指令，會顯示 PowerShell 進度和預覽視窗。預覽依序顯示地面投影、相機配對、接縫搜尋與最後的前後對照。關閉預覽可回到 PowerShell。

```powershell
python -u build_map.py $dataset --lots 1 --checkpoint outputs/loftr_outdoor.ckpt --seams --visualize --output outputs/seam-test
```

程式用重疊區的 RGB 差異與 Graph Cut 移動相機接縫，並沿用地面轉換矩陣。輸出資料夾內的 `lot-1-original-mosaic.png` 是原拼接，`lot-1-seam-overlay.png` 的黃線標出新接縫，`lot-1-mosaic.png` 是新拼接。 `lot-1-map.json` 的 `seam_optimization` 記錄接縫兩側可互相比較時的 RGB 差異。

## 輸出

- `lot-N-mosaic.png` 是拼接後的俯視圖。重疊區選有效解析度較高的相機。車體高於地面，接縫可能切到車頂，部分斑馬線也仍有殘差。
- `lot-N-map.json` 有每台相機的 `camera_to_map` 和 `map_to_camera`、場地輪廓、覆蓋統計及微調紀錄。矩陣作用於齊次座標 `[x, y, 1]`，最後要除以第三個分量。所有座標使用像素，原點在左上。
- `lot-N-coverage.png` 是單通道的覆蓋數值圖。`0` 代表場地內沒有畫面，正整數是該像素的覆蓋相機數，`255` 代表場地外。覆蓋僅來自相機視野與場地輪廓的交集。

## Scene 1–5 與 50 場景成果

[Scene 1–5](results/scene1-5)收錄 00 至 04 的融合圖。[04 版角落修補對照](results/scene1-5/corners-before-after.png)可檢視邊角標線的連續性和車頂殘影。[融合圖與正射圖的配對比較](results/scene1-5/verified-comparison/scene1-5-comparison.png)附指標摘要及逐場景數據。

[fusion/](fusion) 收錄 RGB 融合、車頂修補及 04 批次實驗的程式。執行 04 批次前請備妥原相機資料、既有的 Scene 1–5 校正資料，以及 XFeat 官方實作與權重。以 `python experiments/parking-bev/fusion/run_scene04_batch.py --help` 檢查輸入。車位辨識權重由[占用辨識實驗](../occupancy-detection/README.md)提供。

[50 場景路徑展示](../../scene04-navigation/all-50/README.md)附 L1 至 L5 的 50 張 04 融合底圖，以及辨識快照、車道圖與評估結果。
