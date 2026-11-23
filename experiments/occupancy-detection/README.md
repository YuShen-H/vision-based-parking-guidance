# 停車格與占用辨識

`predict_multitask_unet.py` 以 MultiTask U-Net 定位原圖中的車位四角，並可用 ConvNeXt-Tiny 判定空位或占用。從 repository 根目錄安裝 `requirements-detector.txt`，並向模型訓練者取得兩個權重檔。

```powershell
python experiments/occupancy-detection/predict_multitask_unet.py `
  --images samples/lot4/Parking_Cam_Front_Left.png `
  --model path/to/best_multitask_unet.pt `
  --convnext path/to/convnext_tiny.pt `
  --out outputs/detector
```

`--images` 可接受多張原圖。輸出包含疊合車位框、中心點熱圖、`predictions.json` 和 `evaluation.json`。推論座標以原圖左上為原點，`S1` 等 ID 是單張影像內的編號。整合程式會重新對應場景 ID。若未提供 ConvNeXt 權重，占用欄位為空。

重新訓練 U-Net 時需要 `prepared/manifest.csv`、COCO 標註和資料切分 JSON，以 `python experiments/occupancy-detection/train_multitask_unet.py --help` 查看參數。資料與模型權重由訓練端提供。
