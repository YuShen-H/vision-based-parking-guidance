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

## 隊友的實拍與 Blender 實驗

- [實拍 U-Net 訓練與推論](../Real_world_detection)保留各自的訓練／推論入口，以及評估摘要。
- [Blender 微調程式](../Blender_finetuned/blender_parking_finetune.py)附訓練設定與指標。這裡的微調目標是停車格辨識。
- [Scene 1–5 推論樣本](../parking_test_result/predictions.json)及 [50 場景推論樣本](../../scene04-navigation/all-50/inputs/predictions.json)提供離線車位狀態。
- [占用辨識來源分支](https://github.com/YuShen-H/vision-based-parking-guidance/tree/feature/occupancy-detection)保存完整樣本和權重。分支的 [即時介面原型](../../v4html/README.md)另有部署方式。
