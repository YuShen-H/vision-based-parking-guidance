# Blender Lot 4 整合

專案附有四相機影像、投影資料、有向車道與車格標註。整合程式將定位結果投影到俯視圖，再依場景車格 ID 對應占用狀態。使用同一組影像的推論 JSON，或提供 U-Net 和 ConvNeXt-Tiny 權重執行推論。

在 repository 根目錄執行。

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-detector.txt
.\.venv\Scripts\python.exe -m parking_guidance --predictions path/to/predictions.json --neural-astar-model scene04-navigation/validation/neural-astar-model.pt
```

可將 `--predictions` 換成 `--model path/to/best_multitask_unet.pt --convnext path/to/convnext_tiny.pt`。支援 `--slot R01_S01` 指定車位，及 `--output outputs/my-lot4` 指定輸出資料夾。車格無法配對、信心不足或分類衝突會顯示為未知。程式在有已確認的占用分類時才產生成果頁。

- [停車格與占用辨識格式](../experiments/occupancy-detection/README.md)
- [Blender 場景與範例輸入](../blender_simulation/README.md)
