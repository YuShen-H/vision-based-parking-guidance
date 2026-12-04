# Blender 停車場模擬

`blender_parking_lot_v1/` 至 `blender_parking_lot_v3/` 整理了不同格線配置、固定相機、輸出標註及占用場景增廣程式。大量渲染圖和原始 Blender 檔保留在[場景來源分支](https://github.com/YuShen-H/vision-based-parking-guidance/tree/feature/blender-simulation)。部分程式需以來源分支的場景檔作為起點。

## 重建 Lot 4 範例

在 repository 根目錄使用 Blender 5.3 執行。輸出包含四張相機圖、投影資料、車格四角及有向車道圖。

```powershell
blender --background --factory-startup --python-exit-code 1 --python blender_simulation/blender_parking_lot_v4_all_in_one_fixed.py -- --output-dir outputs/lot4-source --hide-example-route
```

已匯出的範例位於 [samples/lot4](../samples/lot4)。使用自己的匯出資料時，執行 [Lot 4 整合](../parking_guidance/README.md) 並加上 `--scene outputs/lot4-source`。
