# 智慧停車導引｜競賽展示影片

[正式成片](parking_demo.mp4) 為 1920 × 1080，H.264，30 FPS，共 1350 幀、45 秒。另附 960 × 540 的[同版預覽](preview.mp4)。素材取自實拍、既有融合成果及原始網站錄影。原創器樂配樂以 128 BPM 的四拍鼓組、切分低音和短音合成器編成，24 小節對應整支影片。

[標題時間表與操作片段](storyboard.md) · [成片抽幀](evidence/parking_demo-frames.jpg) · [轉場連續抽幀](evidence/transition-frames.jpg) · [FFprobe 驗證](evidence/parking_demo-ffprobe.json)

## 素材與剪輯

- 校園地圖沿用第一版保存的 GeoJSON。Three.js 正交投影提供幾何座標，Canvas 依相同時間軸繪製。地圖署名於片中地圖畫面的右下角。© OpenStreetMap contributors，資料採 ODbL 1.0。[地圖來源與授權](https://www.openstreetmap.org/copyright)
- 如需重做車牌遮罩，請使用內部留存的 `source/front.png` 和 `source/rear.png`。`source/bev.png`、`source/detections.png` 及 `source/site-data.js` 取自 ncu 分支 93854b8；站內圖片路徑為 ncu-parking-guidance/assets，程式與快照資料在其上一層。[專案首頁原始碼](https://github.com/YuShen-H/vision-based-parking-guidance/blob/93854b84552cba6485bbe481c75440a997c78c59/ncu-parking-guidance/index.html)
- 兩個實拍視角取自已遮蔽近景車牌的照片。17.47 秒起的融合畫面使用 `assets/ncu-bev-rectangle.png`，已完成的辨識畫面使用配對的 `assets/ncu-bev-detections.png`。兩圖共用相同的 1778 × 1125 像素座標。22.78–24.72 秒的剪輯動畫依 `assets/ncu-bev-predictions.json` 的車格四角分組描亮，接著顯現原圖的框線與編號。27.59 秒後，車格按相同 ID 銜接網站畫面。
- `source/operation.mov` 是使用者原檔的副本。成片的網站畫面均從此檔剪出。網站版本、原游標、操作結果、黃色路線與「離線快照」沿用原片。39 格、11 格可用、28 格占用依據 site-data.js。42 秒後銜接剪輯末幀，同一視窗持續拉遠。28–42 秒的操作使用固定視窗位置及倍率。web-camera.js 控制 42 秒起的片尾拉遠。
- 時間軸以 [storyboard.md](storyboard.md) 為準。分享時可以使用 [preview.mp4](preview.mp4)。

## 重渲染

在本資料夾使用 PowerShell。安裝 Node.js、Chrome 或 Edge，Python 需 Pillow。已附可直接使用的渲染素材，只有更換來源照片、遮罩或剪輯點時才需再次執行 prepare.py。

```powershell
npm ci
python -m pip install pillow numpy
$node = ".\node_modules\node\bin\node.exe"
python scripts/score.py
& $node scripts/render.cjs final
python scripts/verify.py parking_demo.mp4
& $node scripts/render.cjs preview
python scripts/verify.py preview.mp4
```

需要重建素材時使用 `python scripts/prepare.py`，並提供原始相機照片。程式會執行剪接、遮罩、模糊與編碼。

`composition.js` 管理七幕畫面及 GSAP 播放時間，`style.css` 管理構圖與影片視窗，`scripts/build.cjs` 組裝離線 HTML，`scripts/render.cjs` 以 HyperFrames 0.9.107 逐格渲染。`scripts/verify.py` 完整解碼、核對畫幅與幀數、檢測黑畫面，並比對網站畫面與原始 MOV 的對應時間。[HyperFrames 官方文件](https://hyperframes.app/docs/1-startup/2-quickstart)

