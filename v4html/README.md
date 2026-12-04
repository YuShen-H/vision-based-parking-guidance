# 中大停車導引

用 Chrome 或 Edge 開啟 [index.html](index.html) 即可離線操作 V3-1。新版以全畫面深色地圖和浮動面板顯示路線，開啟時示範推薦靠近東側建築的空位。使用「推薦依據」選擇條件，再按「推薦車位」就會選取車格並顯示行車路線。也可從地圖或下拉選單手動選格。[V3 推薦版](v3.html)、[V2 示意圖](v2.html) 和 [V1 實景版](v1.html) 都有獨立入口。

## 智慧車位推薦

- **行車路徑最短**按 A* 沿單向車道規劃的總長排序。
- **最靠近停車場入口**按西側示範起點至車格中心的直線距離排序。
- **最靠近指定建築**按車格中心至所選建築入口的直線距離排序。地圖常駐顯示北、東、西側建築入口，使用此條件時會強調選定的示意入口。

三種條件皆從目前辨識為空位且可到達的車格中挑選。距離同分時優先選行車路線較短者，再依車格編號排序。建築入口的距離為圖面像素，使用直線估計。V3-1 的行車秒數以每秒 50 圖面像素估算。

## 影像與辨識

- [04 俯視底圖](assets/bev.png) 是雙視角融合與黑角修正版，尺寸為 1826 × 1164。
- [隊友提供的標註](assets/detections.png) 是原檔 `001_front-rear-04-bev.png`，共 39 格，標為空位 11 格、已占用 28 格。`site-data.js` 記錄從繪製線條復原的四角座標、狀態與兩張圖的 SHA-256。
- 車道依俯視圖中的箭頭與車格開口手動建立。起點、東側轉接與迴轉空間屬於展示配置。距離為俯視圖像素。實地行駛須依現場標誌、路況與實測尺度。
- 本版整合已輸出的融合圖和辨識結果，可離線規劃 A* 路線。V1 可透過「檢視隊友標註」核對來源。

## 更新占用快照

在畫面按「匯入辨識 JSON」。可匯入隊友模型的單張 `predictions.json`（含一筆 `{image, slots}` 的陣列），也可直接提供帶 `slots` 的物件。請使用同一張 1826 × 1164 俯視圖的座標（左上原點，向右為 x、向下為 y），每格含 `quad` 四角與 `occupancy`。匯入只在目前頁面生效，可用「還原原始標註」復原。

```json
{
  "width": 1826,
  "height": 1164,
  "slots": [
    {
      "quad": [[280, 80], [372, 80], [375, 226], [280, 226]],
      "occupancy": "empty"
    }
  ]
}
```

狀態接受 `empty`、`occupied`、`unknown`。以四邊形 IoU 對應既有車格。漏檢、缺少占用分類、結果矛盾或重疊有歧義時顯示為未知。辨識檔只更新占用狀態，固定場地的車格幾何和車道仍沿用同一份校正。

## 即時車位同步與改道

V3-1 的「模擬占用車格」預設跟隨目前目的車格，也可從展示快照的空位中另選一格。按「開始模擬占用」後，約 2.5 秒會播放停入動畫。只有目前目的車格被占用時，系統才依推薦條件改道。如果手動選 C07 作為目的地，使用「行車路徑最短」時，會先模擬 C07 被占用，再改導至 N01。若當前路線仍可用，地圖會維持原目的地。

直接開啟網頁時可使用本機事件重播。若要讓同一瀏覽器的兩個分頁同步，先在本資料夾執行 `python -m http.server 8080 --bind 127.0.0.1`，兩個分頁都開啟 `http://127.0.0.1:8080/`。按「結束演示」可回到原始快照。

### Azure 部署

Azure Functions 提供同一個網域的展示頁與車位 API。Azure Blob Storage 保存最新快照，Azure Web PubSub 通知各裝置讀取新版本。推播暫時中斷時，網頁每 15 秒查詢快照，並嘗試重新連線。展示快照會標示資料來源與更新時間。

使用已登入的 Azure CLI、Azure Functions Core Tools v4 與 Node.js 22。在有 Azure 資源使用權限的訂閱中建立 Flex Consumption Function App、Storage Account 及 Web PubSub。以下是自本資料夾執行的 PowerShell 範例。先將名稱改成自己的名稱，並確認訂閱與資源區域。Functions 和 Storage 的實際用量依訂閱計費。 [Functions 建立與發佈](https://learn.microsoft.com/en-us/azure/azure-functions/flex-consumption-how-to) · [Web PubSub 建立方式](https://learn.microsoft.com/en-us/azure/azure-web-pubsub/quickstart-use-sdk)

```powershell
$group = "ncu-parking-demo"
$region = "eastasia"
$function = "<unique-function-app-name>"
$storage = "<uniquelowercasestoragename>"
$pubsub = "<unique-web-pubsub-name>"

az account show
az functionapp list-flexconsumption-locations --output table
az group create --name $group --location $region
az storage account create --name $storage --resource-group $group --location $region --sku Standard_LRS
az functionapp create --name $function --resource-group $group --storage-account $storage --flexconsumption-location $region --runtime node --runtime-version 22
az webpubsub create --name $pubsub --resource-group $group --location $region --sku Free_F1
$pubsubConnection = az webpubsub key show --name $pubsub --resource-group $group --query primaryConnectionString --output tsv
az functionapp config appsettings set --name $function --resource-group $group --settings "PARKING_WEB_PUBSUB_CONNECTION=$pubsubConnection" --output none
Remove-Variable pubsubConnection
npm ci
func azure functionapp publish $function
$hostName = az functionapp show --name $function --resource-group $group --query defaultHostName --output tsv
"https://$hostName/api/demo/index.html"
```

快照預設使用 Function App 的 `AzureWebJobsStorage` 連線字串。若該設定採受控識別或另有儲存帳戶，可為程式設定用於存取快照的 `PARKING_STORAGE_CONNECTION` 連線字串。Storage 容器在首次寫入時建立。

在 Azure Portal 的 `publishParkingState` 函式頁取得該函式的金鑰。操作端首次按「開始模擬占用」時，網頁會顯示「Azure 操作金鑰」欄位。填入金鑰後再按播放，開啟同一網址的觀眾即可接收初始車位與車位占用兩次更新。

### 接上車位辨識

辨識端把同場地的單張 `predictions.json` 包在 `predictions` 欄位並發送到 `POST /api/parking/update`。以 `x-functions-key` 傳入函式金鑰。請把 `observedAt` 填成影像真正的採集時間（Unix 毫秒）。原始影像可留在辨識端。未配對的車格維持未知，最後一次辨識超過 120 秒時，地圖會暫停推薦。

```powershell
$parkingPayload = @{
    action = "recognition"
    observedAt = $capturedAtUnixMs
    predictions = Get-Content -LiteralPath "predictions.json" -Raw -Encoding UTF8 | ConvertFrom-Json -NoEnumerate
} | ConvertTo-Json -Depth 30 -Compress
Invoke-RestMethod -Uri "https://$hostName/api/parking/update" -Method Post `
    -Headers @{ "x-functions-key" = $publishKey } -ContentType "application/json; charset=utf-8" `
    -Body ([System.Text.Encoding]::UTF8.GetBytes($parkingPayload))
```

## 驗證

在此資料夾執行 `node verify.cjs`。驗證影像雜湊、39 格載入、11 個空位的導引、車道方向與禁行區，並用 Bellman–Ford 核對 A* 的最短距離。另檢查展示改道與辨識資料過期時的行為。

`layout.js` 由車格四角與車道節點建立有向圖，`routing.js` 執行 A*，`snapshot.js` 對應辨識結果，`app.js` 管理地圖與操作。
