# NDLOCR-Lite システム構成詳細

本ドキュメントでは、NDLOCR-Liteのシステム全体の構成を解説しています。

モデルの技術的な解説（アーキテクチャ・論文情報・学習方法等）については [MODEL_GUIDE.md](MODEL_GUIDE.md) を参照してください。

## 1. システム概要

NDLOCR-Liteは、国立国会図書館（NDL）が開発した軽量OCR（光学文字認識）システムです。GPUを必要とせず、一般的なノートPC上でCPUのみで動作する設計となっています。図書や雑誌などの資料のデジタル化画像からテキストデータを生成します。

動作確認環境: Windows 11、macOS (Apple M4, Sequoia)、Linux (Ubuntu 22.04)

---

## 2. 全体アーキテクチャ

```
┌──────────────────────────────────────────────────────────────┐
│                     NDLOCR-Lite システム                      │
├──────────────┬───────────────────────────────────────────────┤
│  入力        │  画像ファイル (jpg, png, tiff, jp2, bmp)      │
│              │  PDF → 画像変換 (pypdfium2)                   │
│              │  画面キャプチャ (PIL ImageGrab)                │
├──────────────┼───────────────────────────────────────────────┤
│              │                                               │
│  処理        │  ①レイアウト認識 (DEIM)                       │
│  パイプライン│       ↓                                       │
│              │  ②読み順整序 (XY-Cut)                         │
│              │       ↓                                       │
│              │  ③文字列認識 (PARSeq カスケード)              │
│              │                                               │
├──────────────┼───────────────────────────────────────────────┤
│  出力        │  XML / JSON / TXT / TEI / PDF                 │
└──────────────┴───────────────────────────────────────────────┘
```

---

## 3. ディレクトリ構造

```
NDLOCR-Lite/
├── pyproject.toml              # パッケージ定義・依存関係
├── requirements.txt            # pip依存パッケージ一覧
├── userconf.yaml               # GUI用ユーザー設定ファイル
│
├── src/                        # コアOCRエンジン
│   ├── ocr.py                  # CLIエントリーポイント・メインパイプライン
│   ├── deim.py                 # レイアウト検出モジュール (DEIMクラス)
│   ├── parseq.py               # 文字認識モジュール (PARSEQクラス)
│   ├── ndl_parser.py           # NDL XML解析・カテゴリ定義
│   ├── tablerecog.py           # 表構造認識モジュール
│   │
│   ├── config/                 # 設定ファイル
│   │   ├── ndl.yaml            # 検出クラス定義 (17クラス)
│   │   ├── NDLmoji.yaml        # 文字認識 文字セット定義 (数千文字)
│   │   └── ops.py              # 表認識オプション定義
│   │
│   ├── model/                  # ONNXモデルファイル
│   │   ├── deim-s-1024x1024.onnx                           # レイアウト検出モデル
│   │   ├── parseq-ndl-16x256-30-tiny-192epoch-tegaki3.onnx  # 文字認識 (短文用,最大30文字)
│   │   ├── parseq-ndl-16x384-50-tiny-146epoch-tegaki2.onnx  # 文字認識 (中文用,最大50文字)
│   │   └── parseq-ndl-16x768-100-tiny-165epoch-tegaki2.onnx # 文字認識 (長文用,最大100文字)
│   │
│   ├── reading_order/          # 読み順整序モジュール
│   │   ├── xy_cut/             # XY-Cutアルゴリズム
│   │   │   ├── block_xy_cut.py # ブロック分割・再帰的XY-Cut
│   │   │   └── eval.py         # XML上の読み順並び替え
│   │   ├── order/              # 行・ブロック順序制御
│   │   │   ├── reorder.py      # 行ソート（縦書き/横書き判定含む）
│   │   │   ├── smooth_order.py # 順序の平滑化
│   │   │   ├── warichu_block.py# 割注ブロック処理
│   │   │   ├── parse_xml.py    # XML解析
│   │   │   └── wrap_dataset.py # データセットラッパー
│   │   └── utils/              # ユーティリティ
│   │       ├── file.py         # ファイル操作
│   │       ├── logger.py       # ロガー
│   │       ├── time.py         # 計測
│   │       └── xml.py          # XML操作
│   │
│   └── tools/
│       └── ndlkoten2tei.py     # OCR結果→TEI-XML変換ツール
│
├── ndlocr-lite-gui/            # GUIアプリケーション（Flet製）
│   ├── main.py                 # GUIエントリーポイント
│   ├── pyproject.toml          # GUI用パッケージ定義
│   ├── assets/                 # アイコン等アセット
│   └── uicomponent/
│       └── localelabel.py      # 多言語対応ラベル (ja/en)
│
├── resource/                   # サンプルデータ・デモ用素材
├── tmpdir/                     # OCR出力例 (json/xml/txt)
└── train/                      # 学習・モデル変換コード (開発者向け)
    ├── deimv2code/             # DEIMv2モデル学習コード
    └── parseqcode/             # PARSeqモデル学習・ONNX変換コード
```

---

## 4. コアモジュール詳細

### 4.1 レイアウト認識 — `src/deim.py` (DEIMクラス)

> モデルのアーキテクチャ・論文情報・カスケード方式・学習手順等の詳細は [MODEL_GUIDE.md](MODEL_GUIDE.md) を参照してください。

**役割**: 入力画像からテキスト行・ブロック等のレイアウト要素を検出する。

**モデル**: DEIMv2 (DINOv3ベース) — `deim-s-1024x1024.onnx`

**処理フロー**:
1. **前処理** (`preprocess`): 入力画像をパディングして正方形にし、1024x1024にリサイズ。ImageNet正規化を適用。
2. **推論**: ONNX Runtimeでモデル推論。出力はクラスID、バウンディングボックス、信頼度スコア、予測文字数。
3. **後処理** (`postprocess`): 信頼度閾値によるフィルタリング、座標の元画像スケールへの変換。

**検出クラス** (17種、`config/ndl.yaml`で定義):

| ID | クラス名 | 説明 |
|----|---------|------|
| 0 | text_block | 本文ブロック |
| 1 | line_main | 本文行 |
| 2 | line_caption | キャプション行 |
| 3 | line_ad | 広告文字行 |
| 4 | line_note | 割注行 |
| 5 | line_note_tochu | 頭注行 |
| 6 | block_fig | 図版ブロック |
| 7 | block_ad | 広告ブロック |
| 8 | block_pillar | 柱ブロック |
| 9 | block_folio | ノンブルブロック |
| 10 | block_rubi | ルビブロック |
| 11 | block_chart | 組織図ブロック |
| 12 | block_eqn | 数式ブロック |
| 13 | block_cfm | 化学式ブロック |
| 14 | block_eng | 欧文ブロック |
| 15 | block_table | 表組ブロック |
| 16 | line_title | タイトル本文行 |

**パラメータ**:
- `--det-score-threshold`: スコア閾値 (デフォルト: 0.2)
- `--det-conf-threshold`: 信頼度閾値 (デフォルト: 0.25)
- `--det-iou-threshold`: IoU閾値 (デフォルト: 0.2)

---

### 4.2 文字列認識 — `src/parseq.py` (PARSEQクラス)

**役割**: 検出された各テキスト行画像から文字列を認識する。

**モデル**: PARSeq (Permuted Autoregressive Sequence Model)

**カスケード認識方式** (`process_cascade`関数):

文字列の長さに応じて3段階のモデルを使い分けることで、精度と速度を両立する。

```
入力: テキスト行画像群
  │
  ├─ 予測文字数≒短い (pred_char_cnt==3)
  │   → recognizer30 (16x256, 最大30文字) で推論
  │       ├─ 結果25文字未満 → 確定
  │       └─ 結果25文字以上 → recognizer50へ送る
  │
  ├─ 予測文字数≒中程度 (pred_char_cnt==2)
  │   → recognizer50 (16x384, 最大50文字) で推論
  │       ├─ 結果45文字未満 → 確定
  │       └─ 結果45文字以上 → recognizer100へ送る
  │
  └─ その他
      → recognizer100 (16x768, 最大100文字) で推論
          └─ 結果確定
```

**認識文字セット**: `config/NDLmoji.yaml`で定義された約7,000文字
（ASCII、ギリシャ文字、ひらがな、カタカナ、漢字、記号等）

**前処理** (`preprocess`):
1. 縦長画像は90度回転
2. 所定サイズにリサイズ
3. BGR→RGB変換、[-1, 1]に正規化

---

### 4.3 読み順整序 — `src/reading_order/`

**役割**: 検出されたテキスト行・ブロックに対し、人間が読む順番を決定する。

**主要コンポーネント**:

| ファイル | 機能 |
|---------|------|
| `xy_cut/block_xy_cut.py` | 再帰的XY-Cutアルゴリズムによるブロック分割 |
| `xy_cut/eval.py` | XMLのLINE要素にORDER属性を付与 |
| `order/reorder.py` | 行の並び替え（縦書き/横書き自動判定、重複検出・除去） |
| `order/smooth_order.py` | 順序の平滑化処理 |
| `order/warichu_block.py` | 割注ブロックのグループ化 |

**処理フロー**:
1. `eval_xml()`: ページ内のLINE要素の座標を収集
2. `solve()`: XY-Cutでブロックツリーを構築し、各行にランクを付与
3. `sort_lines()`: ORDER属性に基づいてXML要素を並び替え

---

### 4.4 NDL XMLパーサー — `src/ndl_parser.py`

**役割**: 検出結果をNDL独自のXML形式に変換する。

**主要データクラス**:
- `Category` (IntEnum): 17種のレイアウトカテゴリ（本文ブロック、行、図版等）
- `InlineCategory` (IntEnum): インライン要素カテゴリ（欧文、数式等）
- `NDLObject` → `NDLBlock`, `NDLLine`, `NDLChar`, `NDLTextblock`: レイアウト要素の階層構造
- `NDLPage`, `NDLDataset`: ページ・データセット単位の管理

**主要関数**:
- `convert_to_xml_string3()`: 検出結果からXML文字列を生成
- `point_in_polygon()`: ポリゴン内判定（テキストと領域の対応付け用）

---

### 4.5 表構造認識 — `src/tablerecog.py`

**役割**: 表（テーブル）領域の構造を認識し、HTMLテーブルに変換する。

**主要関数**:
- `parse_ocr_xml()`: OCR結果XMLからテキスト・バウンディングボックスを抽出
- `is_point_in_quad()`: 四角形内の点判定
- `structure_table_to_html()`: セル情報とOCR結果を組み合わせてHTML `<table>` を生成

**処理フロー**:
1. OCR XMLからテキストブロック抽出
2. 各テキストの中心座標がどのセルに属するか判定
3. セル内テキストをY→X座標順でソート・結合
4. rowspan/colspanを考慮したHTMLテーブル生成

---

### 4.6 TEI変換ツール — `src/tools/ndlkoten2tei.py`

**役割**: OCR結果のJSON形式からTEI (Text Encoding Initiative) XMLに変換する。

**処理**: JSON内の各ページ・行の座標情報とテキストをTEI/facsimile形式にマッピング。

---

## 5. GUIアプリケーション — `ndlocr-lite-gui/main.py`

**フレームワーク**: [Flet](https://flet.dev/) v0.27.6（Flutter製のPythonデスクトップUIフレームワーク）

### 5.1 主要クラス

| クラス | 機能 |
|--------|------|
| `ImageSelector` | 画像プレビュー・ページ送り・矩形選択によるクロップOCR機能 |
| `CaptureTool` | 画面キャプチャ→OCR機能（画面透過オーバーレイでドラッグ選択） |

### 5.2 GUI機能

- **画像/PDF入力**: ファイル選択またはディレクトリ選択で画像を読み込み
- **PDF対応**: pypdfium2でPDFを画像に変換後処理
- **画像プレビュー**: 画像表示、ズーム、ページ送り
- **矩形クロップOCR**: 画像上でドラッグして選択した領域のみOCR
- **画面キャプチャOCR**: デスクトップ画面をキャプチャしてOCR
- **出力形式選択**: XML / JSON / TXT / TEI / PDF を選択可能
- **レイアウト可視化**: 検出領域を枠線で描画した画像を出力
- **多言語対応**: 日本語/英語 UI切り替え
- **設定保存**: `userconf.yaml`にユーザー設定を永続化

### 5.3 GUI OCRパイプライン

```
[画像入力] → [DEIMレイアウト検出] → [XML変換] → [XY-Cut読み順整序]
    → [行画像切り出し] → [PARSeqカスケード認識] → [結果統合・出力]
```

---

## 6. CLIエントリーポイント — `src/ocr.py`

### 6.1 コマンドライン引数

| 引数 | デフォルト | 説明 |
|------|-----------|------|
| `--sourcedir` | なし | 入力画像ディレクトリパス |
| `--sourceimg` | なし | 入力画像ファイルパス |
| `--output` | 必須 | 出力ディレクトリパス |
| `--viz` | False | 検出結果可視化画像を出力 |
| `--det-weights` | `model/deim-s-1024x1024.onnx` | 検出モデルパス |
| `--det-classes` | `config/ndl.yaml` | 検出クラス定義 |
| `--det-score-threshold` | 0.2 | 検出スコア閾値 |
| `--det-conf-threshold` | 0.25 | 検出信頼度閾値 |
| `--det-iou-threshold` | 0.2 | NMS IoU閾値 |
| `--rec-weights` | `model/parseq-ndl-16x768-100-...` | 認識モデル(長文)パス |
| `--rec-weights50` | `model/parseq-ndl-16x384-50-...` | 認識モデル(中文)パス |
| `--rec-weights30` | `model/parseq-ndl-16x256-30-...` | 認識モデル(短文)パス |
| `--rec-classes` | `config/NDLmoji.yaml` | 認識文字セット定義 |
| `--device` | cpu | 実行デバイス (cpu / cuda) |

### 6.2 CLI処理フロー

```
main() → argparse引数解析 → process()
  │
  ├── get_detector()          # DEIMモデルロード
  ├── get_recognizer() ×3     # PARSeQ 3モデルロード
  │
  └── 各画像に対して:
      ├── inference_on_detector()   # レイアウト検出
      ├── convert_to_xml_string3()  # XML変換
      ├── eval_xml()                # 読み順整序
      ├── process_cascade()         # カスケード文字認識
      └── 結果出力 (.xml, .json, .txt)
```

---

## 7. 出力フォーマット

### 7.1 XML出力

```xml
<OCRDATASET>
  <PAGE IMAGENAME="image.jpg" WIDTH="..." HEIGHT="...">
    <TEXTBLOCK>
      <LINE X="..." Y="..." WIDTH="..." HEIGHT="..." TYPE="line_main"
            ORDER="0" STRING="認識されたテキスト" CONF="0.95">
      </LINE>
    </TEXTBLOCK>
  </PAGE>
</OCRDATASET>
```

### 7.2 JSON出力

```json
{
  "contents": [[
    {
      "boundingBox": [[x1,y1],[x1,y2],[x2,y1],[x2,y2]],
      "id": 0,
      "isVertical": "true",
      "text": "認識されたテキスト",
      "isTextline": "true",
      "confidence": 0.95
    }
  ]],
  "imginfo": {
    "img_width": 2000,
    "img_height": 3000,
    "img_path": "path/to/image.jpg",
    "img_name": "image.jpg"
  }
}
```

### 7.3 TXT出力

認識テキストを行ごとに改行で結合したプレーンテキスト。縦書き文書の場合は右から左の順。

### 7.4 TEI-XML出力

TEI (Text Encoding Initiative) 準拠のXML。facsimile要素にゾーン座標、body要素にテキストを格納。

### 7.5 PDF出力 (GUIのみ)

元画像の上に認識テキストを透過レイヤーとして重畳したPDF。テキスト検索・コピー可能。

---

## 8. 推論ランタイム

| 項目 | 内容 |
|------|------|
| ランタイム | ONNX Runtime 1.23.2 |
| CPUプロバイダ | CPUExecutionProvider |
| GPUプロバイダ | CUDAExecutionProvider (オプション、--device cuda) |
| 最適化レベル | ORT_ENABLE_ALL |
| スレッド設定 | CPU時 intra/inter_op_num_threads=1 (PARSeQ) |

---

## 9. 依存パッケージ

| パッケージ | バージョン | 用途 |
|-----------|-----------|------|
| onnxruntime | 1.23.2 | ONNX推論ランタイム |
| numpy | 2.2.2 | 数値演算 |
| pillow | 12.1.1 | 画像処理 |
| lxml | 5.2.2 | XML処理 |
| PyYAML | 6.0.1 | YAML設定読み込み |
| tqdm | 4.66.4 | プログレスバー |
| flet | 0.27.6 | GUIフレームワーク |
| networkx | 3.3 | グラフ処理 (読み順整序) |
| pypdfium2 | 4.30.0 | PDF→画像変換 (GUI) |
| reportlab | 4.2.5 | PDF生成 (GUI) |
| ordered-set | 4.1.0 | 順序付き集合 |
| protobuf | 6.31.1 | Protocol Buffers |
| pyparsing | 3.1.2 | パーサー |
| dill | 0.3.8 | オブジェクトシリアライズ |

**必須Python**: 3.10以上

---

## 10. 設定ファイル

### `userconf.yaml` (GUIユーザー設定)

```yaml
json: true          # JSON出力の有効/無効
langcode: ja        # UI言語 (ja/en)
pdf: false          # PDF出力の有効/無効
pdf_viztxt: false   # PDFテキスト可視化
prompt: ''          # プロンプト設定
selected_output_path: null  # 前回の出力先パス
tei: true           # TEI-XML出力の有効/無効
txt: true           # テキスト出力の有効/無効
xml: true           # XML出力の有効/無効
```

---

## 11. 技術的参考文献

1. **DEIMv2** (レイアウト認識): Shihua Huang et al. "Real-Time Object Detection Meets DINOv3." arXiv:2509.20787, 2025.
2. **PARSeq** (文字認識): Darwin Bautista, Rowel Atienza. "Scene text recognition with permuted autoregressive sequence models." arXiv:2207.06966, 2022.
3. **読み順整序**: NDLOCRと同等のXY-Cutベースのモジュール。
