# NDLOCR-Lite モデルガイド

本ドキュメントでは、NDLOCR-Liteで使用する機械学習モデルの技術的な解説と使い方をまとめています。

システム全体のアーキテクチャ（GUI/CLI/出力フォーマット等）については [SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md) を参照してください。

---

## 目次

1. [モデルの全体像](#1-モデルの全体像)
2. [レイアウト認識モデル（DEIMv2）](#2-レイアウト認識モデルdeimv2)
3. [文字認識モデル（PARSeq カスケード方式）](#3-文字認識モデルparseq-カスケード方式)
4. [推論パイプライン](#4-推論パイプライン)
5. [モデルの使い方](#5-モデルの使い方)
6. [モデルの再学習・カスタマイズ（開発者向け）](#6-モデルの再学習カスタマイズ開発者向け)
7. [参考文献・リンク](#7-参考文献リンク)

---

## 1. モデルの全体像

NDLOCR-Liteは、**レイアウト認識**と**文字認識**の2種類の機械学習モデルを組み合わせて、資料画像からテキストを抽出するOCRシステムです。いずれもPyTorchで学習した後、**ONNX形式**に変換してCPU上で推論します。

```
入力画像
  │
  ▼
┌─────────────────────────────────────┐
│  レイアウト認識 (DEIMv2)             │  ← deim-s-1024x1024.onnx
│  ・テキスト行/ブロック領域を検出     │
│  ・17種のカテゴリを分類              │
│  ・各行の予測文字数を出力            │
└──────────────┬──────────────────────┘
               │ 検出結果 (バウンディングボックス + クラス + 予測文字数)
               ▼
┌─────────────────────────────────────┐
│  読み順整序 (XY-Cut)                 │  ※モデルではなくルールベースアルゴリズム
│  ・ブロック/行の読み順を決定         │
└──────────────┬──────────────────────┘
               │ 順序付きテキスト行
               ▼
┌─────────────────────────────────────┐
│  文字認識 (PARSeq カスケード)        │  ← 3つのONNXモデルを使い分け
│  ・予測文字数に応じてモデルを選択    │
│  ・各行画像からテキストを認識        │
└──────────────┬──────────────────────┘
               │
               ▼
           出力 (XML / JSON / TXT / TEI / PDF)
```

### モデルファイル一覧

| ファイル名 | 役割 | 格納場所 |
|-----------|------|---------|
| `deim-s-1024x1024.onnx` | レイアウト認識 | `src/model/` |
| `parseq-ndl-16x256-30-tiny-192epoch-tegaki3.onnx` | 文字認識（短文・最大30文字） | `src/model/` |
| `parseq-ndl-16x384-50-tiny-146epoch-tegaki2.onnx` | 文字認識（中文・最大50文字） | `src/model/` |
| `parseq-ndl-16x768-100-tiny-165epoch-tegaki2.onnx` | 文字認識（長文・最大100文字） | `src/model/` |

### 推論ランタイム

- **ONNX Runtime** 1.23.2 を使用
- デフォルトは **CPUExecutionProvider**（GPU不要）
- `--device cuda` 指定時は **CUDAExecutionProvider** を使用（onnxruntime-gpu + 対応GPU環境が必要）

---

## 2. レイアウト認識モデル（DEIMv2）

### 2.1 モデルの概要

レイアウト認識には **DEIMv2**（DEIM with DINOv3）を採用しています。DEIMv2は、DEIM（Dense O2O）の手法をDINOv3の特徴量抽出と組み合わせた、リアルタイム物体検出モデルです。

NDLOCR-Liteでは **DEIMv2-S**（Smallバリアント）を使用しており、パラメータ数が1,000万未満のコンパクトなモデルでありながら高い検出性能を実現しています。

> **論文**: Shihua Huang, Yongjie Hou, Longfei Liu, Xuanlong Yu, Xi Shen.
> *Real-Time Object Detection Meets DINOv3.* arXiv preprint arXiv:2509.20787, 2025.
> https://arxiv.org/abs/2509.20787

### 2.2 アーキテクチャ

```
入力画像 (1024×1024×3)
  │
  ▼
┌──────────────────────────────────┐
│  Backbone: DINOv3 + STA          │
│  ・ViT-Tiny (embed_dim=192)      │
│  ・Spatial Tuning Adapter (STA)   │
│  ・interaction_indexes: [5,8,11]  │
│  ・事前学習済み重み: vitt_distill │
└──────────────┬───────────────────┘
               │ マルチスケール特徴マップ (192ch × 3スケール)
               ▼
┌──────────────────────────────────┐
│  HybridEncoder                   │
│  ・in_channels: [192, 192, 192]  │
│  ・hidden_dim: 192               │
│  ・dim_feedforward: 512          │
└──────────────┬───────────────────┘
               │
               ▼
┌──────────────────────────────────┐
│  DEIMTransformer (Decoder)       │
│  ・hidden_dim: 192               │
│  ・num_layers: 4                 │
│  ・dim_feedforward: 512          │
└──────────────┬───────────────────┘
               │
               ▼
  出力: labels, boxes, scores, char_count
```

**主要コンポーネント**:

- **DINOv3 + Spatial Tuning Adapter (STA)**: DINOv3の事前学習済みViT-Tiny（Vision Transformer）をバックボーンとして使用し、STAにより単一スケールの出力をマルチスケール特徴量に変換します。これにより、強いセマンティック情報と細かな空間的ディテールの両方を検出に活用できます。
- **HybridEncoder**: マルチスケール特徴量をエンコードし、DEIMTransformerに渡します。
- **DEIMTransformer**: 4層のTransformerデコーダーで、検出対象の位置とクラスを予測します。
- **Dense O2O**: DEIMオリジナルのOne-to-One割り当て手法により、高速な推論と収束を実現します。

### 2.3 入出力仕様

#### 入力

| 項目 | 値 |
|------|-----|
| 入力名 | `images` |
| 形状 | `[N, 3, 1024, 1024]` (バッチ × RGB × 高さ × 幅) |
| 前処理 | パディング（正方形化）→ 1024×1024リサイズ → ImageNet正規化 |
| 正規化パラメータ | mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225] |

**前処理の詳細** (`src/deim.py` `preprocess` メソッド):

1. 入力画像のアスペクト比を維持したまま、黒パディングで正方形に填充する
2. 1024×1024にリサイズ
3. [0, 255] → [0.0, 1.0] に正規化
4. ImageNet平均値・標準偏差で標準化

#### 出力

| 出力名 | 形状 | 説明 |
|--------|------|------|
| `labels` | `[N, num_detections]` | 検出クラスID（0〜16） |
| `boxes` | `[N, num_detections, 4]` | バウンディングボックス座標 |
| `scores` | `[N, num_detections]` | 信頼度スコア（0.0〜1.0） |
| `char_count` | `[N, num_detections]` | 予測文字数カテゴリ（PARSeQモデル選択に使用） |

**後処理** (`src/deim.py` `postprocess` メソッド):

1. 信頼度スコアによるフィルタリング（閾値以下を除外）
2. バウンディングボックス座標を元画像のスケールに逆変換
3. 検出クラスとスコアを組み合わせて最終結果を構築

### 2.4 検出クラス（17種）

`src/config/ndl.yaml` で定義された17種のレイアウトカテゴリを検出します。

| ID | クラス名 | 説明 |
|----|---------|------|
| 0 | `text_block` | 本文ブロック |
| 1 | `line_main` | 本文行 |
| 2 | `line_caption` | キャプション行 |
| 3 | `line_ad` | 広告文字行 |
| 4 | `line_note` | 割注行 |
| 5 | `line_note_tochu` | 頭注行 |
| 6 | `block_fig` | 図版ブロック |
| 7 | `block_ad` | 広告ブロック |
| 8 | `block_pillar` | 柱ブロック |
| 9 | `block_folio` | ノンブルブロック |
| 10 | `block_rubi` | ルビブロック |
| 11 | `block_chart` | 組織図ブロック |
| 12 | `block_eqn` | 数式ブロック |
| 13 | `block_cfm` | 化学式ブロック |
| 14 | `block_eng` | 欧文ブロック |
| 15 | `block_table` | 表組ブロック |
| 16 | `line_title` | タイトル本文行 |

これらのクラスは大きく「LINE系」（テキスト行）と「BLOCK系」（領域ブロック）に分類されます。文字認識はLINE系の要素に対して行われ、BLOCK系の要素はレイアウト構造の把握に用いられます。

### 2.5 CLIパラメータ

| パラメータ | デフォルト値 | 説明 |
|-----------|-------------|------|
| `--det-weights` | `model/deim-s-1024x1024.onnx` | レイアウト認識モデルのパス |
| `--det-classes` | `config/ndl.yaml` | 検出クラス定義ファイルのパス |
| `--det-score-threshold` | `0.2` | 検出スコアの閾値（この値未満の検出を除外） |
| `--det-conf-threshold` | `0.25` | 信頼度の閾値 |
| `--det-iou-threshold` | `0.2` | NMS（Non-Maximum Suppression）IoU閾値 |

---

## 3. 文字認識モデル（PARSeq カスケード方式）

### 3.1 モデルの概要

文字認識には **PARSeq**（Permuted Autoregressive Sequence Model）を採用しています。PARSeqは、Permutation Language Modelingにより内部的に複数の自己回帰言語モデルのアンサンブルを学習するシーン文字認識モデルです。コンテキストフリーな非自己回帰推論とコンテキスト考慮型の自己回帰推論の両方を統一的に扱え、双方向コンテキストによる反復的な精錬も可能です。

NDLOCR-Liteでは **PARSeq-Tiny** バリアントを使用し、日本語の図書・雑誌資料に特化した文字セット（約7,000文字）で学習しています。

> **論文**: Darwin Bautista, Rowel Atienza.
> *Scene Text Recognition with Permuted Autoregressive Sequence Models.*
> ECCV 2022. arXiv:2207.06966.
> https://arxiv.org/abs/2207.06966

### 3.2 カスケード認識方式

NDLOCR-Liteの特徴的な設計として、**3つの異なるサイズのPARSeQモデルをカスケード（段階的）に使い分ける**方式を採用しています。DEIMv2が検出時に出力する「予測文字数カテゴリ（`char_count`）」に基づき、最適なモデルを選択します。

#### 3モデルのスペック

| モデル | ファイル名 | 入力サイズ | 最大文字数 | 用途 |
|--------|-----------|-----------|-----------|------|
| recognizer30 | `parseq-ndl-16x256-30-tiny-192epoch-tegaki3.onnx` | 16×256 | 30文字 | 短い行 |
| recognizer50 | `parseq-ndl-16x384-50-tiny-146epoch-tegaki2.onnx` | 16×384 | 50文字 | 中程度の行 |
| recognizer100 | `parseq-ndl-16x768-100-tiny-165epoch-tegaki2.onnx` | 16×768 | 100文字 | 長い行 |

#### ルーティングロジック

`src/parseq.py` の `process_cascade` 関数により、以下のロジックでモデルが選択されます。

```
入力: テキスト行画像 + DEIMの予測文字数カテゴリ (pred_char_cnt)
  │
  ├─ pred_char_cnt == 3 （短い行と予測）
  │   → recognizer30 (16×256, 最大30文字) で推論
  │       ├─ 認識結果が 25文字未満 → 結果確定 ✓
  │       └─ 認識結果が 25文字以上 → recognizer50 に自動昇格
  │
  ├─ pred_char_cnt == 2 （中程度の行と予測）
  │   → recognizer50 (16×384, 最大50文字) で推論
  │       ├─ 認識結果が 45文字未満 → 結果確定 ✓
  │       └─ 認識結果が 45文字以上 → recognizer100 に自動昇格
  │
  └─ その他 （長い行と予測）
      → recognizer100 (16×768, 最大100文字) で推論
          └─ 結果確定 ✓
```

**カスケードの利点**:

- **速度**: 短い行に対して小さなモデルを使用することで推論時間を短縮
- **精度**: 行の長さに適したモデルを選択することで認識精度を向上
- **自動昇格**: 初段のモデルの容量が不足した場合、自動的に大きなモデルへ切り替え

### 3.3 認識文字セット（NDLmoji）

`src/config/NDLmoji.yaml` で定義された**約7,000文字**の文字セットを認識対象としています。

| カテゴリ | 概要 |
|---------|------|
| ASCII | 英数字・基本記号（0-9, A-Z, a-z, 句読点等） |
| ギリシャ文字 | Α-Ω, α-ω |
| ひらがな | あ-ん、濁音・半濁音・拗音 |
| カタカナ | ア-ン、濁音・半濁音・拗音 |
| 漢字 | CJK統合漢字（常用漢字を中心に数千字） |
| 数式記号 | ±, ×, ÷, √, Σ, ∫ 等 |
| CJK記号 | 〇, 々, 〆, 各種括弧, 句読点等 |
| その他記号 | 矢印, 罫線素片, 化学記号等 |

### 3.4 前処理

`src/parseq.py` の `preprocess` メソッドでは、以下の前処理が行われます。

1. **縦長画像の回転**: 画像の高さが幅より大きい場合、90度回転して横長にする
2. **リサイズ**: モデルの入力サイズ（16×256 / 16×384 / 16×768）にリサイズ
3. **色空間変換**: BGR → RGB
4. **数値正規化**: ピクセル値を [0, 255] → [-1.0, 1.0] に正規化（`pixel / 127.5 - 1.0`）

### 3.5 CLIパラメータ

| パラメータ | デフォルト値 | 説明 |
|-----------|-------------|------|
| `--rec-weights` | `model/parseq-ndl-16x768-100-tiny-165epoch-tegaki2.onnx` | 文字認識モデル（長文用）のパス |
| `--rec-weights50` | `model/parseq-ndl-16x384-50-tiny-146epoch-tegaki2.onnx` | 文字認識モデル（中文用）のパス |
| `--rec-weights30` | `model/parseq-ndl-16x256-30-tiny-192epoch-tegaki3.onnx` | 文字認識モデル（短文用）のパス |
| `--rec-classes` | `config/NDLmoji.yaml` | 認識文字セット定義ファイルのパス |

---

## 4. 推論パイプライン

### 4.1 全体フロー

`src/ocr.py` の `process` 関数が、以下の一連の処理を統括します。

```
1. 入力画像の読み込み
   ├─ --sourceimg: 単一画像ファイル
   └─ --sourcedir: ディレクトリ内の全画像 (jpg/png/tiff/jp2/bmp)
         │
         ▼
2. レイアウト認識 (DEIMv2)
   inference_on_detector()
   → バウンディングボックス + クラス + スコア + 予測文字数
         │
         ▼
3. NDL XML 変換
   convert_to_xml_string3()
   → 検出結果をNDL独自のXML形式に構造化
         │
         ▼
4. 読み順整序 (XY-Cut)
   eval_xml()
   → 各テキスト行にORDER属性を付与
         │
         ▼
5. テキスト行画像の切り出し
   → 各行のバウンディングボックスで元画像をクロップ
         │
         ▼
6. 文字認識 (PARSeQ カスケード)
   process_cascade()
   → 各行の認識テキストと信頼度スコア
         │
         ▼
7. 結果出力
   ├─ .xml  (レイアウト情報 + テキスト)
   ├─ .json (座標 + テキスト)
   ├─ .txt  (プレーンテキスト)
   ├─ .tei  (TEI-XML形式)  ※オプション
   └─ .pdf  (透明テキスト付PDF)  ※GUIのみ
```

### 4.2 デバイス設定

| 設定 | 説明 |
|------|------|
| `--device cpu`（デフォルト） | CPUExecutionProvider で推論。GPU不要。PARSeQのスレッド数は1に制限 |
| `--device cuda`（ベータ） | CUDAExecutionProvider で推論。onnxruntime-gpu + CUDA対応GPUが必要 |

### 4.3 縦書き/横書き判定

読み順整序モジュール (`src/reading_order/order/reorder.py`) では、ページ内のテキスト行の50%超が縦方向（高さ > 幅）である場合、**縦書き文書**と判定し、読み順を右→左に設定します。横書き文書の場合は上→下の読み順となります。

---

## 5. モデルの使い方

### 5.1 事前準備

```bash
git clone https://github.com/ndl-lab/ndlocr-lite
cd ndlocr-lite
pip install -r requirements.txt
cd src
```

または、[uv](https://github.com/astral-sh/uv)を使う場合:

```bash
git clone https://github.com/ndl-lab/ndlocr-lite
cd ndlocr-lite
uv tool install .
```

### 5.2 CLIでの基本的な実行

#### 単一画像の処理

```bash
python ocr.py --sourceimg 画像ファイルのパス --output 出力ディレクトリ
```

例:

```bash
python ocr.py --sourceimg digidepo_1287221_00000002.jpg --output tmpdir
```

#### ディレクトリ内の画像を一括処理

```bash
python ocr.py --sourcedir 画像ディレクトリのパス --output 出力ディレクトリ
```

例:

```bash
python ocr.py --sourcedir 9892834_0001 --output tmpdir
```

#### uv経由での実行

```bash
ndlocr-lite --sourceimg digidepo_1287221_00000002.jpg --output tmpdir
```

### 5.3 カスタムモデルの指定

独自に学習したモデルを使用する場合、以下のパラメータでモデルファイルを指定できます。

#### レイアウト認識モデルの差し替え

```bash
python ocr.py --sourceimg image.jpg --output tmpdir \
    --det-weights path/to/custom_deim.onnx
```

#### 文字認識モデルの差し替え

```bash
python ocr.py --sourceimg image.jpg --output tmpdir \
    --rec-weights path/to/custom_parseq_100.onnx \
    --rec-weights50 path/to/custom_parseq_50.onnx \
    --rec-weights30 path/to/custom_parseq_30.onnx
```

#### 検出閾値の調整

```bash
python ocr.py --sourceimg image.jpg --output tmpdir \
    --det-score-threshold 0.3 \
    --det-conf-threshold 0.3 \
    --det-iou-threshold 0.3
```

### 5.4 検出結果の可視化

`--viz True` を指定すると、文字認識箇所を青枠で表示した画像が出力ディレクトリに出力されます。

```bash
python ocr.py --sourceimg image.jpg --output tmpdir --viz True
```

### 5.5 GPU利用（ベータ）

対応GPU搭載環境で onnxruntime-gpu がインストールされている場合:

```bash
python ocr.py --sourceimg image.jpg --output tmpdir --device cuda
```

### 5.6 GUIからの利用

デスクトップアプリケーション（`ndlocr-lite-gui`）では、上記のモデルがバンドルされた状態で動作します。GUI上からは以下の操作が可能です。

- **画像ファイル/フォルダを選択してOCR**: レイアウト認識 → 文字認識の全パイプラインが自動実行
- **Crop&OCR**: 画像上の範囲を選択して部分的にOCR
- **キャプチャモード**: PC画面上の任意領域をキャプチャしてOCR
- **出力形式の選択**: TXT / JSON / XML / TEI / 透明テキスト付PDF

詳しい操作方法は [NDLOCR-Liteの使い方（NDLラボ）](https://lab.ndl.go.jp/data_set/ndlocrlite-usage/) を参照してください。

---

## 6. モデルの再学習・カスタマイズ（開発者向け）

独自のデータセットでモデルを再学習し、ONNX形式に変換してNDLOCR-Liteに組み込むことができます。詳細は [train/README.md](train/README.md) を参照してください。以下はその要点です。

### 6.1 レイアウト認識モデル（DEIMv2）の学習

学習コードは `train/deimv2code/` にあります。

#### 環境構築

```bash
python3 -m venv deimenv
source ./deimenv/bin/activate
git clone https://github.com/Intellindust-AI-Lab/DEIMv2
cd DEIMv2
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
    --index-url https://download.pytorch.org/whl/cu121
pip install faster-coco-eval>=1.6.7 PyYAML tensorboard scipy calflops transformers
```

事前学習済みバックボーン重み `vitt_distill.pt` を公式リポジトリからダウンロードし、`ckpts/` に配置します。

#### 学習（2段階）

```bash
# Part 1: 初期学習
cp -r deimv2code/part1/* .
CUDA_VISIBLE_DEVICES=0,1,2 torchrun --master_port=7777 --nproc_per_node=3 \
    train.py -c configs/ndl_deimv2/deimv2_dinov3_s_coco_r4_800.yml --seed=0

# Part 2: ファインチューニング（Part 1の学習済みモデルを初期値として使用）
cp -r deimv2code/part2/* .
CUDA_VISIBLE_DEVICES=0,1,2 torchrun --master_port=7777 --nproc_per_node=3 \
    train.py -c configs/ndl_deimv2/deimv2_dinov3_s_coco_r4_800.yml --seed=0 \
    -t outputs/deimv2_dinov3_s_coco_r4_800/last.pth
```

**学習設定の要点** (`deimv2code/part*/configs/ndl_deimv2/deimv2_dinov3_s_coco_r4_800.yml`):

| 設定項目 | 値 | 説明 |
|---------|-----|------|
| `epoches` | 132 | 全エポック数 (120 + 4n) |
| `flat_epoch` | 64 | 学習率を一定に保つエポック数 |
| `no_aug_epoch` | 12 | データ拡張を停止するエポック数 |
| `optimizer` | AdamW | オプティマイザ (lr=0.0005, backbone lr=0.000025) |
| `eval_spatial_size` | [1024, 1024] | 推論時の入力画像サイズ |

データ拡張には Mosaic, RandomPhotometricDistort, RandomZoomOut, RandomIoUCrop, MixUp, CopyBlend 等が使用されています。

#### ONNX変換

```bash
pip install numpy==1.21.6 onnx==1.16.2 onnxruntime-gpu==1.18.1
python tools/deployment/export_onnx.py --check \
    -c ./configs/ndl_deimv2/deimv2_dinov3_s_coco_r4_800.yml \
    -r outputs/deimv2_dinov3_s_coco_r4_800/last.pth
```

`outputs/deimv2_dinov3_s_coco_r4_800/` 以下に `.onnx` ファイルが出力されます。

ONNX変換時の出力テンソル名は `labels`, `boxes`, `scores`, `char_count` の4つです。`char_count` はPARSeQモデルの選択に使用される予測文字数カテゴリで、DEIMv2の独自拡張です。

### 6.2 文字認識モデル（PARSeQ）の学習

学習コードは `train/parseqcode/` にあります。

#### 環境構築

```bash
python3 -m venv parseqenv
source ./parseqenv/bin/activate
git clone https://github.com/baudm/parseq
cp -r parseqcode/* ./parseq
cd parseq
pip install -r requirements/core.cu121.txt -e .[train,test]
pip install tqdm
```

> **注意**: ONNX変換エラーを回避するため、`parseq/strhub/models/parseq/model.py` の117行目で
> `torch.bool` を `torch.float` に変更する必要があります。

#### 学習データの準備

[OCR学習用データセット（みんなで翻刻）](https://github.com/ndl-lab/ndl-minhon-ocrdataset)等から行ごとの切り出し画像とテキストデータを作成し、`convertndlocrdata2lmdb.py` でLMDB形式に変換します。

```bash
python3 convertndlocrdata2lmdb.py
mkdir -p data/train/real data/val
cp traindata/* data/train/real/
cp validdata/* data/val/
```

#### 学習（3モデル）

```bash
# 1行あたり最大100文字モデル（入力: 16×768）
python3 train.py --config-name=main_tiny768.yaml

# 1行あたり最大50文字モデル（入力: 16×384）
python3 train.py --config-name=main_tiny384.yaml

# 1行あたり最大30文字モデル（入力: 16×256）
python3 train.py --config-name=main_tiny256.yaml
```

**主要な学習設定**: 

| 設定項目 | 100文字モデル | 50文字モデル | 30文字モデル |
|---------|:-------------|:------------|:------------|
| `img_size` | [16, 768] | [16, 384] | [16, 256] |
| `max_label_length` | 100 | 50 | 30 |
| `batch_size` | 256 | 256 | 256 |
| `max_epochs` | 200 | 200 | 200 |
| `charset` | NDLmoji_ver2 | NDLmoji_ver2 | NDLmoji_ver2 |
| GPU数 | 3 | 3 | 3 |

#### ONNX変換

`train/parseqcode/convert2onnx.py` のチェックポイントパスとモデルサイズ（入力形状・ファイル名）を書き換えて実行します。

```bash
python3 convert2onnx.py
```

### 6.3 カスタムモデルの組み込み

再学習したモデルをNDLOCR-Liteで使用するには:

1. **レイアウト認識モデル**: `--det-weights` オプションでONNXファイルのパスを指定
2. **文字認識モデル**: `--rec-weights` / `--rec-weights50` / `--rec-weights30` オプションでONNXファイルのパスを指定
3. **文字セットの変更**: 認識対象の文字を変更した場合は `--rec-classes` で新しい文字セット定義ファイルを指定
4. **検出クラスの変更**: 検出カテゴリを変更した場合は `--det-classes` で新しいクラス定義ファイルを指定

---

## 7. 参考文献・リンク

### 論文

| モデル | 論文 | リンク |
|--------|------|--------|
| DEIMv2 | Shihua Huang et al. *Real-Time Object Detection Meets DINOv3.* arXiv:2509.20787, 2025. | https://arxiv.org/abs/2509.20787 |
| PARSeq | Darwin Bautista, Rowel Atienza. *Scene Text Recognition with Permuted Autoregressive Sequence Models.* ECCV 2022. arXiv:2207.06966. | https://arxiv.org/abs/2207.06966 |

### リポジトリ

| 名称 | リンク |
|------|--------|
| NDLOCR-Lite（本リポジトリ） | https://github.com/ndl-lab/ndlocr-lite |
| NDLOCR（フルバージョン） | https://github.com/ndl-lab/ndlocr_cli |
| DEIMv2 公式 | https://github.com/Intellindust-AI-Lab/DEIMv2 |
| PARSeq 公式 | https://github.com/baudm/parseq |
| OCR学習用データセット（みんなで翻刻） | https://github.com/ndl-lab/ndl-minhon-ocrdataset |

### 公式ドキュメント

| 名称 | リンク |
|------|--------|
| NDLOCR-Liteの使い方（NDLラボ） | https://lab.ndl.go.jp/data_set/ndlocrlite-usage/ |
| 学習及びモデル変換手順 | [train/README.md](train/README.md) |
| システムアーキテクチャ | [SYSTEM_ARCHITECTURE.md](SYSTEM_ARCHITECTURE.md) |

### ライセンス

本プログラムは国立国会図書館が **CC BY 4.0 ライセンス** で公開しています。詳細は [LICENCE](LICENCE) を参照してください。
