import sys
import os
import json
from io import BytesIO
from pathlib import Path
from contextlib import asynccontextmanager
from typing import List

import numpy as np
from PIL import Image
import xml.etree.ElementTree as ET
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse
import pypdfium2
import uvicorn

# src/ をインポートパスに追加
SRC_DIR = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))

from ocr import get_detector, get_recognizer, process_cascade, RecogLine
from ndl_parser import convert_to_xml_string3
from reading_order.xy_cut.eval import eval_xml

# モデル格納用グローバル
models = {}

ALLOWED_IMAGE_TYPES = {
    "image/jpeg", "image/png", "image/bmp",
    "image/tiff", "image/jp2", "image/webp",
}
ALLOWED_TYPES = ALLOWED_IMAGE_TYPES | {"application/pdf"}
MAX_FILE_SIZE = 50 * 1024 * 1024  # 50MB (PDF は大きいため)


def build_args():
    """argparse.Namespace を手動構築"""
    import argparse
    model_dir = SRC_DIR / "model"
    config_dir = SRC_DIR / "config"
    return argparse.Namespace(
        det_weights=str(model_dir / "deim-s-1024x1024.onnx"),
        det_classes=str(config_dir / "ndl.yaml"),
        det_score_threshold=0.2,
        det_conf_threshold=0.25,
        det_iou_threshold=0.2,
        rec_weights=str(model_dir / "parseq-ndl-16x768-100-tiny-165epoch-tegaki2.onnx"),
        rec_weights30=str(model_dir / "parseq-ndl-16x256-30-tiny-192epoch-tegaki3.onnx"),
        rec_weights50=str(model_dir / "parseq-ndl-16x384-50-tiny-146epoch-tegaki2.onnx"),
        rec_classes=str(config_dir / "NDLmoji.yaml"),
        device="cpu",
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """サーバー起動時にモデルを一括ロード"""
    print("[INFO] モデルをロード中...")
    args = build_args()
    models["detector"] = get_detector(args)
    models["recognizer30"] = get_recognizer(args, weights_path=args.rec_weights30)
    models["recognizer50"] = get_recognizer(args, weights_path=args.rec_weights50)
    models["recognizer100"] = get_recognizer(args)
    models["args"] = args
    print("[INFO] モデルロード完了")
    yield
    models.clear()


app = FastAPI(lifespan=lifespan)

STATIC_DIR = Path(__file__).resolve().parent / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


# ------------------------------------------------------------------
# 1枚の画像 (numpy RGB) に対して OCR を実行し、結果 dict を返す
# ------------------------------------------------------------------
def _ocr_single_image(img: np.ndarray, imgname: str) -> dict:
    detector = models["detector"]
    recognizer30 = models["recognizer30"]
    recognizer50 = models["recognizer50"]
    recognizer100 = models["recognizer100"]

    img_h, img_w = img.shape[:2]

    # 検出
    detections = detector.detect(img)
    classeslist = list(detector.classes.values())

    # resultobj 構築
    resultobj = [dict(), dict()]
    resultobj[0][0] = []
    for i in range(17):
        resultobj[1][i] = []
    for det in detections:
        xmin, ymin, xmax, ymax = det["box"]
        conf = det["confidence"]
        if det["class_index"] == 0:
            resultobj[0][0].append([xmin, ymin, xmax, ymax])
        resultobj[1][det["class_index"]].append([xmin, ymin, xmax, ymax, conf])

    # XML生成 + 読み順決定
    xmlstr = convert_to_xml_string3(img_w, img_h, imgname, classeslist, resultobj)
    xmlstr = "<OCRDATASET>" + xmlstr + "</OCRDATASET>"
    root = ET.fromstring(xmlstr)
    eval_xml(root, logger=None)

    # LINE要素から行画像を切り出し
    alllineobj = []
    for idx, lineobj in enumerate(root.findall(".//LINE")):
        xmin = int(lineobj.get("X"))
        ymin = int(lineobj.get("Y"))
        line_w = int(lineobj.get("WIDTH"))
        line_h = int(lineobj.get("HEIGHT"))
        try:
            pred_char_cnt = float(lineobj.get("PRED_CHAR_CNT"))
        except (TypeError, ValueError):
            pred_char_cnt = 100.0
        lineimg = img[ymin:ymin + line_h, xmin:xmin + line_w, :]
        alllineobj.append(RecogLine(lineimg, idx, pred_char_cnt))

    # カスケード認識
    resultlinesall = process_cascade(
        alllineobj, recognizer30, recognizer50, recognizer100, is_cascade=True
    )

    # レスポンス構築
    lines = []
    tate_count = 0
    for idx, lineobj in enumerate(root.findall(".//LINE")):
        xmin = int(lineobj.get("X"))
        ymin = int(lineobj.get("Y"))
        line_w = int(lineobj.get("WIDTH"))
        line_h = int(lineobj.get("HEIGHT"))
        try:
            conf = float(lineobj.get("CONF"))
        except (TypeError, ValueError):
            conf = 0.0
        if line_h > line_w:
            tate_count += 1
        text = resultlinesall[idx] if idx < len(resultlinesall) else ""
        lines.append({
            "text": text,
            "bbox": [xmin, ymin, xmin + line_w, ymin + line_h],
            "confidence": round(conf, 3),
        })

    texts = [ln["text"] for ln in lines]
    if len(lines) > 0 and tate_count / len(lines) > 0.5:
        texts = texts[::-1]

    return {
        "lines": lines,
        "fullText": "\n".join(texts),
        "imageWidth": img_w,
        "imageHeight": img_h,
    }


# ------------------------------------------------------------------
# PDF → PIL Image リスト
# ------------------------------------------------------------------
def _pdf_to_images(data: bytes) -> List[Image.Image]:
    doc = pypdfium2.PdfDocument(data)
    bitmaps = doc.render(
        pypdfium2.PdfBitmap.to_pil,
        page_indices=list(range(len(doc))),
        scale=200 / 72,  # 200 DPI
    )
    images = [bmp.convert("RGB") for bmp in bitmaps]
    doc.close()
    return images


def _pdf_page_count(data: bytes) -> int:
    """PDF のページ数だけを高速に取得する"""
    doc = pypdfium2.PdfDocument(data)
    n = len(doc)
    doc.close()
    return n


# ------------------------------------------------------------------
# POST /api/ocr — ストリーミングで進捗を返す (NDJSON)
# ------------------------------------------------------------------
@app.post("/api/ocr")
async def ocr_endpoint(files: List[UploadFile] = File(...)):
    if not files:
        raise HTTPException(400, "ファイルが選択されていません")

    # --- 1) 全ファイルを読み込み & 合計ページ数を計算 ---
    file_entries: list = []  # (filename, content_type, data)
    for file in files:
        content_type = file.content_type or ""
        if content_type not in ALLOWED_TYPES:
            raise HTTPException(
                400,
                f"サポートされていない形式です: {file.filename} ({content_type})",
            )
        data = await file.read()
        if len(data) > MAX_FILE_SIZE:
            raise HTTPException(400, f"ファイルサイズ上限 (50MB) を超えています: {file.filename}")
        file_entries.append((file.filename, content_type, data))

    total_pages = 0
    for filename, content_type, data in file_entries:
        if content_type == "application/pdf":
            total_pages += _pdf_page_count(data)
        else:
            total_pages += 1

    # --- 2) NDJSON ストリームで進捗 + 結果を返す ---
    def generate():
        # 最初に合計ページ数を送信
        yield json.dumps({"type": "total", "totalPages": total_pages}, ensure_ascii=False) + "\n"

        pages = []
        processed = 0

        for filename, content_type, data in file_entries:
            if content_type == "application/pdf":
                pil_images = _pdf_to_images(data)
                for page_idx, pil_img in enumerate(pil_images):
                    img = np.array(pil_img)
                    label = f"{filename} — p.{page_idx + 1}"
                    result = _ocr_single_image(img, label)
                    result["pageName"] = label
                    pages.append(result)
                    processed += 1
                    yield json.dumps({"type": "progress", "processed": processed, "totalPages": total_pages}, ensure_ascii=False) + "\n"
            else:
                pil_image = Image.open(BytesIO(data)).convert("RGB")
                img = np.array(pil_image)
                imgname = filename or "upload.jpg"
                result = _ocr_single_image(img, imgname)
                result["pageName"] = imgname
                pages.append(result)
                processed += 1
                yield json.dumps({"type": "progress", "processed": processed, "totalPages": total_pages}, ensure_ascii=False) + "\n"

        # 最終結果
        all_texts = [p["fullText"] for p in pages if p["fullText"]]
        yield json.dumps({
            "type": "result",
            "pages": pages,
            "totalPages": len(pages),
            "fullText": "\n\n".join(all_texts),
        }, ensure_ascii=False) + "\n"

    return StreamingResponse(generate(), media_type="application/x-ndjson")


if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
