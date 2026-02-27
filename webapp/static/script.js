(() => {
  "use strict";

  /* --- PDF.js worker --- */
  if (typeof pdfjsLib !== "undefined") {
    pdfjsLib.GlobalWorkerOptions.workerSrc =
      "https://cdnjs.cloudflare.com/ajax/libs/pdf.js/3.11.174/pdf.worker.min.js";
  }

  // --- DOM refs ---
  const dropZone = document.getElementById("drop-zone");
  const fileInput = document.getElementById("file-input");
  const uploadArea = document.getElementById("upload-area");
  const workSection = document.getElementById("work-section");
  const fileChips = document.getElementById("file-chips");
  const fileCountBadge = document.getElementById("file-count");
  const previewImg = document.getElementById("preview-img");
  const pdfCanvas = document.getElementById("pdf-canvas");
  const pdfPager = document.getElementById("pdf-pager");
  const pdfPrevBtn = document.getElementById("pdf-prev");
  const pdfNextBtn = document.getElementById("pdf-next");
  const pdfPageLabel = document.getElementById("pdf-page-label");
  const scanOverlay = document.getElementById("scan-overlay");
  const ocrBtn = document.getElementById("ocr-btn");
  const resetBtn = document.getElementById("reset-btn");
  const addBtn = document.getElementById("add-btn");
  const addInput = document.getElementById("add-input");
  const pageSelect = document.getElementById("page-select");
  const progressWrap = document.getElementById("progress-bar-wrap");
  const progressBar = document.getElementById("progress-bar");
  const progressLabel = document.getElementById("progress-label");
  const resultPlaceholder = document.getElementById("result-placeholder");
  const resultText = document.getElementById("result-text");
  const copyBtn = document.getElementById("copy-btn");
  const captureBtn = document.getElementById("capture-btn");
  const captureBtnWork = document.getElementById("capture-btn-work");

  let selectedFiles = [];
  let previewIdx = 0;
  let ocrResult = null;

  // PDF preview state
  let pdfDoc = null;      // current pdfjsLib document
  let pdfPageNum = 1;     // current page (1-based)
  let pdfRendering = false;

  // ========== Helpers ==========

  function isPdfOrImage(f) {
    return f.type.startsWith("image/") || f.type === "application/pdf";
  }

  function shortName(name, max) {
    max = max || 20;
    if (name.length <= max) return name;
    const ext = name.lastIndexOf(".") > 0 ? name.slice(name.lastIndexOf(".")) : "";
    return name.slice(0, max - ext.length - 1) + "\u2026" + ext;
  }

  // ========== File handling ==========

  function addFiles(fileList) {
    for (const f of fileList) if (isPdfOrImage(f)) selectedFiles.push(f);
    if (!selectedFiles.length) return;
    showWork();
    renderChips();
    selectPreview(Math.max(0, selectedFiles.length - fileList.length));
  }

  function removeFile(idx) {
    selectedFiles.splice(idx, 1);
    if (!selectedFiles.length) return resetAll();
    if (previewIdx >= selectedFiles.length) previewIdx = selectedFiles.length - 1;
    renderChips();
    selectPreview(previewIdx);
  }

  // ========== D&D ==========

  dropZone.addEventListener("dragover", (e) => { e.preventDefault(); dropZone.classList.add("drag-over"); });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
  dropZone.addEventListener("drop", (e) => { e.preventDefault(); dropZone.classList.remove("drag-over"); addFiles(e.dataTransfer.files); });
  dropZone.addEventListener("click", (e) => { if (e.target.closest("label, input")) return; fileInput.click(); });
  fileInput.addEventListener("change", () => { addFiles(fileInput.files); fileInput.value = ""; });
  addBtn.addEventListener("click", () => addInput.click());
  addInput.addEventListener("change", () => { addFiles(addInput.files); addInput.value = ""; });

  // ========== UI ==========

  function showWork() {
    uploadArea.classList.add("hidden");
    workSection.classList.remove("hidden");
  }

  function renderChips() {
    fileChips.innerHTML = "";
    fileCountBadge.textContent = selectedFiles.length + " 件";
    selectedFiles.forEach((f, i) => {
      const chip = document.createElement("div");
      chip.className = "file-chip" + (i === previewIdx ? " active" : "");
      chip.addEventListener("click", () => selectPreview(i));

      const isPdf = f.type === "application/pdf";
      const badge = document.createElement("span");
      badge.className = "chip-badge " + (isPdf ? "pdf" : "img");
      badge.textContent = isPdf ? "PDF" : "IMG";

      const name = document.createElement("span");
      name.textContent = shortName(f.name);

      const remove = document.createElement("button");
      remove.className = "chip-remove";
      remove.textContent = "\u00d7";
      remove.addEventListener("click", (e) => { e.stopPropagation(); removeFile(i); });

      chip.append(badge, name, remove);
      fileChips.appendChild(chip);
    });
  }

  // ========== Preview (images & PDF) ==========

  function hideAllPreviews() {
    previewImg.classList.add("hidden");
    pdfCanvas.classList.add("hidden");
    pdfPager.classList.add("hidden");
  }

  function selectPreview(idx) {
    previewIdx = idx;
    renderChips();
    const file = selectedFiles[idx];
    if (!file) return;

    hideAllPreviews();

    if (file.type === "application/pdf") {
      loadPdfPreview(file);
    } else {
      pdfDoc = null;
      previewImg.classList.remove("hidden");
      const reader = new FileReader();
      reader.onload = (e) => { previewImg.src = e.target.result; };
      reader.readAsDataURL(file);
    }
  }

  // --- PDF.js rendering ---

  async function loadPdfPreview(file) {
    if (typeof pdfjsLib === "undefined") {
      // fallback: show filename if PDF.js not loaded
      pdfCanvas.classList.add("hidden");
      previewImg.classList.remove("hidden");
      previewImg.src = "";
      previewImg.alt = "PDF: " + file.name;
      return;
    }

    const buf = await file.arrayBuffer();
    pdfDoc = await pdfjsLib.getDocument({ data: buf }).promise;
    pdfPageNum = 1;
    pdfCanvas.classList.remove("hidden");
    pdfPager.classList.remove("hidden");
    updatePagerButtons();
    renderPdfPage();
  }

  async function renderPdfPage() {
    if (!pdfDoc || pdfRendering) return;
    pdfRendering = true;

    const page = await pdfDoc.getPage(pdfPageNum);
    // Scale so width fills the container (max ~900px) but respect 70vh height
    const wrapper = pdfCanvas.parentElement;
    const maxW = wrapper.clientWidth || 860;
    const unscaled = page.getViewport({ scale: 1 });
    const scale = Math.min(maxW / unscaled.width, 2);  // cap at 2x
    const viewport = page.getViewport({ scale });

    pdfCanvas.width = viewport.width;
    pdfCanvas.height = viewport.height;
    const ctx = pdfCanvas.getContext("2d");
    await page.render({ canvasContext: ctx, viewport }).promise;

    pdfRendering = false;
  }

  function updatePagerButtons() {
    if (!pdfDoc) return;
    pdfPageLabel.textContent = pdfPageNum + " / " + pdfDoc.numPages;
    pdfPrevBtn.disabled = pdfPageNum <= 1;
    pdfNextBtn.disabled = pdfPageNum >= pdfDoc.numPages;
  }

  pdfPrevBtn.addEventListener("click", () => {
    if (!pdfDoc || pdfPageNum <= 1) return;
    pdfPageNum--;
    updatePagerButtons();
    renderPdfPage();
  });

  pdfNextBtn.addEventListener("click", () => {
    if (!pdfDoc || pdfPageNum >= pdfDoc.numPages) return;
    pdfPageNum++;
    updatePagerButtons();
    renderPdfPage();
  });

  // ========== OCR ==========

  ocrBtn.addEventListener("click", async () => {
    if (!selectedFiles.length) return;

    ocrBtn.disabled = true;
    ocrBtn.classList.add("loading");
    ocrBtn.textContent = "認識中…";
    scanOverlay.classList.remove("hidden");
    resultPlaceholder.classList.remove("hidden");
    resultText.classList.add("hidden");
    copyBtn.classList.add("hidden");
    progressWrap.classList.remove("hidden");
    progressBar.style.width = "0%";
    progressLabel.textContent = "ページ数を計算中…";

    try {
      const formData = new FormData();
      selectedFiles.forEach((f) => formData.append("files", f));

      const res = await fetch("/api/ocr", { method: "POST", body: formData });
      if (!res.ok) {
        const e = await res.json().catch(() => ({}));
        throw new Error(e.detail || "エラー (" + res.status + ")");
      }

      // NDJSON ストリームを読み取り
      const reader = res.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let totalPages = 0;

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });

        // 改行区切りで各行を処理
        const lines = buffer.split("\n");
        buffer = lines.pop(); // 未完成の最後の行はバッファに残す
        for (const line of lines) {
          if (!line.trim()) continue;
          const msg = JSON.parse(line);

          if (msg.type === "total") {
            totalPages = msg.totalPages;
            progressLabel.textContent = "0 / " + totalPages;
            progressBar.style.width = "0%";
          } else if (msg.type === "progress") {
            const pct = Math.round((msg.processed / msg.totalPages) * 100);
            progressBar.style.width = pct + "%";
            progressLabel.textContent = msg.processed + " / " + msg.totalPages;
          } else if (msg.type === "result") {
            ocrResult = msg;
            progressBar.style.width = "100%";
            progressLabel.textContent = ocrResult.totalPages + " / " + ocrResult.totalPages;
            buildPageSelect();
            showPage("all");
          }
        }
      }

      // バッファに残ったデータを処理
      if (buffer.trim()) {
        const msg = JSON.parse(buffer);
        if (msg.type === "result") {
          ocrResult = msg;
          progressBar.style.width = "100%";
          progressLabel.textContent = ocrResult.totalPages + " / " + ocrResult.totalPages;
          buildPageSelect();
          showPage("all");
        }
      }
    } catch (err) {
      resultPlaceholder.classList.add("hidden");
      resultText.classList.remove("hidden");
      resultText.textContent = "エラー: " + err.message;
    } finally {
      scanOverlay.classList.add("hidden");
      ocrBtn.disabled = false;
      ocrBtn.classList.remove("loading");
      ocrBtn.textContent = "OCR 実行";
    }
  });

  // ========== Page select (dropdown) ==========

  function buildPageSelect() {
    pageSelect.innerHTML = "";
    const opt = document.createElement("option");
    opt.value = "all";
    opt.textContent = "すべて (" + (ocrResult ? ocrResult.totalPages : 0) + " ページ)";
    pageSelect.appendChild(opt);

    if (ocrResult && ocrResult.pages) {
      ocrResult.pages.forEach((p, i) => {
        const o = document.createElement("option");
        o.value = String(i);
        o.textContent = p.pageName || ("ページ " + (i + 1));
        pageSelect.appendChild(o);
      });
    }
  }

  pageSelect.addEventListener("change", () => showPage(pageSelect.value));

  function showPage(key) {
    resultPlaceholder.classList.add("hidden");
    resultText.classList.remove("hidden");
    copyBtn.classList.remove("hidden");
    if (!ocrResult) { resultText.textContent = ""; return; }
    if (key === "all") {
      resultText.textContent = ocrResult.fullText || "（テキストが検出されませんでした）";
    } else {
      const p = ocrResult.pages[parseInt(key, 10)];
      resultText.textContent = p ? (p.fullText || "（検出なし）") : "";
    }
  }

  // ========== Reset ==========

  resetBtn.addEventListener("click", resetAll);

  function resetAll() {
    selectedFiles = []; previewIdx = 0; ocrResult = null;
    pdfDoc = null; pdfPageNum = 1;
    fileInput.value = "";
    previewImg.src = ""; previewImg.classList.remove("hidden");
    pdfCanvas.classList.add("hidden");
    pdfPager.classList.add("hidden");
    workSection.classList.add("hidden");
    uploadArea.classList.remove("hidden");
    resultPlaceholder.classList.remove("hidden");
    resultText.classList.add("hidden");
    copyBtn.classList.add("hidden");
    progressWrap.classList.add("hidden");
    resultText.textContent = "";
    pageSelect.innerHTML = '<option value="all">すべて</option>';
  }

  // ========== Copy ==========

  copyBtn.addEventListener("click", async () => {
    const text = resultText.textContent;
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      copyBtn.textContent = "コピーしました \u2713";
      setTimeout(() => { copyBtn.textContent = "テキストをコピー"; }, 1500);
    } catch {
      const ta = document.createElement("textarea");
      ta.value = text; document.body.appendChild(ta); ta.select();
      document.execCommand("copy"); document.body.removeChild(ta);
      copyBtn.textContent = "コピーしました \u2713";
      setTimeout(() => { copyBtn.textContent = "テキストをコピー"; }, 1500);
    }
  });
  // ========== Screen Capture ==========

  async function captureScreen() {
    try {
      const stream = await navigator.mediaDevices.getDisplayMedia({
        video: { cursor: "never" },
        audio: false,
      });
      // Grab a single frame
      const track = stream.getVideoTracks()[0];
      const imageCapture = new ImageCapture(track);
      const bitmap = await imageCapture.grabFrame();
      track.stop(); // stop sharing immediately

      // Draw to offscreen canvas and convert to Blob
      const canvas = document.createElement("canvas");
      canvas.width = bitmap.width;
      canvas.height = bitmap.height;
      const ctx = canvas.getContext("2d");
      ctx.drawImage(bitmap, 0, 0);
      bitmap.close();

      const blob = await new Promise((resolve) =>
        canvas.toBlob(resolve, "image/png")
      );
      const file = new File([blob], "capture_" + Date.now() + ".png", {
        type: "image/png",
      });

      // Add as a selected file and show preview
      addFiles([file]);
    } catch (err) {
      if (err.name !== "NotAllowedError") {
        console.error("Capture failed:", err);
      }
      // User cancelled — do nothing
    }
  }

  captureBtn.addEventListener("click", captureScreen);
  captureBtnWork.addEventListener("click", captureScreen);

  // ========== Clipboard Paste (Ctrl+V) ==========

  const pasteToast = document.getElementById("paste-toast");
  let toastTimer = null;

  function showPasteToast() {
    pasteToast.classList.add("show");
    if (toastTimer) clearTimeout(toastTimer);
    toastTimer = setTimeout(() => pasteToast.classList.remove("show"), 2000);
  }

  document.addEventListener("paste", (e) => {
    const items = e.clipboardData && e.clipboardData.items;
    if (!items) return;
    for (const item of items) {
      if (item.type.startsWith("image/")) {
        e.preventDefault();
        const blob = item.getAsFile();
        if (!blob) continue;
        const file = new File([blob], "paste_" + Date.now() + ".png", {
          type: blob.type || "image/png",
        });
        addFiles([file]);
        showPasteToast();
        return;
      }
    }
  });

})();
