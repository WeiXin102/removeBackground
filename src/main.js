import { AutoModel, AutoProcessor, RawImage, env } from '@xenova/transformers';

// ===== Configure transformers.js =====
env.allowLocalModels = false;
env.allowRemoteModels = true;

// WASM file path: use local node_modules in dev, /wasm/ in production
env.backends.onnx.wasm.wasmPaths = import.meta.env.DEV
  ? '/node_modules/@xenova/transformers/dist/'
  : '/wasm/';
env.backends.onnx.wasm.proxy = false;
env.backends.onnx.wasm.numThreads = 1;

// ===== Model IDs =====
const REMOTE_MODEL_ID = 'briaai/RMBG-1.4';
const LOCAL_MODEL_ID = 'model'; // corresponds to public/model/ directory

// ===== State =====
let model = null;
let processor = null;
let isProcessing = false;
let useLocalModel = false;

// ===== Fetch Interceptor for local ONNX redirect =====
// @xenova/transformers always looks for ONNX files in an `onnx/` subfolder.
// We intercept the fetch request and redirect to the flat /model/ directory.
let _originalFetch = null;

function installFetchInterceptor() {
  if (_originalFetch) return; // already installed
  _originalFetch = window.fetch.bind(window);
  window.fetch = async (input, init) => {
    let url = '';
    if (typeof input === 'string') url = input;
    else if (input instanceof URL) url = input.href;
    else if (input instanceof Request) url = input.url;

    // Redirect: /model/onnx/xxx.onnx  →  /model/xxx.onnx
    if (url.includes('/model/onnx/')) {
      const redirected = url.replace('/model/onnx/', '/model/');
      return _originalFetch(redirected, init);
    }
    return _originalFetch(input, init);
  };
}

function uninstallFetchInterceptor() {
  if (_originalFetch) {
    window.fetch = _originalFetch;
    _originalFetch = null;
  }
}

// ===== DOM Elements =====
const uploadSection = document.getElementById('uploadSection');
const processingSection = document.getElementById('processingSection');
const uploadArea = document.getElementById('uploadArea');
const selectBtn = document.getElementById('selectBtn');
const fileInput = document.getElementById('fileInput');
const originalImage = document.getElementById('originalImage');
const resultImage = document.getElementById('resultImage');
const downloadBtn = document.getElementById('downloadBtn');
const resetBtn = document.getElementById('resetBtn');
const loadingState = document.getElementById('loadingState');
const statusText = document.getElementById('statusText');
const progressBarContainer = document.getElementById('progressBarContainer');
const progressBar = document.getElementById('progressBar');
const progressHint = document.getElementById('progressHint');
const remoteModeBtn = document.getElementById('remoteModeBtn');
const localModeBtn = document.getElementById('localModeBtn');
const toggleHint = document.getElementById('toggleHint');

// ===== Model Mode Toggle =====
function setModelMode(isLocal) {
  if (useLocalModel === isLocal) return;

  useLocalModel = isLocal;
  // Reset cached model when switching modes
  model = null;
  processor = null;

  if (isLocal) {
    env.allowLocalModels = true;
    env.allowRemoteModels = false;
    env.localModelPath = '/';
    installFetchInterceptor();
    remoteModeBtn.classList.remove('active');
    localModeBtn.classList.add('active');
    toggleHint.textContent = '从本地加载: /model/model_quantized.onnx';
    toggleHint.classList.add('local');
  } else {
    env.allowLocalModels = false;
    env.allowRemoteModels = true;
    uninstallFetchInterceptor();
    remoteModeBtn.classList.add('active');
    localModeBtn.classList.remove('active');
    toggleHint.textContent = '自动从 HuggingFace 下载（首次约 170MB）';
    toggleHint.classList.remove('local');
  }
}

// Toggle button events
remoteModeBtn.addEventListener('click', (e) => {
  e.stopPropagation();
  setModelMode(false);
});

localModeBtn.addEventListener('click', (e) => {
  e.stopPropagation();
  setModelMode(true);
});

// ===== Model Loading =====
async function loadModel() {
  if (model && processor) return;

  const modelId = useLocalModel ? LOCAL_MODEL_ID : REMOTE_MODEL_ID;
  const hint = useLocalModel
    ? '正在从本地加载 /model/model_quantized.onnx'
    : '首次加载需要下载模型文件，请耐心等待（约 170MB）';

  updateStatus('正在加载 AI 模型...', true);
  showProgress(0, hint);

  try {
    model = await AutoModel.from_pretrained(modelId, {
      config: { model_type: 'custom' },
      progress_callback: (progress) => {
        if (progress.status === 'downloading') {
          const pct = Math.round((progress.loaded / progress.total) * 100);
          const label = useLocalModel ? '正在加载' : '正在下载模型';
          showProgress(
            pct,
            `${label}: ${formatBytes(progress.loaded)} / ${formatBytes(progress.total)}`
          );
        } else if (progress.status === 'loading') {
          updateStatus('正在加载模型权重...', true);
        }
      },
    });

    processor = await AutoProcessor.from_pretrained(modelId, {
      config: {
        do_normalize: true,
        do_pad: false,
        do_rescale: true,
        do_resize: true,
        image_mean: [0.5, 0.5, 0.5],
        feature_extractor_type: 'ImageFeatureExtractor',
        image_std: [1, 1, 1],
        resample: 2,
        rescale_factor: 0.00392156862745098,
        size: { width: 1024, height: 1024 },
      },
    });

    hideProgress();
    updateStatus('模型加载完成', false);
  } catch (error) {
    throw new Error(`模型加载失败: ${error.message}`);
  }
}

// ===== Background Removal =====
async function removeBackground(imageFile) {
  if (isProcessing) return;
  isProcessing = true;

  try {
    // Show processing section
    uploadSection.style.display = 'none';
    processingSection.style.display = 'block';
    loadingState.style.display = 'flex';
    resultImage.style.display = 'none';
    downloadBtn.style.display = 'none';

    // Show original image
    const objectUrl = URL.createObjectURL(imageFile);
    originalImage.src = objectUrl;

    // Load model if needed
    await loadModel();

    // Process image
    updateStatus('正在处理图片...', true);
    hideProgress();

    const image = await RawImage.fromURL(objectUrl);

    // Pre-process image
    const { pixel_values } = await processor(image);

    // Run model
    const { output } = await model({ input: pixel_values });

    // Resize mask to original size
    const mask = await RawImage.fromTensor(output[0].mul(255).to('uint8')).resize(
      image.width,
      image.height
    );

    // Create output canvas
    const canvas = document.createElement('canvas');
    canvas.width = image.width;
    canvas.height = image.height;
    const ctx = canvas.getContext('2d');

    // Draw original image
    ctx.drawImage(image.toCanvas(), 0, 0);

    // Apply mask to alpha channel
    const pixelData = ctx.getImageData(0, 0, image.width, image.height);
    for (let i = 0; i < mask.data.length; ++i) {
      pixelData.data[4 * i + 3] = mask.data[i];
    }
    ctx.putImageData(pixelData, 0, 0);

    // Show result
    const resultDataUrl = canvas.toDataURL('image/png');
    resultImage.src = resultDataUrl;
    resultImage.style.display = 'block';
    loadingState.style.display = 'none';

    // Setup download button
    downloadBtn.style.display = 'inline-flex';
    const fileName = imageFile.name.replace(/\.[^.]+$/, '') + '_no_bg.png';
    downloadBtn.onclick = () => {
      const a = document.createElement('a');
      a.href = resultDataUrl;
      a.download = fileName;
      a.click();
    };

    URL.revokeObjectURL(objectUrl);
  } catch (error) {
    console.error(error);
    updateStatus(`处理失败: ${error.message}`, false);
    showErrorState(error.message);
  } finally {
    isProcessing = false;
  }
}

// ===== UI Helpers =====
function showErrorState(message) {
  const spinner = loadingState.querySelector('.spinner');
  if (spinner) spinner.style.display = 'none';
  progressBarContainer.style.display = 'none';
  statusText.textContent = `❌ 处理失败: ${message}`;
  statusText.style.color = '#ef4444';
  progressHint.textContent = '请刷新页面重试';
}

function updateStatus(text, showSpinner = true) {
  statusText.textContent = text;
  statusText.style.color = '';
  const spinner = loadingState.querySelector('.spinner');
  if (spinner) spinner.style.display = showSpinner ? 'block' : 'none';
}

function showProgress(percentage, hint = '') {
  progressBarContainer.style.display = 'block';
  progressBar.style.width = `${percentage}%`;
  progressHint.textContent = hint;
}

function hideProgress() {
  progressBarContainer.style.display = 'none';
  progressHint.textContent = '';
}

function formatBytes(bytes) {
  if (bytes === 0) return '0 B';
  const k = 1024;
  const sizes = ['B', 'KB', 'MB', 'GB'];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  return parseFloat((bytes / Math.pow(k, i)).toFixed(1)) + ' ' + sizes[i];
}

function handleFile(file) {
  if (!file) return;
  if (!file.type.startsWith('image/')) {
    alert('请选择图片文件（JPG、PNG、WebP 等）');
    return;
  }
  if (file.size > 20 * 1024 * 1024) {
    alert('图片文件不能超过 20MB');
    return;
  }
  removeBackground(file);
}

// ===== Event Listeners =====

selectBtn.addEventListener('click', (e) => {
  e.stopPropagation();
  fileInput.click();
});

fileInput.addEventListener('change', (e) => {
  const file = e.target.files[0];
  if (file) handleFile(file);
  fileInput.value = '';
});

uploadArea.addEventListener('dragover', (e) => {
  e.preventDefault();
  e.stopPropagation();
  uploadArea.classList.add('drag-over');
});

uploadArea.addEventListener('dragleave', (e) => {
  if (!uploadArea.contains(e.relatedTarget)) {
    uploadArea.classList.remove('drag-over');
  }
});

uploadArea.addEventListener('drop', (e) => {
  e.preventDefault();
  e.stopPropagation();
  uploadArea.classList.remove('drag-over');
  const file = e.dataTransfer.files[0];
  if (file) handleFile(file);
});

uploadArea.addEventListener('click', (e) => {
  if (e.target.closest('#selectBtn')) return;
  if (e.target.closest('.model-toggle-wrap')) return;
  fileInput.click();
});

resetBtn.addEventListener('click', () => {
  processingSection.style.display = 'none';
  uploadSection.style.display = 'block';
  originalImage.src = '';
  resultImage.src = '';
  resultImage.style.display = 'none';
  downloadBtn.style.display = 'none';
  loadingState.style.display = 'flex';

  const spinner = loadingState.querySelector('.spinner');
  if (spinner) spinner.style.display = 'block';
  statusText.style.color = '';
  statusText.textContent = '正在初始化 AI 模型...';
  progressBarContainer.style.display = 'none';
  progressHint.textContent = '';
});

document.addEventListener('paste', (e) => {
  const items = e.clipboardData?.items;
  if (!items) return;
  for (const item of items) {
    if (item.type.startsWith('image/')) {
      const file = item.getAsFile();
      if (file) handleFile(file);
      break;
    }
  }
});
