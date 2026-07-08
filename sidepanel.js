/**
 * LiteRT-LM Local WebGPU Chatbot Chrome Extension
 * Developed by: Kevin B. McLaughlin
 * Year: 2026
 * 
 * Runs local AI inference with memory-safe stream loading on WebGPU.
 */

// --- WebGPU iGPU & Linux Subgroup Stability Patch ---
// Suppresses the 'subgroups' feature on Linux/Ubuntu or Intel GPUs to avoid driver-level shader crashes.
(function() {
  if (typeof navigator !== 'undefined' && navigator.gpu && navigator.gpu.requestAdapter) {
    const originalRequestAdapter = navigator.gpu.requestAdapter;
    navigator.gpu.requestAdapter = async function(options) {
      const adapter = await originalRequestAdapter.call(navigator.gpu, options);
      if (adapter) {
        let disableSubgroups = navigator.userAgent.toLowerCase().includes('linux');
        
        try {
          const info = await adapter.requestAdapterInfo();
          const vendor = (info.vendor || "").toLowerCase();
          const device = (info.device || "").toLowerCase();
          if (vendor.includes('intel') || device.includes('intel')) {
            disableSubgroups = true;
          }
        } catch (e) {}
        
        if (disableSubgroups && adapter.features) {
          console.log("LiteRT Patch: Hiding 'subgroups' feature from adapter to prevent shader compilation crashes/loops.");
          
          // Override has method on this adapter's features instance
          const originalHas = adapter.features.has;
          adapter.features.has = function(value) {
            if (value === 'subgroups') return false;
            return originalHas.call(adapter.features, value);
          };
          
          // Override Symbol.iterator to filter out 'subgroups'
          if (adapter.features[Symbol.iterator]) {
            const originalIterator = adapter.features[Symbol.iterator];
            adapter.features[Symbol.iterator] = function* () {
              for (const item of originalIterator.call(adapter.features)) {
                if (item !== 'subgroups') yield item;
              }
            };
          }
        }
      }
      return adapter;
    };
  }
})();

import { FilesetResolver as GenAIFilesetResolver, LlmInference } from '@mediapipe/tasks-genai';
import { FilesetResolver as TextFilesetResolver, TextEmbedder } from '@mediapipe/tasks-text';
import { Engine as LiteRTEngine, loadLiteRtLm } from '@litert-lm/core';
import MiniSearch from 'minisearch';
import { marked } from 'marked';

console.log("LiteRT Sidepanel (Developed by Kevin B. McLaughlin) Loaded - Cache & Download Manager Active!");

// DOM Elements
const statusIndicator = document.getElementById('status-indicator');
const chatContainer = document.getElementById('chat-container');
const promptInput = document.getElementById('prompt-input');
const sendBtn = document.getElementById('send-btn');
const inputArea = document.getElementById('input-area');
const modelManager = document.getElementById('model-manager');
const activeModelsBadge = document.getElementById('active-models-badge');
const headerClearBtn = document.getElementById('header-clear-btn');

// LLM Section DOM Elements
const llmModelSelect = document.getElementById('llm-model-select');
const llmCacheStatus = document.getElementById('llm-cache-status');
const llmDownloadBtn = document.getElementById('llm-download-btn');
const llmUploadBtn = document.getElementById('llm-upload-btn');
const llmDeleteBtn = document.getElementById('llm-delete-btn');
const llmFileInput = document.getElementById('llm-file-input');

// Embedding Section DOM Elements
const embedModelSelect = document.getElementById('embed-model-select');
const embedCacheStatus = document.getElementById('embed-cache-status');
const embedDownloadBtn = document.getElementById('embed-download-btn');
const embedUploadBtn = document.getElementById('embed-upload-btn');
const embedDeleteBtn = document.getElementById('embed-delete-btn');
const embedFileInput = document.getElementById('embed-file-input');

// Download Progress DOM Elements
const downloadProgressContainer = document.getElementById('download-progress-container');
const downloadPercentage = document.getElementById('download-percentage');
const downloadBytes = document.getElementById('download-bytes');
const progressBarFill = document.getElementById('progress-bar-fill');
const downloadSpeed = document.getElementById('download-speed');
const downloadEta = document.getElementById('download-eta');
const cancelBtn = document.getElementById('cancel-btn');

// Main Loader DOM Elements
const mainLoadBtn = document.getElementById('main-load-btn');
const globalStatusText = document.getElementById('global-status-text');

// Temperature Control DOM Elements
const tempSlider = document.getElementById('temp-slider');
const tempValueDisplay = document.getElementById('temp-value-display');
const tempBadge = document.getElementById('temp-badge');
const tempGuidance = document.getElementById('temp-guidance');

let currentTemperature = 0.4;
try {
  const storedTemp = localStorage.getItem('litert_model_temperature');
  if (storedTemp !== null) {
    currentTemperature = parseFloat(storedTemp);
  }
} catch (e) {
  console.warn("localStorage not available:", e);
}

// App variables
let llmInference = null;
let textEmbedder = null;
let downloadAbortController = null;
let chatHistory = [];
let currentBotMessageNode = null;

function updateAgentStatus(text) {
  if (currentBotMessageNode) {
    currentBotMessageNode.textContent = text;
  }
}


// Hybrid Search Database state
let pageSegments = [];
let miniSearch = null;
let segmentEmbeddings = []; // array of { id, vector }

// --- Temperature Control Helpers ---

function updateTemperatureUI(val) {
  if (tempValueDisplay) {
    tempValueDisplay.innerHTML = `Temperature: <strong>${val.toFixed(1)}</strong>`;
  }
  
  let badgeText = 'balanced';
  let badgeClass = 'balanced';
  let descText = 'Balanced and standard. Good for general chat, summaries, and structured tasks.';
  
  if (val === 0) {
    badgeText = 'precise';
    badgeClass = 'precise';
    descText = 'Deterministic and focused. Ideal for coding, mathematics, and strict instructions.';
  } else if (val > 0 && val <= 0.3) {
    badgeText = 'focused';
    badgeClass = 'focused';
    descText = 'Highly structured, minimal randomness. Best for factual Q&A and exact information extraction.';
  } else if (val > 0.3 && val <= 0.6) {
    badgeText = 'balanced';
    badgeClass = 'balanced';
    descText = 'Balanced and standard. Good for general chat, summaries, and structured tasks.';
  } else if (val > 0.6 && val <= 1.0) {
    badgeText = 'creative';
    badgeClass = 'creative';
    descText = 'Creative and fluent. Better for brainstorming, creative writing, and open-ended conversation.';
  } else {
    badgeText = 'exploratory';
    badgeClass = 'exploratory';
    descText = 'Exploratory and highly random. Responses can be unpredictable or occasionally lose coherence.';
  }
  
  if (tempBadge) {
    tempBadge.textContent = badgeText;
    tempBadge.className = `temp-badge ${badgeClass}`;
  }
  if (tempGuidance) {
    tempGuidance.textContent = descText;
  }
}

// Model Configuration Catalog
const LLM_MODELS = {
  'gemma-4-e2b-it': {
    name: 'Gemma-4-E2B-it',
    url: 'https://huggingface.co/litert-community/gemma-4-E2B-it-litert-lm/resolve/main/gemma-4-E2B-it-web.task',
    key: 'gemma-4-e2b-it',
    sizeLabel: '2.0 GB'
  },
  'gemma-4-e4b-it': {
    name: 'Gemma-4-E4B-it',
    url: 'https://huggingface.co/litert-community/gemma-4-E4B-it-litert-lm/resolve/main/gemma-4-E4B-it-web.task',
    key: 'gemma-4-e4b-it',
    sizeLabel: '3.0 GB'
  }
  /*
   * The following large models are currently disabled because they are incompatible with the WebGPU WASM runtime.
   * We retain their configurations here for documentation and future reference:
   * 
   * 1. 'gemma-4-12b-it':
   *    - Failure: "Failed to initialize model: Streaming kTfLiteAudioEncoderHw models is not supported yet."
   *    - Cause: Gemma 4 12B IT is a multimodal model containing a hardware-accelerated audio encoder.
   *             To run in WASM without exceeding heap limits, the engine streams it. However, the C++ WASM
   *             streaming loader does not yet support the kTfLiteAudioEncoderHw subcomponent.
   * 
   * 2. 'qwen3-8b':
   *    - Failure: "Failed to initialize model: Streaming HF_Tokenizer_Zlib section is not supported yet."
   *    - Cause: Qwen3-8B uses a compressed Hugging Face tokenizer section (HF_Tokenizer_Zlib).
   *             The C++ WASM streaming loader does not support parsing compressed Hugging Face tokenizers incrementally.
   * 
   * 3. 'qwen3-14b':
   *    - Failure: Same as 'qwen3-8b' due to HF_Tokenizer_Zlib streaming tokenizer format restriction.
   *
  , 'gemma-4-12b-it': {
    name: 'Gemma-4-12B-it',
    url: 'https://huggingface.co/litert-community/gemma-4-12B-it-litert-lm/resolve/main/gemma-4-12B-it.litertlm',
    key: 'gemma-4-12b-it',
    sizeLabel: '6.10 GB'
  },
  'qwen3-8b': {
    name: 'Qwen3-8B',
    url: 'https://huggingface.co/litert-community/Qwen3-8B/resolve/main/qwen3_8b_mixed_int4.litertlm',
    key: 'qwen3-8b',
    sizeLabel: '4.55 GB'
  },
  'qwen3-14b': {
    name: 'Qwen3-14B',
    url: 'https://huggingface.co/litert-community/Qwen3-14B/resolve/main/qwen3_14b_mixed_int4.litertlm',
    key: 'qwen3-14b',
    sizeLabel: '8.06 GB'
  }
  */
};

const EMBED_MODELS = {
  'universal-sentence-encoder': {
    name: 'Universal Sentence Encoder (Lightweight)',
    url: 'https://storage.googleapis.com/mediapipe-models/text_embedder/universal_sentence_encoder/float32/1/universal_sentence_encoder.tflite',
    key: 'universal-sentence-encoder',
    sizeLabel: '6 MB'
  },
  'mobilebert-embed': {
    name: 'MobileBERT Embedder (High Accuracy)',
    url: 'https://storage.googleapis.com/mediapipe-models/text_embedder/bert_embedder/float32/1/bert_embedder.tflite',
    key: 'mobilebert-embed',
    sizeLabel: '25 MB'
  }
};

let currentLlmKey = 'gemma-4-e4b-it';
let currentEmbedKey = 'mobilebert-embed';

const DB_NAME = 'LiteRTModelCache';
const STORE_NAME = 'models';
const HISTORY_STORE_NAME = 'chat_history';

// --- IndexedDB Cache Helpers ---

function openDB() {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(DB_NAME, 2); // Upgraded to Version 2
    request.onupgradeneeded = (e) => {
      const db = e.target.result;
      if (!db.objectStoreNames.contains(STORE_NAME)) {
        db.createObjectStore(STORE_NAME);
      }
      if (!db.objectStoreNames.contains(HISTORY_STORE_NAME)) {
        db.createObjectStore(HISTORY_STORE_NAME, { keyPath: 'id' });
      }
    };
    request.onsuccess = (e) => resolve(e.target.result);
    request.onerror = (e) => reject(e.target.error);
  });
}

async function getCachedModel(modelKey) {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const transaction = db.transaction(STORE_NAME, 'readonly');
    const store = transaction.objectStore(STORE_NAME);
    const request = store.get(modelKey);
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

async function saveModelToCache(blob, modelKey) {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const transaction = db.transaction(STORE_NAME, 'readwrite');
    const store = transaction.objectStore(STORE_NAME);
    const request = store.put(blob, modelKey);
    request.onsuccess = () => resolve();
    request.onerror = () => reject(request.error);
  });
}

async function deleteCachedModel(modelKey) {
  const db = await openDB();
  return new Promise((resolve, reject) => {
    const transaction = db.transaction(STORE_NAME, 'readwrite');
    const store = transaction.objectStore(STORE_NAME);
    const request = store.delete(modelKey);
    request.onsuccess = () => resolve();
    request.onerror = () => reject(request.error);
  });
}

// --- History Store Helpers for Semantic Search ---

async function saveMessageToHistory(role, text) {
  try {
    const db = await openDB();
    const id = `msg-${Date.now()}-${Math.random().toString(36).substr(2, 9)}`;
    
    let vector = null;
    if (textEmbedder) {
      try {
        const embedResult = textEmbedder.embed(text);
        if (embedResult && embedResult.embeddings && embedResult.embeddings.length > 0) {
          const emb = embedResult.embeddings[0];
          const rawVector = emb.floatEmbedding || emb.quantizedEmbedding;
          if (rawVector) {
            vector = Array.from(rawVector);
          }
        }
      } catch (err) {
        console.warn("[History DB] Failed to embed message for long-term memory:", err);
      }
    }

    const messageRecord = {
      id,
      timestamp: Date.now(),
      role,
      text,
      vector
    };

    return new Promise((resolve, reject) => {
      const transaction = db.transaction(HISTORY_STORE_NAME, 'readwrite');
      const store = transaction.objectStore(HISTORY_STORE_NAME);
      const request = store.put(messageRecord);
      request.onsuccess = () => resolve();
      request.onerror = () => reject(request.error);
    });
  } catch (err) {
    console.error("[History DB] Error saving message to history:", err);
  }
}

async function getAllHistoryMessages() {
  try {
    const db = await openDB();
    return new Promise((resolve, reject) => {
      const transaction = db.transaction(HISTORY_STORE_NAME, 'readonly');
      const store = transaction.objectStore(HISTORY_STORE_NAME);
      const request = store.getAll();
      request.onsuccess = () => resolve(request.result || []);
      request.onerror = () => reject(request.error);
    });
  } catch (err) {
    console.error("[History DB] Error getting history messages:", err);
    return [];
  }
}

async function clearHistoryDB() {
  try {
    const db = await openDB();
    return new Promise((resolve, reject) => {
      const transaction = db.transaction(HISTORY_STORE_NAME, 'readwrite');
      const store = transaction.objectStore(HISTORY_STORE_NAME);
      const request = store.clear();
      request.onsuccess = () => resolve();
      request.onerror = () => reject(request.error);
    });
  } catch (err) {
    console.error("[History DB] Error clearing history DB:", err);
  }
}

// --- Cache & UI State Manager ---

async function checkCache() {
  const llmConfig = LLM_MODELS[currentLlmKey];
  const embedConfig = EMBED_MODELS[currentEmbedKey];

  try {
    statusIndicator.textContent = 'Checking Cache...';
    statusIndicator.className = 'status loading';

    // Disable selectors during cache check to avoid race conditions
    llmModelSelect.disabled = true;
    embedModelSelect.disabled = true;

    const llmCached = await getCachedModel(currentLlmKey);
    const embedCached = await getCachedModel(currentEmbedKey);

    llmModelSelect.disabled = false;
    embedModelSelect.disabled = false;

    // Update LLM Cache UI
    if (llmCached) {
      llmCacheStatus.textContent = "Cached locally";
      llmCacheStatus.className = "sub-cache-status cached";
      llmDownloadBtn.classList.add('hidden');
      llmUploadBtn.classList.add('hidden');
      llmDeleteBtn.classList.remove('hidden');
    } else {
      llmCacheStatus.textContent = `Not downloaded (${llmConfig.sizeLabel})`;
      llmCacheStatus.className = "sub-cache-status missing";
      llmDownloadBtn.textContent = `Download (${llmConfig.sizeLabel})`;
      llmDownloadBtn.classList.remove('hidden');
      llmUploadBtn.classList.remove('hidden');
      llmDeleteBtn.classList.add('hidden');
    }

    // Update Embedder Cache UI
    if (embedCached) {
      embedCacheStatus.textContent = "Cached locally";
      embedCacheStatus.className = "sub-cache-status cached";
      embedDownloadBtn.classList.add('hidden');
      embedUploadBtn.classList.add('hidden');
      embedDeleteBtn.classList.remove('hidden');
    } else {
      embedCacheStatus.textContent = `Not downloaded (${embedConfig.sizeLabel})`;
      embedCacheStatus.className = "sub-cache-status missing";
      embedDownloadBtn.textContent = `Download (${embedConfig.sizeLabel})`;
      embedDownloadBtn.classList.remove('hidden');
      embedUploadBtn.classList.remove('hidden');
      embedDeleteBtn.classList.add('hidden');
    }

    // Update Main Load Button & Global Status
    if (llmCached && embedCached) {
      mainLoadBtn.disabled = false;
      globalStatusText.textContent = "Both models ready. Click to initialize and start chat!";
      statusIndicator.textContent = 'Cached';
      statusIndicator.className = 'status ready';
    } else {
      mainLoadBtn.disabled = true;
      globalStatusText.textContent = "Please download or load both models to start the chat.";
      statusIndicator.textContent = 'Not Ready';
      statusIndicator.className = 'status loading';
    }

  } catch (error) {
    console.error('Error checking cache:', error);
    globalStatusText.textContent = `Cache check failed: ${error.message}`;
    statusIndicator.textContent = 'Error';
    statusIndicator.className = 'status error';
    
    llmModelSelect.disabled = false;
    embedModelSelect.disabled = false;
  }
}

// --- Download Manager ---

async function downloadModel(modelKey, config) {
  try {
    downloadAbortController = new AbortController();
    
    // Disable inputs and select boxes
    llmModelSelect.disabled = true;
    embedModelSelect.disabled = true;
    
    // Hide download/upload/delete buttons in both sections during download to keep progress clean
    document.querySelectorAll('.section-buttons button').forEach(btn => btn.classList.add('hidden'));
    mainLoadBtn.disabled = true;
    
    downloadProgressContainer.classList.remove('hidden');
    globalStatusText.textContent = `Downloading ${config.name}...`;
    statusIndicator.textContent = 'Downloading...';
    statusIndicator.className = 'status loading';

    // Reset progress bar
    progressBarFill.style.width = '0%';
    downloadPercentage.textContent = '0%';
    downloadBytes.textContent = '0.00 MB / 0.00 MB';
    downloadSpeed.textContent = '0.0 MB/s';
    downloadEta.textContent = 'Calculating ETA...';

    const response = await fetch(config.url, {
      signal: downloadAbortController.signal
    });

    if (!response.ok) {
      throw new Error(`Failed to fetch model: HTTP ${response.status} ${response.statusText}`);
    }

    const reader = response.body.getReader();
    const contentLength = parseInt(response.headers.get('Content-Length'), 10);
    
    if (isNaN(contentLength)) {
      throw new Error('Content-Length header is missing or invalid.');
    }

    const chunks = [];
    let receivedLength = 0;
    const startTime = Date.now();
    let lastUpdate = Date.now();

    while (true) {
      const { done, value } = await reader.read();

      if (done) {
        break;
      }

      chunks.push(value);
      receivedLength += value.length;

      const now = Date.now();
      if (now - lastUpdate > 100) {
        const percent = ((receivedLength / contentLength) * 100).toFixed(1);
        const receivedMB = (receivedLength / (1024 * 1024)).toFixed(2);
        const totalMB = (contentLength / (1024 * 1024)).toFixed(2);
        
        const durationSec = (now - startTime) / 1000;
        const speedBps = durationSec > 0 ? receivedLength / durationSec : 0;
        const speedMBps = (speedBps / (1024 * 1024)).toFixed(2);
        
        const remainingBytes = contentLength - receivedLength;
        const etaSec = speedBps > 0 ? Math.ceil(remainingBytes / speedBps) : 0;
        let etaText = 'Calculating...';
        if (etaSec > 0) {
          const m = Math.floor(etaSec / 60);
          const s = etaSec % 60;
          etaText = m > 0 ? `${m}m ${s}s remaining` : `${s}s remaining`;
        }

        progressBarFill.style.width = `${percent}%`;
        downloadPercentage.textContent = `${percent}%`;
        downloadBytes.textContent = `${receivedMB} MB / ${totalMB} MB`;
        downloadSpeed.textContent = `${speedMBps} MB/s`;
        downloadEta.textContent = etaText;

        lastUpdate = now;
      }
    }

    progressBarFill.style.width = '100%';
    downloadPercentage.textContent = '100%';
    globalStatusText.textContent = `Saving ${config.name} to local database...`;
    statusIndicator.textContent = 'Saving Cache...';

    const blob = new Blob(chunks);
    await saveModelToCache(blob, modelKey);
    console.log(`Model successfully saved to IndexedDB Cache under key: ${modelKey}`);

    downloadProgressContainer.classList.add('hidden');
    await checkCache();

  } catch (error) {
    downloadProgressContainer.classList.add('hidden');
    if (error.name === 'AbortError') {
      console.log('Download cancelled by user.');
      globalStatusText.textContent = 'Download cancelled.';
      statusIndicator.textContent = 'Cancelled';
      statusIndicator.className = 'status loading';
    } else {
      console.error('Download error:', error);
      globalStatusText.textContent = `Download failed: ${error.message}`;
      statusIndicator.textContent = 'Error';
      statusIndicator.className = 'status error';
    }
    
    await checkCache();
  }
}

// --- Deletion Helper ---

async function handleDelete(modelKey, config) {
  const confirmed = confirm(
    `Are you sure you want to delete the cached ${config.name}? ` +
    `This will clear ${config.sizeLabel} of disk space.`
  );
  if (!confirmed) return;
  
  try {
    statusIndicator.textContent = 'Deleting...';
    statusIndicator.className = 'status loading';
    
    // Close engine if active
    if (modelKey === currentLlmKey && llmInference) {
      try { llmInference.close(); } catch (e) {}
      llmInference = null;
    }
    if (modelKey === currentEmbedKey && textEmbedder) {
      try { textEmbedder.close(); } catch (e) {}
      textEmbedder = null;
    }

    await deleteCachedModel(modelKey);
    console.log(`Model cache deleted from IndexedDB for key: ${modelKey}`);
    
    // If active chat, reset it
    if (!chatContainer.classList.contains('hidden')) {
      resetChatSession();
    }
    
    await checkCache();
  } catch (error) {
    console.error('Deletion error:', error);
    alert(`Failed to delete cache: ${error.message}`);
    await checkCache();
  }
}

// --- Local File Import Helper ---

async function handleLocalImport(file, modelKey, config) {
  try {
    statusIndicator.textContent = 'Importing...';
    statusIndicator.className = 'status loading';
    globalStatusText.textContent = `Importing ${config.name} file...`;
    
    // Disable inputs
    llmModelSelect.disabled = true;
    embedModelSelect.disabled = true;
    document.querySelectorAll('.section-buttons button').forEach(btn => btn.classList.add('hidden'));
    mainLoadBtn.disabled = true;

    await saveModelToCache(file, modelKey);
    console.log(`Successfully saved local model file to cache under key: ${modelKey}`);
    await checkCache();
  } catch (error) {
    console.error("Failed to import local model:", error);
    alert(`Failed to import local model: ${error.message}`);
    await checkCache();
  }
}

// --- LiteRT Initialization ---

async function initModel() {
  // Close any existing model instances to free up GPU VRAM and CPU memory
  if (llmInference) {
    try {
      console.log("Closing existing LLM instance...");
      llmInference.close();
    } catch (e) {
      console.warn("Error closing existing LLM instance:", e);
    }
    llmInference = null;
  }
  if (textEmbedder) {
    try {
      console.log("Closing existing TextEmbedder instance...");
      textEmbedder.close();
    } catch (e) {
      console.warn("Error closing existing TextEmbedder instance:", e);
    }
    textEmbedder = null;
  }

  let objectUrl = null;
  try {
    statusIndicator.textContent = 'Initializing...';
    statusIndicator.className = 'status loading';
    globalStatusText.textContent = 'Reading models from disk cache...';
    
    llmModelSelect.disabled = true;
    embedModelSelect.disabled = true;
    document.querySelectorAll('.section-buttons button').forEach(btn => btn.disabled = true);
    mainLoadBtn.disabled = true;

    const llmBlob = await getCachedModel(currentLlmKey);
    const embedBlob = await getCachedModel(currentEmbedKey);

    if (!llmBlob || !embedBlob) {
      throw new Error("One or both selected models are missing from cache.");
    }

    // 1. Initialize GenAI/LiteRT LLM
    globalStatusText.textContent = 'Allocating WebGPU memory & compiling shaders (takes 5-15s)...';
    const wasmPath = chrome.runtime.getURL('wasm');
    objectUrl = URL.createObjectURL(llmBlob);

    const isLiteRTLM = currentLlmKey.endsWith('12b-it') || currentLlmKey.startsWith('qwen');

    if (isLiteRTLM) {
      console.log(`[LiteRT-LM] Initializing ${currentLlmKey} via @litert-lm/core...`);
      const localWasmPath = chrome.runtime.getURL('wasm/');
      try {
        await loadLiteRtLm(localWasmPath);
      } catch (err) {
        console.log("[LiteRT-LM] loadLiteRtLm status/message:", err.message);
      }

      const engine = await LiteRTEngine.create({
        model: objectUrl,
        mainExecutorSettings: {
          maxNumTokens: 3072
        }
      });
      const conversation = await engine.createConversation({
        sessionConfig: {
          samplerParams: {
            type: 1, // TOP_K
            temperature: currentTemperature,
            k: 40,
            seed: 101
          }
        }
      });
      
      llmInference = {
        generateResponse: async (prompt) => {
          const response = await conversation.sendMessage(prompt);
          if (response && response.content && response.content.length > 0) {
            return response.content[0].text;
          }
          return "";
        },
        close: () => {
          try {
            engine.delete();
          } catch (e) {
            console.error("Error deleting LiteRT-LM engine:", e);
          }
        }
      };
      console.log("[LiteRT-LM] Engine initialized successfully!");
    } else {
      console.log(`[MediaPipe] Initializing ${currentLlmKey} via legacy task API...`);
      const genAiFilesetResolver = await GenAIFilesetResolver.forGenAiTasks(wasmPath);

      llmInference = await LlmInference.createFromOptions(genAiFilesetResolver, {
          baseOptions: {
            modelAssetPath: objectUrl
          },
          maxTokens: 3072,
          topK: 40,
          temperature: currentTemperature,
          randomSeed: 101
      });
      console.log("[MediaPipe] LlmInference initialized successfully!");
    }

    // 2. Initialize Embedder
    globalStatusText.textContent = 'Loading Embedding Model...';
    const embedArrayBuffer = await embedBlob.arrayBuffer();
    const textFilesetResolver = await TextFilesetResolver.forTextTasks(wasmPath);
    textEmbedder = await TextEmbedder.createFromOptions(textFilesetResolver, {
      baseOptions: {
        modelAssetBuffer: new Uint8Array(embedArrayBuffer)
      }
    });
    console.log("Embedder initialized successfully!");

    // 3. Extract and Build Page Search Database
    globalStatusText.textContent = 'Building Hybrid Search Database...';
    await buildPageDatabase();

    statusIndicator.textContent = 'Ready';
    statusIndicator.className = 'status ready';
    
    // Update badge in header
    const llmName = LLM_MODELS[currentLlmKey].name;
    const embedName = EMBED_MODELS[currentEmbedKey].name.split(' ')[0] + ' ' + EMBED_MODELS[currentEmbedKey].name.split(' ')[1];
    activeModelsBadge.textContent = `LLM: ${llmName} | Embed: ${embedName}`;
    activeModelsBadge.classList.remove('hidden');

    const systemMessageP = chatContainer.querySelector('.system-message p');
    if (systemMessageP) {
      systemMessageP.textContent = `Welcome! I'm your local AI assistant running on ${LLM_MODELS[currentLlmKey].name} + ${EMBED_MODELS[currentEmbedKey].name}. I can read the current page.`;
    }

    // Show Chat Panel
    modelManager.classList.add('hidden');
    chatContainer.classList.remove('hidden');
    inputArea.classList.remove('hidden');
    headerClearBtn.classList.remove('hidden');
    
    sendBtn.disabled = false;
    promptInput.value = '';
    promptInput.focus();

  } catch (error) {
    console.error('Model initialization error:', error);
    statusIndicator.textContent = 'Error';
    statusIndicator.className = 'status error';
    
    let friendlyError = error.message || String(error);
    if (friendlyError.includes('kTfLiteAudioEncoderHw')) {
      friendlyError = "Streaming multimodal models with audio components (like Gemma-4-12B-it or Qwen3-8B) is not supported in browser WebAssembly yet. Please select the smaller Gemma models (like Gemma-4-E2B-it or Gemma-4-E4B-it) for local execution.";
    } else if (friendlyError.includes('HF_Tokenizer_Zlib')) {
      friendlyError = "Streaming models with Hugging Face tokenizers (like Qwen3-8B or Qwen3-14B) is not supported in browser WebAssembly yet. Please select the smaller Gemma models (like Gemma-4-E2B-it or Gemma-4-E4B-it) for local execution.";
    } else if (friendlyError.includes('is not supported yet') && friendlyError.toLowerCase().includes('streaming')) {
      friendlyError = `This model format feature (${friendlyError.replace('Failed to initialize model: ', '')}) is not supported in browser WebAssembly yet. Please select the smaller Gemma models (like Gemma-4-E2B-it or Gemma-4-E4B-it) for local execution.`;
    }
    
    globalStatusText.textContent = `Initialization failed: ${friendlyError}`;
    alert(`Failed to initialize model: ${friendlyError}`);
    
    await checkCache();
  } finally {
    if (objectUrl) {
      URL.revokeObjectURL(objectUrl);
      console.log('Revoked temporary model Object URL:', objectUrl);
    }
  }
}

// --- Reset / Unload Session Helper ---

async function resetChatSession() {
  console.log('Resetting session and clearing chat...');
  
  if (llmInference) {
    try { llmInference.close(); } catch (e) {}
    llmInference = null;
  }
  if (textEmbedder) {
    try { textEmbedder.close(); } catch (e) {}
    textEmbedder = null;
  }
  
  pageSegments = [];
  miniSearch = null;
  segmentEmbeddings = [];
  chatHistory = [];
  
  // Clear conversation history from IndexedDB database
  await clearHistoryDB();
  
  const messages = chatContainer.querySelectorAll('.message:not(.system-message)');
  messages.forEach(msg => msg.remove());
  
  promptInput.value = '';
  promptInput.style.height = 'auto';
  sendBtn.disabled = true;
  
  activeModelsBadge.classList.add('hidden');
  chatContainer.classList.add('hidden');
  inputArea.classList.add('hidden');
  headerClearBtn.classList.add('hidden');
  modelManager.classList.remove('hidden');
}

// --- Chat & DOM Context Messaging ---

function appendMessage(text, sender) {
  const msgDiv = document.createElement('div');
  msgDiv.className = `message ${sender}-message`;
  
  if (sender === 'bot') {
    // Container for tool badges
    const toolLogsDiv = document.createElement('div');
    toolLogsDiv.className = 'tool-logs-container hidden';
    msgDiv.appendChild(toolLogsDiv);
    
    // Element for main text
    const p = document.createElement('div');
    p.className = 'bot-text-content';
    p.textContent = text;
    msgDiv.appendChild(p);
    
    chatContainer.appendChild(msgDiv);
    chatContainer.scrollTop = chatContainer.scrollHeight;
    
    // Return a controller object for the bot message
    return {
      element: p,
      msgDiv: msgDiv,
      toolLogsDiv: toolLogsDiv,
      // Setter/getter to mimic textContent of a DOM element
      set textContent(val) {
        if (val === 'Thinking...' || val.startsWith('Thinking...')) {
          p.textContent = val;
        } else {
          try {
            let html = marked.parse(val);
            // Inject target="_blank" and class="chat-link" into all anchors
            html = html.replace(/<a\s+href=/g, '<a target="_blank" class="chat-link" href=');
            p.innerHTML = html;
          } catch (err) {
            console.error("Failed to parse markdown:", err);
            p.textContent = val;
          }
        }
      },
      get textContent() {
        return p.textContent;
      },
      addToolBadge(toolName, argsString) {
        toolLogsDiv.classList.remove('hidden');
        const badge = document.createElement('div');
        badge.className = 'tool-badge';
        
        // Pick a descriptive icon based on the tool
        let icon = '🔧';
        if (toolName === 'query_db') icon = '🔍';
        else if (toolName === 'get_outline') icon = '📋';
        else if (toolName === 'read_page_content') icon = '📖';
        else if (toolName === 'list_tabs') icon = '📑';
        else if (toolName === 'scroll_to_text') icon = '↕️';
        else if (toolName === 'highlight_element') icon = '💡';
        else if (toolName === 'open_tab') icon = '🌐';
        else if (toolName === 'none') icon = '💬';

        const iconSpan = document.createElement('span');
        iconSpan.className = 'tool-icon';
        iconSpan.textContent = icon;
        
        const nameSpan = document.createElement('span');
        nameSpan.className = 'tool-name';
        nameSpan.textContent = toolName;
        
        badge.appendChild(iconSpan);
        badge.appendChild(nameSpan);
        
        if (argsString && argsString.trim()) {
          const argsSpan = document.createElement('span');
          argsSpan.className = 'tool-args';
          argsSpan.textContent = `(${argsString.trim()})`;
          badge.appendChild(argsSpan);
        }
        
        toolLogsDiv.appendChild(badge);
        chatContainer.scrollTop = chatContainer.scrollHeight;
      },
      addReasoningDetails(reasoningText) {
        if (!reasoningText || !reasoningText.trim()) return;
        
        // Remove existing reasoning details if any
        const existing = msgDiv.querySelector('.reasoning-container');
        if (existing) {
          existing.remove();
        }

        const container = document.createElement('div');
        container.className = 'reasoning-container';
        
        const header = document.createElement('div');
        header.className = 'reasoning-header';
        
        const label = document.createElement('span');
        label.textContent = 'Show reasoning';
        
        const icon = document.createElement('span');
        icon.className = 'reasoning-toggle-icon';
        icon.textContent = '▼';
        
        header.appendChild(label);
        header.appendChild(icon);
        
        const content = document.createElement('div');
        content.className = 'reasoning-content';
        content.textContent = reasoningText.trim();
        
        container.appendChild(header);
        container.appendChild(content);
        
        header.addEventListener('click', () => {
          container.classList.toggle('expanded');
          const isExpanded = container.classList.contains('expanded');
          label.textContent = isExpanded ? 'Hide reasoning' : 'Show reasoning';
        });
        
        // Insert it right before the paragraph 'p' element
        msgDiv.insertBefore(container, p);
        chatContainer.scrollTop = chatContainer.scrollHeight;
      }
    };
  } else {
    const p = document.createElement('p');
    p.textContent = text;
    msgDiv.appendChild(p);
    chatContainer.appendChild(msgDiv);
    chatContainer.scrollTop = chatContainer.scrollHeight;
    return p;
  }
}

function parseModelResponse(text) {
  const markers = [
    /\[Final\s+Response\]/i,
    /Final\s+Response:/i,
    /\[Response\]/i,
    /Response:/i
  ];
  
  let splitIndex = -1;
  let matchedMarker = "";
  
  for (const marker of markers) {
    const match = text.match(marker);
    if (match) {
      if (splitIndex === -1 || match.index < splitIndex) {
        splitIndex = match.index;
        matchedMarker = match[0];
      }
    }
  }
  
  if (splitIndex !== -1) {
    const thoughts = text.substring(0, splitIndex).trim();
    const response = text.substring(splitIndex + matchedMarker.length).trim();
    return { thoughts, response };
  }
  
  return { thoughts: "", response: text };
}

function isRestrictedUrl(url) {
  if (!url) return false;
  const u = url.toLowerCase();
  return u.startsWith('chrome://') || 
         u.startsWith('chrome-extension://') || 
         u.startsWith('chrome-devtools://') ||
         u.startsWith('about:') || 
         u.startsWith('edge://') ||
         u.startsWith('view-source:');
}

async function executeContentScriptTool(type, payload) {
  return new Promise((resolve) => {
    chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
      if (tabs.length === 0) {
        resolve("Error: No active tab found.");
        return;
      }
      const activeTab = tabs[0];
      if (isRestrictedUrl(activeTab.url)) {
        resolve("Error: Cannot access restricted browser internal page (like chrome:// URLs).");
        return;
      }
      
      chrome.tabs.sendMessage(activeTab.id, { type, payload }, (response) => {
        if (chrome.runtime.lastError) {
          chrome.scripting.executeScript({
            target: { tabId: activeTab.id },
            files: ['content.js']
          }, () => {
            if (chrome.runtime.lastError) {
              resolve(`Error: Script injection failed: ${chrome.runtime.lastError.message}`);
              return;
            }
            chrome.tabs.sendMessage(activeTab.id, { type, payload }, (retryResponse) => {
              if (chrome.runtime.lastError || !retryResponse) {
                resolve("Error: Messaging content script failed.");
              } else {
                resolve(retryResponse.success ? retryResponse.data : `Error: ${retryResponse.error}`);
              }
            });
          });
        } else {
          resolve(response.success ? response.data : `Error: ${response.error}`);
        }
      });
    });
  });
}

async function listBrowserTabs() {
  return new Promise((resolve) => {
    chrome.tabs.query({}, (tabs) => {
      const tabList = tabs.map((t, idx) => {
        const title = t.title || "Untitled Tab / Restricted Access";
        const url = t.url || "URL Hidden";
        return `${idx + 1}. Title: "${title}" | URL: ${url}`;
      }).join('\n');
      resolve(tabList || "No open tabs found.");
    });
  });
}

async function openBrowserTab(url) {
  return new Promise((resolve) => {
    try {
      chrome.tabs.create({ url }, (tab) => {
        resolve(`Successfully opened new tab: "${tab.title || url}"`);
      });
    } catch (e) {
      resolve(`Error opening tab: ${e.message}`);
    }
  });
}

async function goBackActiveTab() {
  return new Promise((resolve) => {
    try {
      chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
        if (tabs.length === 0) {
          resolve("Error: No active tab found.");
          return;
        }
        const activeTab = tabs[0];
        chrome.tabs.goBack(activeTab.id, () => {
          if (chrome.runtime.lastError) {
            resolve(`Error going back: ${chrome.runtime.lastError.message}`);
          } else {
            resolve("Successfully navigated back to the prior page.");
          }
        });
      });
    } catch (e) {
      resolve(`Error going back: ${e.message}`);
    }
  });
}

async function goForwardActiveTab() {
  return new Promise((resolve) => {
    try {
      chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
        if (tabs.length === 0) {
          resolve("Error: No active tab found.");
          return;
        }
        const activeTab = tabs[0];
        chrome.tabs.goForward(activeTab.id, () => {
          if (chrome.runtime.lastError) {
            resolve(`Error going forward: ${chrome.runtime.lastError.message}`);
          } else {
            resolve("Successfully navigated forward to the next page.");
          }
        });
      });
    } catch (e) {
      resolve(`Error going forward: ${e.message}`);
    }
  });
}

// --- Hybrid Database Builder & Search ---

let databaseBuildInstanceId = 0;

async function buildPageDatabase() {
  const buildId = ++databaseBuildInstanceId;
  console.log(`[Hybrid DB] Starting build ${buildId}...`);
  try {
    const segments = await executeContentScriptTool('GET_PAGE_SEGMENTS');
    if (buildId !== databaseBuildInstanceId) {
      console.log(`[Hybrid DB] Build ${buildId} superseded during segment extraction. Aborting.`);
      return;
    }

    if (!segments || !Array.isArray(segments)) {
      console.warn("[Hybrid DB] Failed to retrieve page segments or returned empty:", segments);
      pageSegments = [];
      miniSearch = null;
      segmentEmbeddings = [];
      return;
    }
    
    console.log(`[Hybrid DB] Retrieved ${segments.length} page segments.`);

    // 1. Initialize MiniSearch locally
    const localMiniSearch = new MiniSearch({
      fields: ['content', 'type'],
      storeFields: ['id', 'type', 'content', 'url'],
      searchOptions: {
        boost: { content: 2, type: 1 },
        prefix: true,
        fuzzy: 0.2
      }
    });
    localMiniSearch.addAll(segments);
    console.log("[Hybrid DB] MiniSearch indexing completed.");

    // 2. Generate Semantic Embeddings locally
    const localEmbeddings = [];
    if (textEmbedder) {
      console.log("[Hybrid DB] Generating semantic embeddings for segments...");
      
      for (const seg of segments) {
        // Skip structural links, media, inputs, and elements flagged as boilerplate
        if (seg.type !== 'text' && seg.type !== 'heading' && seg.type !== 'table') continue;
        if (seg.isBoilerplate) continue;

        try {
          if (!seg.content || seg.content.trim().length === 0) continue;
          
          const embedResult = textEmbedder.embed(seg.content);
          if (embedResult && embedResult.embeddings && embedResult.embeddings.length > 0) {
            const emb = embedResult.embeddings[0];
            const rawVector = emb.floatEmbedding || emb.quantizedEmbedding;
            if (rawVector) {
              localEmbeddings.push({
                id: seg.id,
                vector: Array.isArray(rawVector) ? rawVector : Array.from(rawVector)
              });
            }
          }
        } catch (err) {
          console.error(`[Hybrid DB] Failed to embed segment ${seg.id}:`, err);
        }

        // Yield control to the browser's main thread after EVERY embedding to prevent UI freezing.
        // A 10ms delay gives the browser a clear window to paint/render and process user typing.
        await new Promise(resolve => setTimeout(resolve, 10));
        if (buildId !== databaseBuildInstanceId) {
          console.log(`[Hybrid DB] Build ${buildId} superseded during embedding loop. Aborting.`);
          return;
        }
      }
      console.log(`[Hybrid DB] Semantic embedding generation completed. Embedded ${localEmbeddings.length} segments.`);
    } else {
      console.warn("[Hybrid DB] TextEmbedder is not initialized, semantic search will be disabled.");
    }

    // Double-check one final time before committing to global state
    if (buildId === databaseBuildInstanceId) {
      pageSegments = segments;
      miniSearch = localMiniSearch;
      segmentEmbeddings = localEmbeddings;
      console.log(`[Hybrid DB] Committed build ${buildId} to global database state.`);
    } else {
      console.log(`[Hybrid DB] Build ${buildId} superseded at final commit phase. Aborting.`);
    }
  } catch (error) {
    console.error("[Hybrid DB] Error building page database:", error);
  }
}

function cosineSimilarity(vecA, vecB) {
  if (!vecA || !vecB) return 0.0;
  let dotProduct = 0.0;
  let normA = 0.0;
  let normB = 0.0;
  const len = Math.min(vecA.length, vecB.length);
  for (let i = 0; i < len; i++) {
    dotProduct += vecA[i] * vecB[i];
    normA += vecA[i] * vecA[i];
    normB += vecB[i] * vecB[i];
  }
  if (normA === 0 || normB === 0) return 0.0;
  return dotProduct / (Math.sqrt(normA) * Math.sqrt(normB));
}

async function searchPage(searchTerm) {
  if (!pageSegments || pageSegments.length === 0) {
    await buildPageDatabase();
    if (!pageSegments || pageSegments.length === 0) {
      return "No page context found. Please make sure you are on a webpage and that the extension is injected.";
    }
  }

  console.log(`[Hybrid DB] Searching page for: "${searchTerm}"`);

  // 1. Keyword Search via MiniSearch
  let keywordResults = [];
  if (miniSearch) {
    keywordResults = miniSearch.search(searchTerm);
    console.log(`[Hybrid DB] Keyword search found ${keywordResults.length} matches.`);
  }

  // 2. Semantic Similarity Search
  let semanticResults = [];
  let queryVector = null;
  if (textEmbedder && segmentEmbeddings.length > 0) {
    try {
      const queryEmbedResult = textEmbedder.embed(searchTerm);
      if (queryEmbedResult && queryEmbedResult.embeddings && queryEmbedResult.embeddings.length > 0) {
        const emb = queryEmbedResult.embeddings[0];
        const rawVector = emb.floatEmbedding || emb.quantizedEmbedding;
        if (rawVector) {
          queryVector = Array.isArray(rawVector) ? rawVector : Array.from(rawVector);
        }
        
        semanticResults = segmentEmbeddings
          .filter(item => item.vector && queryVector)
          .map(item => {
            const similarity = cosineSimilarity(queryVector, item.vector);
            return { id: item.id, score: similarity };
          });
        
        semanticResults.sort((a, b) => b.score - a.score);
        console.log(`[Hybrid DB] Semantic search computed similarities for ${semanticResults.length} segments.`);
      }
    } catch (err) {
      console.error("[Hybrid DB] Semantic query embedding failed:", err);
    }
  }

  // 3. Search Conversation History
  const historyMessages = await getAllHistoryMessages();
  let historySemanticResults = [];
  if (textEmbedder && historyMessages.length > 0 && queryVector) {
    try {
      historySemanticResults = historyMessages
        .filter(msg => msg.vector)
        .map(msg => {
          const similarity = cosineSimilarity(queryVector, msg.vector);
          return { msg, score: similarity };
        });
      
      historySemanticResults.sort((a, b) => b.score - a.score);
      console.log(`[Hybrid DB] History search computed similarities for ${historySemanticResults.length} messages.`);
    } catch (err) {
      console.error("[History DB] History semantic search failed:", err);
    }
  }

  // 4. Reciprocal Rank Fusion (RRF) for page segments
  const k = 60;
  const rrfScores = {};

  keywordResults.forEach((item, idx) => {
    const rank = idx + 1;
    if (!rrfScores[item.id]) rrfScores[item.id] = 0;
    rrfScores[item.id] += 1 / (k + rank);
  });

  semanticResults.forEach((item, idx) => {
    const rank = idx + 1;
    if (item.score > 0.1) {
      if (!rrfScores[item.id]) rrfScores[item.id] = 0;
      rrfScores[item.id] += 1 / (k + rank);
    }
  });

  const sortedIds = Object.keys(rrfScores).sort((a, b) => rrfScores[b] - rrfScores[a]);
  console.log(`[Hybrid DB] RRF computed scores for ${sortedIds.length} segments.`);

  const topIds = sortedIds.slice(0, 5);
  
  const results = [];
  let currentLength = 0;
  const maxLengthLimit = 1200;

  // Add top history matches (up to 2, threshold similarity > 0.45)
  const topHistoryMatches = historySemanticResults
    .filter(item => item.score > 0.45)
    .slice(0, 2);
  
  for (const match of topHistoryMatches) {
    const msg = match.msg;
    const timeString = new Date(msg.timestamp).toLocaleTimeString();
    const display = `[Type: PRIOR CONVERSATION (Role: ${msg.role.toUpperCase()}) | Time: ${timeString}]\n${msg.text}`;
    if (currentLength + display.length <= maxLengthLimit) {
      results.push(display);
      currentLength += display.length;
    }
  }

  // Add page segments
  for (const id of topIds) {
    const segment = pageSegments.find(s => s.id === id);
    if (!segment) continue;
    
    let display = "";
    if (segment.type === 'heading') {
      display = `[Type: HEADING (Section Content Included)]\n${segment.content}\n\n`;
      const idx = pageSegments.findIndex(s => s.id === segment.id);
      if (idx !== -1) {
        const subContents = [];
        for (let j = idx + 1; j < pageSegments.length; j++) {
          const nextSeg = pageSegments[j];
          if (nextSeg.type === 'heading') {
            break;
          }
          if (nextSeg.type === 'text' || nextSeg.type === 'table') {
            if (nextSeg.isBoilerplate) continue;
            let nextText = nextSeg.content;
            if (nextSeg.type === 'table') {
              nextText = `Table Data:\n${nextSeg.content}`;
            }
            subContents.push(nextText);
            if (subContents.length >= 3) break;
          }
        }
        if (subContents.length > 0) {
          display += subContents.join('\n\n');
        } else {
          display += "(No section text content found)";
        }
      }
    } else {
      display = `[Type: ${segment.type.toUpperCase()}]\n`;
      if (segment.type === 'link') {
        display += `Link Text: "${segment.content}" | URL: ${segment.url}`;
      } else if (segment.type === 'table') {
        display += `Table Data:\n${segment.content}`;
      } else {
        display += segment.content;
      }
    }
    
    if (currentLength + display.length > maxLengthLimit) {
      if (results.length > 0) {
        break;
      } else {
        display = display.substring(0, maxLengthLimit);
      }
    }
    
    results.push(display);
    currentLength += display.length;
  }

  if (results.length === 0) {
    return `No relevant search matches found for "${searchTerm}".`;
  }

  return results.join('\n\n---\n\n');
}

async function readPageContent() {
  if (!pageSegments || pageSegments.length === 0) {
    await buildPageDatabase();
    if (!pageSegments || pageSegments.length === 0) {
      return "No page context found. Please make sure you are on a webpage and that the extension is injected.";
    }
  }

  console.log("[ReAct Agent] Reading main page text content...");

  // Filter text-based segments (headings, paragraphs, and tables)
  // Omit links and media to avoid cluttering with technical metadata
  const textSegments = pageSegments.filter(s => s.type === 'heading' || s.type === 'text' || s.type === 'table');

  if (textSegments.length === 0) {
    return "No body text content found on this page.";
  }

  // Pre-process and format all segments into distinct text pieces
  const textBlocks = [];
  for (const segment of textSegments) {
    let segmentText = "";
    if (segment.type === 'heading') {
      const cleanHeader = segment.content.replace(/^\[H\d+\]\s*/i, '').trim();
      segmentText = `\n## ${cleanHeader}\n`;
    } else if (segment.type === 'text') {
      // Exclude boilerplate to keep context dense and relevant
      if (segment.isBoilerplate) continue;
      const isListOrDefinition = segment.content.startsWith('* ') || 
                                 segment.content.startsWith('; ') || 
                                 segment.content.startsWith(': ');
      segmentText = `${segment.content}\n${isListOrDefinition ? '' : '\n'}`;
    } else if (segment.type === 'table') {
      const lines = segment.content.split('\n').filter(l => l.trim());
      // A table markdown has at least header + separator. Show up to 3 data rows.
      if (lines.length <= 5) {
        segmentText = `[Table Data:\n${lines.join('\n')}]\n\n`;
      } else {
        const sampleRows = lines.slice(0, 5); // header + separator + first 3 data rows
        segmentText = `[Table Data (showing first 3 rows as sample):\n${sampleRows.join('\n')}\n...]\n\n`;
      }
    }
    if (segmentText) {
      textBlocks.push(segmentText);
    }
  }

  // Combine segments into chunks of at most 8000 characters
  const chunks = [];
  let currentChunk = "";
  for (const block of textBlocks) {
    if (currentChunk.length + block.length > 8000) {
      if (currentChunk.trim()) {
        chunks.push(currentChunk.trim());
      }
      currentChunk = block;
    } else {
      currentChunk += block;
    }
  }
  if (currentChunk.trim()) {
    chunks.push(currentChunk.trim());
  }

  if (chunks.length === 0) {
    return "No non-boilerplate body text content found on this page.";
  }

  // Short page path: if it fits within one 8000-character chunk, return it raw
  if (chunks.length === 1) {
    return chunks[0];
  }

  // Map-Reduce path for long pages
  console.log(`[Map-Reduce] Long page detected. Processing ${chunks.length} chunks...`);
  
  const chunkSummaries = [];
  const maxChunksToProcess = 10;
  const chunksToProcess = chunks.slice(0, maxChunksToProcess);

  for (let i = 0; i < chunksToProcess.length; i++) {
    updateAgentStatus(`Thinking... (Summarizing part ${i + 1} of ${chunksToProcess.length}...)`);
    
    // Yield to the event loop so the UI updates
    await new Promise(resolve => setTimeout(resolve, 50));

    const chunkPrompt = `Read the following webpage section and write a highly detailed summary that captures all key facts, topics, figures, names, and content described. Avoid generic descriptions, meta-commentary, or meta-analysis about the section. Describe the actual information contained in the text.

--- SECTION CONTENT ---
${chunksToProcess[i]}`;

    try {
      const formattedPrompt = `<start_of_turn>user\n${chunkPrompt}<end_of_turn>\n<start_of_turn>model\n`;
      const summary = await llmInference.generateResponse(formattedPrompt);
      const cleanSummary = cleanModelResponse(summary);
      if (cleanSummary) {
        chunkSummaries.push(cleanSummary);
      } else {
        chunkSummaries.push("[Empty summary generated for this section]");
      }
    } catch (err) {
      console.error(`[Map-Reduce] Error summarizing chunk ${i}:`, err);
      chunkSummaries.push(`[Error summarizing this section: ${err.message}]`);
    }
  }

  updateAgentStatus(`Thinking... (Consolidating section summaries...)`);
  await new Promise(resolve => setTimeout(resolve, 50));

  const consolidationPrompt = `Synthesize the following detailed webpage summaries into a single, cohesive, highly detailed, and structured comprehensive report of the page's contents. You must focus entirely on describing the actual information, facts, and content, rather than writing a high-level metadata review or describing the structure of the document sections.

--- PAGE CONTENTS ---
${chunkSummaries.join('\n\n')}

Write a comprehensive, factual, and detailed summary of the page's contents.`;

  try {
    const formattedConsolidation = `<start_of_turn>user\n${consolidationPrompt}<end_of_turn>\n<start_of_turn>model\n`;
    const finalSummary = await llmInference.generateResponse(formattedConsolidation);
    let cleanFinal = cleanModelResponse(finalSummary);
    if (chunks.length > maxChunksToProcess) {
      cleanFinal += `\n\n... [Remaining parts of the page were truncated due to length limits. Use search_page(query) to find details about specific topics] ...`;
    }
    return cleanFinal;
  } catch (err) {
    console.error(`[Map-Reduce] Consolidation failed:`, err);
    return `[Error consolidating page summaries: ${err.message}]\n\nSection summaries compiled:\n` + chunkSummaries.join('\n\n');
  }
}

async function listPageURLs() {
  if (!pageSegments || pageSegments.length === 0) {
    await buildPageDatabase();
    if (!pageSegments || pageSegments.length === 0) {
      return "No page context found. Please make sure you are on a webpage.";
    }
  }

  const links = pageSegments.filter(s => s.type === 'link');
  if (links.length === 0) {
    return "No embedded links found on this page.";
  }

  const results = [];
  let currentLength = 0;
  const maxLengthLimit = 2000;
  const maxLinksToReturn = 35;
  const linksReturned = Math.min(links.length, maxLinksToReturn);

  for (let i = 0; i < linksReturned; i++) {
    const segment = links[i];
    let display = `[URL #${i + 1}] Text: "${segment.content}" | URL: ${segment.url}`;
    
    if (currentLength + display.length > maxLengthLimit) {
      break;
    }
    results.push(display);
    currentLength += display.length;
  }

  let finalOutput = `Found ${links.length} URL(s) on this page.\n\n` + results.join('\n');
  
  if (links.length > results.length) {
    finalOutput += `\n\n[WARNING] Truncated URL list. Displayed first ${results.length} of ${links.length} total URLs on the page. Inform the user that there are more URLs, list these ${results.length} URLs in full, and advise them to search for a specific topic or keyword to find other links.`;
  }

  return finalOutput;
}

async function listPageTables() {
  if (!pageSegments || pageSegments.length === 0) {
    await buildPageDatabase();
    if (!pageSegments || pageSegments.length === 0) {
      return "No page context found. Please make sure you are on a webpage.";
    }
  }

  const tables = pageSegments.filter(s => s.type === 'table');
  if (tables.length === 0) {
    return "No data tables found on this page.";
  }

  const results = [];
  let currentLength = 0;
  const maxLengthLimit = 1200;

  for (let i = 0; i < tables.length; i++) {
    const segment = tables[i];
    let display = `[Table #${i + 1}]\n${segment.content}`;
    
    if (currentLength + display.length > maxLengthLimit) {
      if (results.length > 0) {
        break;
      } else {
        display = display.substring(0, maxLengthLimit);
      }
    }
    results.push(display);
    currentLength += display.length;
  }

  let finalOutput = `Found ${tables.length} table(s) on this page.\n\n` + results.join('\n\n---\n\n');
  if (tables.length > results.length) {
    finalOutput += `\n\n[WARNING] Truncated table list. Displayed first ${results.length} of ${tables.length} tables found on the page.`;
  }

  return finalOutput;
}

async function listPageMedia() {
  if (!pageSegments || pageSegments.length === 0) {
    await buildPageDatabase();
    if (!pageSegments || pageSegments.length === 0) {
      return "No page context found. Please make sure you are on a webpage.";
    }
  }

  const media = pageSegments.filter(s => s.type === 'media');
  if (media.length === 0) {
    return "No images or media files found on this page.";
  }

  const results = [];
  let currentLength = 0;
  const maxLengthLimit = 2000;
  const maxMediaToReturn = 25;
  const mediaReturned = Math.min(media.length, maxMediaToReturn);

  for (let i = 0; i < mediaReturned; i++) {
    const segment = media[i];
    let display = `[Media #${i + 1}] Alt: "${segment.content.replace(/^Alt Text:\s*"/, '').replace(/"$/, '')}" | URL: ${segment.url}`;
    
    if (currentLength + display.length > maxLengthLimit) {
      break;
    }
    results.push(display);
    currentLength += display.length;
  }

  let finalOutput = `Found ${media.length} media element(s) on this page.\n\n` + results.join('\n');
  if (media.length > results.length) {
    finalOutput += `\n\n[WARNING] Truncated media list. Displayed first ${results.length} of ${media.length} media elements found on the page.`;
  }

  return finalOutput;
}

async function listPageInputs() {
  if (!pageSegments || pageSegments.length === 0) {
    await buildPageDatabase();
    if (!pageSegments || pageSegments.length === 0) {
      return "No page context found. Please make sure you are on a webpage.";
    }
  }

  const inputs = pageSegments.filter(s => s.type === 'input');
  if (inputs.length === 0) {
    return "No interactive input or button elements found on this page.";
  }

  const results = [];
  let currentLength = 0;
  const maxLengthLimit = 3500;
  const maxInputsToReturn = 25;
  const inputsReturned = Math.min(inputs.length, maxInputsToReturn);

  for (let i = 0; i < inputsReturned; i++) {
    const segment = inputs[i];
    let display = `[Input #${i + 1}] ${segment.content}`;
    
    if (currentLength + display.length > maxLengthLimit) {
      break;
    }
    results.push(display);
    currentLength += display.length;
  }

  let finalOutput = `Found ${inputs.length} interactive input/button element(s) on this page.\n\n` + results.join('\n');
  if (inputs.length > results.length) {
    finalOutput += `\n\n[WARNING] Truncated interactive element list. Displayed first ${results.length} of ${inputs.length} elements.`;
  }

  return finalOutput;
}

function getPageMetadata() {
  if (!pageSegments || pageSegments.length === 0) {
    return "No metadata found. Make sure the database is initialized.";
  }
  const meta = pageSegments.find(s => s.type === 'meta');
  if (!meta) {
    return "No page metadata segment available.";
  }
  return meta.content;
}

function getPageOutline() {
  if (!pageSegments || pageSegments.length === 0) {
    return "No outline found. Please make sure the database is initialized.";
  }

  let metadataText = "";
  const meta = pageSegments.find(s => s.type === 'meta');
  if (meta) {
    metadataText = meta.content + "\n\n";
  }

  const headings = pageSegments.filter(s => s.type === 'heading');
  if (headings.length === 0) {
    return metadataText + "No outline headings found on this page.";
  }

  const outlineText = headings.map(h => {
    const tagUpper = (h.tag || 'H2').toUpperCase();
    const indent = '  '.repeat(parseInt(tagUpper[1] || '2') - 1);
    return `${indent}- [${tagUpper}] ${h.content.replace(/^\[H\d+\]\s*/, '')}`;
  }).join('\n');

  return `${metadataText}=== Page Outline ===\n${outlineText}`;
}

function parseArgs(argsString) {
  if (!argsString) return [];

  // Robust key-based index parsing to handle nested double quotes inside attribute values
  const keyRegex = /(?:^|,\s*)\b(selector|text|query|snippet|url)\s*=/g;
  const foundKeys = [];
  let match;

  while ((match = keyRegex.exec(argsString)) !== null) {
    const key = match[1];
    const keyIndex = argsString.indexOf(key, match.index);
    foundKeys.push({
      key: key,
      index: keyIndex,
      valueStart: keyIndex + key.length + 1 // +1 for '='
    });
  }

  if (foundKeys.length > 0) {
    // Sort keys by their index in the string
    foundKeys.sort((a, b) => a.index - b.index);

    const args = {};
    for (let i = 0; i < foundKeys.length; i++) {
      const current = foundKeys[i];
      const next = foundKeys[i + 1];
      const endIdx = next ? next.index : argsString.length;

      let val = argsString.substring(current.valueStart, endIdx).trim();

      // Remove trailing comma if present
      if (val.endsWith(',')) {
        val = val.substring(0, val.length - 1).trim();
      }

      // Remove outer quotes (both single and double)
      if ((val.startsWith('"') && val.endsWith('"')) || (val.startsWith("'") && val.endsWith("'"))) {
        val = val.substring(1, val.length - 1);
      }

      // Unescape double quotes if the model escaped them in the selector (e.g. \"text\")
      val = val.replace(/\\"/g, '"').replace(/\\'/g, "'");

      args[current.key] = val;
    }
    return args;
  }

  // Fallback for positional/comma-separated args
  const parts = argsString.split(',').map(p => {
    let clean = p.trim();
    clean = clean.replace(/^['"`]|['"`]$/g, '');
    return clean;
  });
  return parts;
}

function getOrdinalIndex(ordinal, max) {
  const ords = {
    'first': 1, '1st': 1,
    'second': 2, '2nd': 2,
    'third': 3, '3rd': 3,
    'fourth': 4, '4th': 4,
    'fifth': 5, '5th': 5,
    'sixth': 6, '6th': 6,
    'seventh': 7, '7th': 7,
    'eighth': 8, '8th': 8,
    'ninth': 9, '9th': 9,
    'tenth': 10, '10th': 10,
    'last': max
  };
  const clean = ordinal.toLowerCase().trim();
  if (ords[clean] !== undefined) return ords[clean];
  const numMatch = clean.match(/^(\d+)/);
  if (numMatch) return parseInt(numMatch[1], 10);
  return null;
}

async function runTool(toolName, argsString) {
  const args = parseArgs(argsString);
  console.log(`[ReAct Agent] Executing tool: ${toolName} with args:`, args);

  // Helper to get argument by name or fallback to index 
  const getArg = (name, index = 0) => {
    if (args && typeof args === 'object' && !Array.isArray(args)) {
      if (args[name] !== undefined) return args[name];
      const keys = Object.keys(args);
      if (keys.length === 1) return args[keys[0]];
    }
    return Array.isArray(args) ? args[index] : undefined;
  };

  switch (toolName) {
    case 'search_page':
    case 'query_db':
      return await searchPage(getArg('query'));
    case 'list_URLs':
    case 'list_links':
      return await listPageURLs();
    case 'list_media':
      return await listPageMedia();
    case 'list_inputs':
      return await listPageInputs();
    case 'get_metadata':
      return getPageOutline();
    case 'list_tables':
      return await listPageTables();
    case 'get_outline':
      return getPageOutline();
    case 'read_page_content':
      return await readPageContent();
    case 'scroll_to_text':
      return await executeContentScriptTool('SCROLL_TO_TEXT', { snippet: getArg('snippet') });
    case 'highlight_element':
      return await executeContentScriptTool('HIGHLIGHT_ELEMENT', { selector: getArg('selector') });
    case 'click_element':
      return await executeContentScriptTool('CLICK_ELEMENT', { selector: getArg('selector') });
    case 'input_text':
      return await executeContentScriptTool('INPUT_TEXT', { 
        selector: getArg('selector', 0), 
        text: getArg('text', 1) 
      });
    case 'list_tabs':
      return await listBrowserTabs();
    case 'open_tab':
      return await openBrowserTab(getArg('url'));
    case 'go_back':
      return await goBackActiveTab();
    case 'go_forward':
      return await goForwardActiveTab();
    case 'none':
      return "none";
    default:
      return `Error: Unknown tool: ${toolName}`;
  }
}

function cleanModelResponse(text) {
  let cleaned = text.trim();
  const stopMarkers = ['<end_of_turn>', '<start_of_turn>', 'user:', 'model:', '[User Question]', '<channel|>', '<channel>'];
  for (const marker of stopMarkers) {
    const idx = cleaned.indexOf(marker);
    if (idx !== -1) {
      cleaned = cleaned.substring(0, idx).trim();
    }
  }
  return cleaned;
}

async function getActiveTab() {
  return new Promise((resolve) => {
    chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
      resolve(tabs[0]);
    });
  });
}

async function handleSend() {
  const promptText = promptInput.value.trim();
  if (!promptText || !llmInference) return;

  promptInput.value = '';
  promptInput.style.height = 'auto';
  sendBtn.disabled = true;

  appendMessage(promptText, 'user');
  const botMsgNode = appendMessage('Thinking...', 'bot');
  currentBotMessageNode = botMsgNode;
  
  chatHistory.push({ role: 'user', text: promptText });
  await saveMessageToHistory('user', promptText);

  let scrollExecuted = false;

  try {
    const startTab = await getActiveTab();
    const startUrl = startTab ? startTab.url : "";
    const maxIterations = 8;
    let steps = [];
    let iteration = 0;
    let finalAnswer = "";

    const systemInstruction = 
      "You are a local Chrome side panel AI assistant.\n" +
      "To call tools, output ONLY `[TOOL: tool_name(args)]` on new lines (no text before/after). Parallel calls are allowed.\n" +
      "Rules:\n" +
      "1. No guessing selectors. Use `list_inputs()` or `search_page()` to find them first.\n" +
      "2. Do not navigate if the target input/button is already visible on the current view.\n" +
      "3. `click_element(selector)` and `input_text(selector, text)` auto-scroll/highlight. Do not call scroll/highlight in parallel.\n" +
      "4. Do not type literal descriptions (e.g. 'something polite'). Generate the actual text and type that.\n" +
      "5. To submit a message, first `input_text` then `click_element` on the submit button in the next turn.\n" +
      "6. If a tool returns Error, retry with a correct selector or report the failure. Do not claim success.\n" +
      "7. To use a webpage search bar, do NOT call `search_page`. Use `list_inputs()` to find the input selector, type via `input_text`, and click search.\n" +
      "8. For open-ended questions (e.g. 'summarize', 'what is this page about'), call `read_page_content()`. Write a thorough, multi-paragraph factual response about the actual page contents (no structural meta-commentary).\n" +
      "9. If `read_page_content()` output is truncated, summarize visible parts first, then warn about truncation. Call `search_page(query)` for specific details if needed.\n" +
      "10. For targeted questions (e.g. 'what is the featured article about?'), focus strictly on answering that question. Do not blend unrelated stats/sections into the same paragraph.\n" +
      "11. Respond directly without tools if the answer is known or no page data is needed.\n\n" +
      "Available Tools:\n" +
      "- search_page(query=\"text\") : Search page content. Do not use for typing in page input fields.\n" +
      "- read_page_content() : Read main body paragraphs (excludes boilerplate/links).\n" +
      "- list_URLs() : Dump page links.\n" +
      "- list_media() : List page images (alt, URL).\n" +
      "- list_inputs() : List selectors of input fields and buttons.\n" +
      "- list_tables() : Get structured data tables.\n" +
      "- get_outline() : Get title, description, headings. Do NOT use to summarize page content.\n" +
      "- list_tabs() : List open browser tabs.\n" +
      "- scroll_to_text(snippet=\"text\") : Scroll to text or image.\n" +
      "- highlight_element(selector=\"#id\") : Highlight element.\n" +
      "- click_element(selector=\"#id\") : Click button, link, or checkbox.\n" +
      "- input_text(selector=\"#id\", text=\"...\") : Type text into input.\n" +
      "- open_tab(url=\"...\") : Open new tab.\n" +
      "- go_back() / go_forward() : Navigate tab history.\n\n" +
      "Constraint: Only call tools when needed. Once actions succeed, stop calling tools and output final response.";

    while (iteration < maxIterations) {
      iteration++;
      console.log(`[ReAct Agent] Running iteration ${iteration}...`);

      if (iteration > 1) {
        const currentTab = await getActiveTab();
        const currentUrl = currentTab ? currentTab.url : "";
        if (currentUrl && currentUrl !== startUrl) {
          console.log(`[ReAct Agent] Page navigation detected (from "${startUrl}" to "${currentUrl}"). Breaking ReAct loop.`);
          finalAnswer = `The browser navigated to a new page: "${currentUrl}". Please ask your next question once the page finishes loading.`;
          break;
        }
      }

      // --- Dynamic Prompt Pruning Logic ---
      let maxHistoryMessages = 4;
      let targetMaxPromptLength = 10000;
      let currentToolOutputLimit = 6000;

      let promptParts = [];
      let fullPrompt = "";

      for (let pruningPass = 0; pruningPass < 4; pruningPass++) {
        promptParts = [];
        const historySlice = chatHistory.slice(-maxHistoryMessages);
        
        for (let i = 0; i < historySlice.length - 1; i++) {
          const msg = historySlice[i];
          if (msg.role === 'user') {
            promptParts.push(`<start_of_turn>user\n${msg.text}<end_of_turn>`);
          } else {
            promptParts.push(`<start_of_turn>model\n${msg.text}<end_of_turn>`);
          }
        }
        
        const latestUserMsg = historySlice[historySlice.length - 1];
        let turnText = `${systemInstruction}\n\n[User Question]\n${latestUserMsg.text}\n\n`;
        
        if (steps.length > 0) {
          turnText += "=== Webpage/Browser Tool History ===\n";
          steps.forEach((step, idx) => {
            turnText += `Attempt ${idx + 1}:\n`;
            turnText += `- Tool Executed: ${step.toolCall}\n`;
            
            let resultText = step.result;
            if (resultText && resultText.length > currentToolOutputLimit) {
              resultText = resultText.substring(0, currentToolOutputLimit) + "\n... [Truncated due to context length limits]";
            }
            turnText += `- Browser Returned: ${resultText}\n\n`;
          });
          turnText += "Please use the Browser Returned information above to either execute additional tool calls (e.g., if a previous tool call returned an error, or if you need to scroll to a specific filename or text you just discovered) or write your final response now. Do not repeat duplicate tool calls with the identical arguments.";
        }
        
        promptParts.push(`<start_of_turn>user\n${turnText}<end_of_turn>`);
        promptParts.push(`<start_of_turn>model\n`);
        
        fullPrompt = promptParts.join('\n');
        
        if (fullPrompt.length <= targetMaxPromptLength) {
          break; // Fits!
        }
        
        if (pruningPass === 0) {
          console.log(`[ReAct Agent] Prompt too long (${fullPrompt.length} chars). Pruning pass 1: reducing history messages to 2.`);
          maxHistoryMessages = 2;
        } else if (pruningPass === 1) {
          console.log(`[ReAct Agent] Prompt too long (${fullPrompt.length} chars). Pruning pass 2: reducing history messages to 1.`);
          maxHistoryMessages = 1;
        } else if (pruningPass === 2) {
          // Calculate dynamic remaining budget for tool outputs
          let basePromptLength = 0;
          let tempPromptParts = [];
          for (let i = 0; i < historySlice.length - 1; i++) {
            const msg = historySlice[i];
            tempPromptParts.push(`<start_of_turn>${msg.role === 'user' ? 'user' : 'model'}\n${msg.text}<end_of_turn>`);
          }
          let tempTurnText = `${systemInstruction}\n\n[User Question]\n${latestUserMsg.text}\n\n`;
          if (steps.length > 0) {
            tempTurnText += "=== Webpage/Browser Tool History ===\n";
            steps.forEach((step, idx) => {
              tempTurnText += `Attempt ${idx + 1}:\n- Tool Executed: ${step.toolCall}\n- Browser Returned: \n\n`;
            });
            tempTurnText += "Please use the Browser Returned information above to either execute additional tool calls (e.g., if a previous tool call returned an error, or if you need to scroll to a specific filename or text you just discovered) or write your final response now. Do not repeat duplicate tool calls with the identical arguments.";
          }
          tempPromptParts.push(`<start_of_turn>user\n${tempTurnText}<end_of_turn>`);
          tempPromptParts.push(`<start_of_turn>model\n`);
          basePromptLength = tempPromptParts.join('\n').length;

          const remainingBudget = targetMaxPromptLength - basePromptLength - 150; // 150 char safety margin
          if (steps.length > 0) {
            currentToolOutputLimit = Math.max(1500, Math.floor(remainingBudget / steps.length));
          } else {
            currentToolOutputLimit = 1500;
          }
          console.log(`[ReAct Agent] Prompt too long (${fullPrompt.length} chars). Pruning pass 3: dynamically setting tool output limit to ${currentToolOutputLimit} characters.`);
        }
      }
      
      console.log("=== LiteRT Agent Debugger: Prompt ===");
      console.log(fullPrompt);
      console.log("=====================================");

      const response = await llmInference.generateResponse(fullPrompt);
      let cleanedResponse = cleanModelResponse(response);
      
      if (!cleanedResponse) {
        console.warn("[ReAct Agent] Warning: Model output was empty after cleaning.");
        cleanedResponse = "[TOOL: none()]";
      }
      
      console.log(`[ReAct Agent] Iteration ${iteration} raw output:`, cleanedResponse);

      const toolRegexGlobal = /\[TOOL:\s*([a-zA-Z0-9_]+)\s*\(((?:(?!\[TOOL:)[\s\S])*?)\)\s*\]?/gi;
      const matches = [...cleanedResponse.matchAll(toolRegexGlobal)];

      if (matches.length > 0) {
        // If there's a none() tool call, we handle it as a fallback
        const noneMatch = matches.find(m => m[1].toLowerCase() === 'none');
        if (noneMatch) {
          const toolName = noneMatch[1].toLowerCase();
          const toolArgs = noneMatch[2];
          const toolRegexLocal = /\[TOOL:\s*none\s*\(((?:(?!\[TOOL:)[\s\S])*?)\)\s*\]?/i;
          let finalResponse = cleanedResponse.replace(toolRegexLocal, '').trim();
          if (finalResponse) {
            finalAnswer = finalResponse;
          } else {
            const finalPrompt = fullPrompt + `${cleanedResponse}<end_of_turn>\n<start_of_turn>user\n[TOOL: none() executed. Please provide your direct response now.]<end_of_turn>\n<start_of_turn>model\n`;
            finalAnswer = cleanModelResponse(await llmInference.generateResponse(finalPrompt));
          }
          break;
        }

        // Show status badge details for all matched tools
        const toolNames = matches.map(m => m[1].toLowerCase());
        botMsgNode.textContent = `Thinking... (Running tools: ${toolNames.join(', ')})`;

        // Run all tool calls in parallel
        const toolPromises = matches.map(async (m) => {
          const toolName = m[1].toLowerCase();
          const toolArgs = m[2];
          const currentToolCall = `[TOOL: ${toolName}(${toolArgs})]`;

          const isDuplicate = steps.some(step => step.toolCall === currentToolCall);
          if (isDuplicate) {
            console.warn(`[ReAct Agent] Detected duplicate tool call: ${currentToolCall}.`);
            return {
              toolCall: currentToolCall,
              result: "Error: You already called this tool with these identical arguments. Please use the results above to answer the user now instead of repeating the call."
            };
          }

          botMsgNode.addToolBadge(toolName, toolArgs);
          
          try {
            const toolResult = await runTool(toolName, toolArgs);
            console.log(`[ReAct Agent] Tool ${toolName} returned:`, toolResult);
            if (toolName === 'scroll_to_text' && !toolResult.startsWith('Error')) {
              scrollExecuted = true;
            }
            return { toolCall: currentToolCall, result: toolResult };
          } catch (err) {
            console.error(`[ReAct Agent] Error executing tool ${toolName}:`, err);
            return { toolCall: currentToolCall, result: `Error executing tool: ${err.message}` };
          }
        });

        const results = await Promise.all(toolPromises);
        
        // Wait a short moment for any pending navigation/URL updates to register
        await new Promise(r => setTimeout(r, 150));

        let navigationTriggered = false;
        let navigationUrl = "";

        results.forEach(res => {
          steps.push({
            toolCall: res.toolCall,
            result: res.result
          });

          if (res.result && res.result.includes("The browser is navigating to:")) {
            navigationTriggered = true;
            const match = res.result.match(/navigating to: "([^"]+)"/);
            if (match) {
              navigationUrl = match[1];
            }
          }
        });

        if (navigationTriggered) {
          console.log("[ReAct Agent] Navigation detected. Breaking ReAct loop early to avoid race conditions.");
          finalAnswer = `I have clicked the link and the browser is navigating to ${navigationUrl ? `"${navigationUrl}"` : 'the new page'}. Please ask your next question once the page finishes loading.`;
          break;
        }

      } else {
        finalAnswer = cleanedResponse;
        break;
      }
    }

    if (!finalAnswer) {
      finalAnswer = "I apologize, but I was unable to complete the query within the maximum reasoning steps.";
    }

    // Programmatic Scroll Fallback
    if (!scrollExecuted) {
      const scrollQueryRegex = /(?:show|scroll|find|go\s+to|display|where\s+is)\s+(?:me\s+)?(?:the\s+)?(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth|last|\d+(?:st|nd|rd|th))\s+(image|media|photo|picture|table|link|url|heading|section)/i;
      const match = promptText.match(scrollQueryRegex);
      if (match) {
        const ordinal = match[1];
        const type = match[2].toLowerCase();
        console.log(`[LiteRT Fallback] Attempting programmatic scroll resolution for: "${ordinal} ${type}"`);
        
        if (!pageSegments || pageSegments.length === 0) {
          await buildPageDatabase();
        }
        
        let targetType = 'media';
        if (type === 'table') targetType = 'table';
        else if (type === 'link' || type === 'url') targetType = 'link';
        else if (type === 'heading' || type === 'section') targetType = 'heading';
        
        const filtered = pageSegments.filter(s => s.type === targetType);
        if (filtered.length > 0) {
          const idx = getOrdinalIndex(ordinal, filtered.length);
          if (idx !== null && idx >= 1 && idx <= filtered.length) {
            const targetSeg = filtered[idx - 1];
            let snippet = "";
            
            if (targetType === 'media') {
              if (targetSeg.url) {
                const parts = targetSeg.url.split('/');
                const lastPart = parts[parts.length - 1];
                snippet = lastPart.split('?')[0].split('#')[0];
                try { snippet = decodeURIComponent(snippet); } catch(e) {}
              }
              if (!snippet && targetSeg.content) {
                snippet = targetSeg.content.replace(/^Alt Text:\s*"/, '').replace(/"$/, '');
              }
            } else if (targetType === 'link') {
              snippet = targetSeg.content;
            } else if (targetType === 'heading') {
              snippet = targetSeg.content.replace(/^\[H\d+\]\s*/, '');
            } else if (targetType === 'table') {
              snippet = targetSeg.content.split('\n')[0].replace(/[|#]/g, '').trim();
            }
            
            if (snippet) {
              console.log(`[LiteRT Fallback] Programmatic scroll to resolved ${ordinal} ${type}: "${snippet}"`);
              botMsgNode.addToolBadge('scroll_to_text', snippet);
              try {
                const fallbackResult = await executeContentScriptTool('SCROLL_TO_TEXT', { snippet });
                console.log(`[LiteRT Fallback] Scroll result:`, fallbackResult);
              } catch (err) {
                console.error(`[LiteRT Fallback] Programmatic scroll failed:`, err);
              }
            }
          }
        }
      }
    }

    const parsed = parseModelResponse(finalAnswer);
    if (parsed.thoughts && parsed.response) {
      botMsgNode.textContent = parsed.response;
      botMsgNode.addReasoningDetails(parsed.thoughts);
    } else {
      botMsgNode.textContent = finalAnswer;
    }
    chatHistory.push({ role: 'model', text: finalAnswer });
    await saveMessageToHistory('model', finalAnswer);
    
  } catch (err) {
    botMsgNode.textContent = `Error: ${err.message}`;
    chatHistory.pop();
  } finally {
    currentBotMessageNode = null;
    sendBtn.disabled = false;
    chatContainer.scrollTop = chatContainer.scrollHeight;
  }
}

// --- Event Binding & Startup ---

// Select Bindings
llmModelSelect.addEventListener('change', (e) => {
  currentLlmKey = e.target.value;
  console.log(`LLM changed to: ${currentLlmKey}`);
  checkCache();
});

embedModelSelect.addEventListener('change', (e) => {
  currentEmbedKey = e.target.value;
  console.log(`Embedder changed to: ${currentEmbedKey}`);
  checkCache();
});

// Download Bindings
llmDownloadBtn.addEventListener('click', () => {
  downloadModel(currentLlmKey, LLM_MODELS[currentLlmKey]);
});
embedDownloadBtn.addEventListener('click', () => {
  downloadModel(currentEmbedKey, EMBED_MODELS[currentEmbedKey]);
});

cancelBtn.addEventListener('click', () => {
  if (downloadAbortController) {
    downloadAbortController.abort();
  }
});

// Delete Bindings
llmDeleteBtn.addEventListener('click', () => {
  handleDelete(currentLlmKey, LLM_MODELS[currentLlmKey]);
});
embedDeleteBtn.addEventListener('click', () => {
  handleDelete(currentEmbedKey, EMBED_MODELS[currentEmbedKey]);
});

// Main Load Binding
mainLoadBtn.addEventListener('click', initModel);

// Header controls
headerClearBtn.addEventListener('click', resetChatSession);

sendBtn.addEventListener('click', handleSend);
promptInput.addEventListener('keydown', (e) => {
  if (e.key === 'Enter' && !e.shiftKey) {
    e.preventDefault();
    handleSend();
  }
});

promptInput.addEventListener('input', () => {
  promptInput.style.height = 'auto';
  promptInput.style.height = Math.min(promptInput.scrollHeight, 120) + 'px';
  sendBtn.disabled = promptInput.value.trim().length === 0 || llmInference === null;
});

// --- Local File Loader Bindings ---

llmUploadBtn.addEventListener('click', () => {
  llmFileInput.click();
});

embedUploadBtn.addEventListener('click', () => {
  embedFileInput.click();
});

llmFileInput.addEventListener('change', async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  
  llmFileInput.value = '';
  
  if (!file.name.endsWith('.task') && !file.name.endsWith('.litertlm')) {
    alert("Invalid file type! The Inference Model (LLM) must have a '.task' or '.litertlm' extension.");
    return;
  }

  const sizeInGB = file.size / (1024 * 1024 * 1024);
  console.log(`User imported LLM file size: ${sizeInGB.toFixed(2)} GB`);

  const expectedSizes = {
    'gemma-4-e2b-it': 2.0,
    'gemma-4-e4b-it': 3.0,
    'gemma-4-12b-it': 6.10,
    'qwen3-8b': 4.55,
    'qwen3-14b': 8.06
  };
  const expected = expectedSizes[currentLlmKey] || 3.0;
  if (Math.abs(sizeInGB - expected) > 1.5) {
    const confirmChoice = confirm(
      `Warning: You selected ${LLM_MODELS[currentLlmKey].name}, which expects a file size around ${expected.toFixed(2)} GB. ` +
      `The imported file size is ${sizeInGB.toFixed(2)} GB. ` +
      `Do you want to continue importing this file?`
    );
    if (!confirmChoice) return;
  }

  await handleLocalImport(file, currentLlmKey, LLM_MODELS[currentLlmKey]);
});

embedFileInput.addEventListener('change', async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  
  embedFileInput.value = '';
  
  if (!file.name.endsWith('.tflite') && !file.name.endsWith('.task')) {
    alert("Invalid file type! The Embedding Model must have a '.tflite' or '.task' extension.");
    return;
  }

  const sizeInMB = file.size / (1024 * 1024);
  console.log(`User imported embedding file size: ${sizeInMB.toFixed(1)} MB`);

  if (currentEmbedKey === 'universal-sentence-encoder' && sizeInMB > 15) {
    const confirmChoice = confirm(
      `Warning: You selected Universal Sentence Encoder, but the imported file size is ${sizeInMB.toFixed(1)} MB, ` +
      `which looks like MobileBERT. Do you want to continue importing this file?`
    );
    if (!confirmChoice) return;
  } else if (currentEmbedKey === 'mobilebert-embed' && sizeInMB < 15) {
    const confirmChoice = confirm(
      `Warning: You selected MobileBERT, but the imported file size is ${sizeInMB.toFixed(1)} MB, ` +
      `which looks like Universal Sentence Encoder. Do you want to continue importing this file?`
    );
    if (!confirmChoice) return;
  }

  await handleLocalImport(file, currentEmbedKey, EMBED_MODELS[currentEmbedKey]);
});

// --- Tab Listeners for Auto Page Re-indexing ---

chrome.tabs.onActivated.addListener(() => {
  if (llmInference && textEmbedder) {
    buildPageDatabase();
  }
});

chrome.tabs.onUpdated.addListener((tabId, changeInfo, tab) => {
  if (tab.active && llmInference && textEmbedder) {
    if (changeInfo.status === 'complete' || changeInfo.url) {
      buildPageDatabase();
    }
  }
});

// Initialize temperature slider and UI
if (tempSlider) {
  tempSlider.value = currentTemperature;
  updateTemperatureUI(currentTemperature);
  tempSlider.addEventListener('input', (e) => {
    const val = parseFloat(e.target.value);
    currentTemperature = val;
    updateTemperatureUI(val);
    try {
      localStorage.setItem('litert_model_temperature', val.toString());
    } catch (err) {
      console.warn("Failed to save temperature to localStorage:", err);
    }
  });
}

// Check cache immediately on startup
checkCache();
