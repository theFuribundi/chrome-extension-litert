# LiteRT-LM Local WebGPU Chatbot Chrome Extension

**Developed by: Kevin B. McLaughlin**

A Proof of Concept (PoC) Chrome Extension (Manifest V3) that runs LLM inference 100% locally on your computer's GPU using WebGPU, WebAssembly, and Google's **LiteRT-LM** (formerly MediaPipe GenAI Tasks). The extension is context-aware and can read the active tab's web page text to answer your questions.

---

## Key Features

* **100% Local Inference**: Your prompts, conversation history, and webpage text are processed on-device. No data is sent to external servers.
* **Multi-Model Support**: Select and switch between:
  * **Gemma 2B (Lightweight)**: ~2.0 GB download, fast execution, low memory footprint.
  * **Gemma 4B (High Intelligence)**: ~3.0 GB download, more capable reasoning, higher VRAM utilization.
* **On-Demand VRAM Management**: Switching models dynamically unloads the active model from GPU memory (VRAM) and resets the session cleanly.
* **Blob Object URL Loading**: Uses a temporary local Object URL (`URL.createObjectURL(blob)`) to stream model weights directly to WebAssembly and WebGPU. This keeps JavaScript RAM usage at zero, bypasses Chrome's 2.0 GB V8 ArrayBuffer limit, and avoids memory out-of-bounds crashes.
* **IndexedDB Multi-Key Cache**: Persistently stores model files in local browser cache. Once a model is downloaded, it launches instantly.
* **Dynamic Content Extraction**: Cleanly extracts target page text (`innerText`) via script injection to provide context for page-based questions.

---

## Prerequisites

1. **Google Chrome** (v113+ recommended for WebGPU support).
2. **WebGPU Hardware Support**: WebGPU must be enabled on your browser.
   * If WebGPU is not running, go to `chrome://flags` and ensure **Unsafe WebGPU** or hardware acceleration flags are enabled if your operating system requires it (especially on Linux/Ubuntu).

---

## Installation Guide

Follow these steps to load the extension into your Chrome browser:

1. **Locate the Build Directory**:
   The built extension resides in the `dist` directory:
   `C:\Users\Kevin\.gemini\antigravity\scratch\chrome-extension-litert\dist`
   
2. **Open Extensions Page**:
   Open a tab in Chrome and navigate to **`chrome://extensions/`**.

3. **Enable Developer Mode**:
   Toggle the **Developer mode** switch in the top-right corner to **On**.

4. **Load the Unpacked Extension**:
   * Click the **Load unpacked** button in the top-left corner.
   * Select the **`dist`** folder located inside the project path:
     `C:\Users\Kevin\.gemini\antigravity\scratch\chrome-extension-litert\dist`

5. **Verify**:
   You should now see the card **"LiteRT-LM Chrome Extension PoC"** in your list of active extensions.

---

## How to Use

1. **Open the Side Panel**:
   Click the Extension icon (puzzle piece) in the top-right of the Chrome toolbar, and select **LiteRT-LM Chrome Extension PoC** (or click the Side Panel toolbar icon and select the extension from the dropdown).
   
2. **Select your AI Model**:
   In the header dropdown, choose between **Gemma 2B** and **Gemma 4B**.
   
3. **Download or Load Local File (Proxy Workaround)**:
   * **Online**: If your network allows connections to Hugging Face, click the **Download Gemma** button to download and cache the model.
   * **Offline/Work Proxy**: If Hugging Face is blocked by a corporate proxy, you can download the `.task` file on an unrestricted network, place it on your machine (e.g. in your `Downloads` folder), and click **Load Local Model (.task)** to select the file. Once imported, it is saved directly into the browser's IndexedDB cache so it launches instantly next time without re-selecting.
   
4. **Initialize & Chat**:
   * If a model is already cached, click the **Initialize & Start Chat** button. Shaders compile, and the chat interface opens.
   * You can ask questions about the page (e.g. *"Summarize this webpage"* or *"What is this article about?"*).
   
5. **Switch Models**:
   * Select the other model from the dropdown at any point.
   * The current model will unload from GPU memory, the chat resets, and you can download or run the other model.
   
6. **Reclaim Disk Space**:
   * Click the **Trash icon** in the header or the **Delete Model Cache** button in the manager view to delete the cached file for the currently selected model.

---

## Development and Build Instructions

If you make modifications to the extension source code:

### 1. Install Dependencies
Run this in the root of the project to install packages:
```bash
npm install
```

### 2. Build the Project
Compile the assets and build the `dist` distribution:
```bash
npm run build
```

### 3. Reload Extension
Go back to `chrome://extensions/` and click the circular **Reload** icon on the extension card to apply the changes.
