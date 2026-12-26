# gpuuu — Colab Perplexity (DeepSeek-R1 on Google Colab T4 GPU)

A lightweight, Perplexity-style web interface for [`google-colab-cli`](https://pypi.org/project/google-colab-cli/) that lets you spin up a Google Colab T4 GPU, install Ollama, and chat with open DeepSeek-R1 models (`deepseek-r1:8b`, `7b`, `14b`), upload files, or run Python/Shell/Colab CLI commands.

## Setup

1. Install `google-colab-cli` and `keyrings.alt`:
   ```bash
   pip install --upgrade google-colab-cli keyrings.alt
   ```

2. Configure persistent keyring storage (required on headless Linux / Termux):
   ```bash
   export PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring
   echo 'export PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring' >> ~/.bashrc
   ```

3. Authenticate once with Google OAuth2:
   ```bash
   PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring colab --auth=oauth2 usage
   ```

4. Start the web UI:
   ```bash
   python3 server.py
   ```
   Open `http://localhost:8765` in your browser, click **Start T4 & Load Model**, and start chatting.

## Features
- **Perplexity-style UI**: Clean hero search box, formatted Markdown answers, and collapsible `<think>` reasoning blocks.
- **One-click DeepSeek-R1 on T4**: Automatically provisions a Colab T4 GPU session, installs Ollama, and pulls `deepseek-r1:8b` (or `7b` / `14b`).
- **File Upload**: Attach text/code/data files in the composer or upload them directly to the Colab VM.
- **Multi-mode**: Switch between **Ask AI**, **Python**, **Shell (`!`)**, and **Colab CLI** anytime.
