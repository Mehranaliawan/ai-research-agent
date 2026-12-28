# 🔬 AI Research Agent (CrewAI + Gemini Helium)

A beginner-friendly, single-agent AI research assistant built with **CrewAI**, **DuckDuckGo Search**, **Gemini Helium** (with automatic free-tier fallback), and **Streamlit**.

## ✨ Features
- **Single-Agent Research Workflow**: Uses CrewAI to plan, search the web, and synthesize structured Markdown reports.
- **Free Web Search**: Powered by DuckDuckGo (`duckduckgo-search`) with no extra API key required.
- **Automatic Gemini Fallback**: Starts with `gemini/gemini-helium` and automatically falls back to `gemini-3.8-flash`, `gemini-3.6-flash`, and `gemini-3.5-flash-lite` if free-tier rate limits (`429`) are hit.
- **Modern UI/UX**: Dark-themed Streamlit interface with preset topics, live status tracking, and one-click `.md` report downloads.

## 🚀 Quick Start (Local)

1. **Create and activate a virtual environment**
   ```bash
   python -m venv venv
   # Windows:
   venv\Scripts\activate
   # Mac/Linux:
   source venv/bin/activate
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Set up your Gemini API key**
   Create a `.env` file in the root folder:
   ```env
   GEMINI_API_KEY=your_api_key_here
   ```
   *(Get a free API key from [Google AI Studio](https://aistudio.google.com).)*

4. **Run the app**
   ```bash
   streamlit run app.py
   ```

## ☁️ Deploy on Streamlit Community Cloud

1. Push this repository to GitHub (make sure `.env` is ignored).
2. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with GitHub.
3. Click **Create app**, select this repo, branch `main`, and main file `app.py`.
4. Open **Advanced settings** → **Secrets** and add:
   ```toml
   GEMINI_API_KEY = "your_api_key_here"
   ```
5. Click **Deploy!**
