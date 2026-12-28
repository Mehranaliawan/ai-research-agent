import os
import streamlit as st
from datetime import datetime
from dotenv import load_dotenv
from crewai import Agent, Task, Crew, Process, LLM
from crewai.tools import BaseTool
from duckduckgo_search import DDGS

# Load local .env file (used when running locally on your computer)
load_dotenv()

# ---------------------------------------------------------------------------
# 1. Page Configuration & Custom CSS (Modern UI/UX)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="AI Research Agent | CrewAI + Gemini Helium",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
    <style>
    .main-header {
        background: linear-gradient(135deg, #4F46E5 0%, #7C3AED 100%);
        padding: 1.8rem 2rem;
        border-radius: 14px;
        margin-bottom: 1.5rem;
        box-shadow: 0 10px 25px rgba(79, 70, 229, 0.25);
    }
    .main-header h1 {
        color: #FFFFFF;
        margin: 0;
        font-size: 2rem;
        font-weight: 700;
    }
    .main-header p {
        color: #E0E7FF;
        margin: 0.4rem 0 0 0;
        font-size: 1rem;
    }
    .report-card {
        background-color: #1E293B;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1.8rem;
        margin-top: 1rem;
    }
    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.2s ease;
    }
    </style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# 2. Gemini Models & Free-Tier Fallback Chain (2026)
# ---------------------------------------------------------------------------
FALLBACK_MODELS = [
    ("gemini/gemini-helium", "Gemini Helium (Primary)"),
    ("gemini/gemini-3.8-flash", "Gemini 3.8 Flash (Fallback 1)"),
    ("gemini/gemini-3.6-flash", "Gemini 3.6 Flash (Fallback 2)"),
    ("gemini/gemini-3.5-flash-lite", "Gemini 3.5 Flash-Lite (Fallback 3)"),
]

# ---------------------------------------------------------------------------
# 3. Free Web Search Tool (DuckDuckGo)
# ---------------------------------------------------------------------------
class DuckDuckGoSearchTool(BaseTool):
    name: str = "DuckDuckGo Web Search"
    description: str = (
        "Searches the web for recent, factual information on a given topic. "
        "Input should be a clear search query string."
    )

    def _run(self, query: str) -> str:
        try:
            with DDGS() as ddgs:
                results = list(ddgs.text(query, max_results=6))
            if not results:
                return "No search results found for this query."
            formatted = []
            for i, r in enumerate(results, 1):
                title = r.get("title", "No title")
                href = r.get("href", "")
                body = r.get("body", "")
                formatted.append(f"{i}. **{title}**\n   - Snippet: {body}\n   - Source: {href}")
            return "\n\n".join(formatted)
        except Exception as e:
            return f"Search error occurred: {str(e)}"

# ---------------------------------------------------------------------------
# 4. Run Single-Agent Research Crew with Automatic Model Fallback
# ---------------------------------------------------------------------------
def run_research_with_fallback(topic: str, depth: str, api_key: str, status_container):
    search_tool = DuckDuckGoSearchTool()

    for model_id, model_label in FALLBACK_MODELS:
        try:
            status_container.update(
                label=f"🤖 Researching with **{model_label}**...", state="running"
            )

            # Note: Do not set temperature for Gemini Helium / Gemini 4 models
            llm = LLM(
                model=model_id,
                api_key=api_key,
            )

            researcher = Agent(
                role="Senior AI Research Analyst",
                goal=(
                    f"Conduct thorough, factual web research on '{topic}' and produce "
                    f"a well-structured, insightful {depth.lower()} report with cited sources."
                ),
                backstory=(
                    "You are an expert research analyst known for synthesizing complex topics "
                    "into clear, accurate, and actionable reports. You always verify facts using "
                    "DuckDuckGo search before writing and include source URLs."
                ),
                tools=[search_tool],
                llm=llm,
                verbose=False,
                allow_delegation=False,
            )

            task = Task(
                description=(
                    f"Research the following topic using the DuckDuckGo Web Search tool: '{topic}'.\n\n"
                    f"Report depth: {depth}.\n"
                    "Structure your final report clearly in Markdown with:\n"
                    "1. **Executive Summary**\n"
                    "2. **Key Findings & Current Trends** (bullet points)\n"
                    "3. **Detailed Analysis**\n"
                    "4. **Challenges / Limitations & Future Outlook**\n"
                    "5. **Sources** (list the URLs returned by DuckDuckGo)"
                ),
                expected_output=(
                    "A comprehensive, well-formatted Markdown research report with clear headings, "
                    "factual insights, and real source links."
                ),
                agent=researcher,
            )

            crew = Crew(
                agents=[researcher],
                tasks=[task],
                process=Process.sequential,
                verbose=False,
            )

            result = crew.kickoff()
            return str(result), model_label

        except Exception as e:
            err_msg = str(e).lower()
            # Trigger fallback on rate limits (429), quota exhaustion, or temporary overload
            if any(k in err_msg for k in ["429", "rate", "quota", "resourceexhausted", "overloaded", "unavailable"]):
                st.toast(f"⚠️ {model_label} hit a limit. Switching to next Gemini model...", icon="🔄")
                continue
            else:
                # Re-raise unrelated errors (e.g., invalid API key)
                raise e

    raise RuntimeError(
        "All Gemini models in the fallback chain reached their free-tier rate limit. "
        "Please wait a minute and try again."
    )

# ---------------------------------------------------------------------------
# 5. Sidebar Controls
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### ⚙️ Configuration")

    # Try Streamlit Cloud secrets / env variable first, otherwise let user paste it
    default_key = st.secrets.get("GEMINI_API_KEY", os.getenv("GEMINI_API_KEY", "")) if hasattr(st, "secrets") else os.getenv("GEMINI_API_KEY", "")
    api_key = st.text_input(
        "Gemini API Key",
        value=default_key,
        type="password",
        help="Get a free key from Google AI Studio (aistudio.google.com). Never commit keys to GitHub!",
    )

    depth = st.selectbox(
        "Report Depth",
        options=["Concise Brief", "Standard Report", "Deep Dive"],
        index=1,
    )

    st.markdown("---")
    st.markdown("### 🔄 Active Fallback Chain")
    st.caption("If Gemini Helium hits free-tier rate limits, the app automatically switches:")
    for i, (_, label) in enumerate(FALLBACK_MODELS, 1):
        st.markdown(f"`{i}.` {label}")

    st.markdown("---")
    st.caption("Built with **CrewAI** • **DuckDuckGo** • **Gemini** • **Streamlit**")

# ---------------------------------------------------------------------------
# 6. Main Interface
# ---------------------------------------------------------------------------
st.markdown("""
    <div class="main-header">
        <h1>🔬 AI Research Agent</h1>
        <p>Powered by CrewAI single-agent orchestration, free DuckDuckGo web search, and Gemini Helium with auto-fallback.</p>
    </div>
""", unsafe_allow_html=True)

# Quick example topic buttons
st.markdown("**Quick Try:**")
col1, col2, col3 = st.columns(3)
if "topic_input" not in st.session_state:
    st.session_state.topic_input = ""

if col1.button("Agentic AI Trends in 2026", use_container_width=True):
    st.session_state.topic_input = "Agentic AI trends and real-world applications in 2026"
if col2.button("Renewable Energy in Pakistan", use_container_width=True):
    st.session_state.topic_input = "Growth and challenges of solar and renewable energy in Pakistan"
if col3.button("AI in Healthcare Diagnostics", use_container_width=True):
    st.session_state.topic_input = "Recent breakthroughs in AI for medical diagnostics"

topic = st.text_area(
    "Enter your research topic:",
    value=st.session_state.topic_input,
    placeholder="e.g., Utility-aware machine learning algorithms for healthcare decision support...",
    height=95,
)

run_btn = st.button("🚀 Generate Research Report", type="primary", use_container_width=True)

# Initialize session state for report persistence
if "report_text" not in st.session_state:
    st.session_state.report_text = None
if "used_model" not in st.session_state:
    st.session_state.used_model = None
if "last_topic" not in st.session_state:
    st.session_state.last_topic = ""

if run_btn:
    if not api_key:
        st.error("Please enter your **Gemini API Key** in the sidebar (or configure it in Streamlit Secrets).")
    elif not topic.strip():
        st.warning("Please enter a research topic first.")
    else:
        with st.status("Initializing AI Research Agent...", expanded=True) as status:
            try:
                report, model_used = run_research_with_fallback(
                    topic=topic.strip(),
                    depth=depth,
                    api_key=api_key.strip(),
                    status_container=status,
                )
                st.session_state.report_text = report
                st.session_state.used_model = model_used
                st.session_state.last_topic = topic.strip()
                status.update(label=f"✅ Report complete! (Generated with {model_used})", state="complete")
            except Exception as e:
                status.update(label="❌ Research failed", state="error")
                st.error(f"An error occurred: {str(e)}")

# Display generated report
if st.session_state.report_text:
    st.markdown("---")
    meta_col1, meta_col2 = st.columns([3, 1])
    with meta_col1:
        st.success(f"**Model Used:** {st.session_state.used_model}")
    with meta_col2:
        filename = f"research_report_{datetime.now().strftime('%Y%m%d_%H%M')}.md"
        st.download_button(
            label="📥 Download Report (.md)",
            data=st.session_state.report_text,
            file_name=filename,
            mime="text/markdown",
            use_container_width=True,
        )

    st.markdown('<div class="report-card">', unsafe_allow_html=True)
    st.markdown(st.session_state.report_text)
    st.markdown("</div>", unsafe_allow_html=True)
