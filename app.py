import os
import html
import time
from datetime import datetime
from collections import Counter

import streamlit as st

from src.pdf_loader import load_pdf, load_text
from src.media import transcribe, transcript_to_chunks
from src.vectorstore import add_chunks, get_stats, reset_index, collection
from src.qa import answer_question

st.set_page_config(page_title="OmniMind", page_icon="🧠", layout="wide")

# ------------------------------------------------------------------ styling
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
.stApp {
  font-family: 'Inter', sans-serif;
  background:
    radial-gradient(900px 500px at 10% -10%, rgba(124,108,240,.22), transparent 60%),
    radial-gradient(800px 500px at 100% 0%, rgba(34,211,238,.14), transparent 55%),
    radial-gradient(700px 500px at 50% 110%, rgba(79,141,247,.12), transparent 60%),
    #0A0C13;
  background-attachment: fixed;
}
#MainMenu, footer {visibility: hidden;}
header[data-testid="stHeader"] {background: transparent;}
[data-testid="stToolbar"] {display: none;}
.block-container {padding-top: 2rem; max-width: 1120px;}

@keyframes flow {0%{background-position:0% 50%}50%{background-position:100% 50%}100%{background-position:0% 50%}}
@keyframes floaty {0%,100%{transform:translateY(0)}50%{transform:translateY(-8px)}}
@keyframes glow {0%,100%{opacity:.55}50%{opacity:1}}

/* ---------- hero ---------- */
.hero {
  position: relative; overflow: hidden; padding: 2.4rem 2.5rem; border-radius: 26px;
  background: linear-gradient(135deg, rgba(124,108,240,.38), rgba(34,211,238,.16));
  border: 1px solid rgba(255,255,255,.14);
  box-shadow: 0 20px 60px rgba(0,0,0,.35), inset 0 1px 0 rgba(255,255,255,.12);
  margin-bottom: 1.6rem;
}
.hero::after {
  content: ""; position: absolute; right: -80px; top: -80px; width: 320px; height: 320px;
  border-radius: 50%; background: radial-gradient(circle, rgba(124,108,240,.55), transparent 70%);
  animation: glow 5s ease-in-out infinite;
}
.hero .pill {
  display: inline-block; font-size: .75rem; font-weight: 600; letter-spacing: .04em;
  padding: .28rem .8rem; border-radius: 999px; margin-bottom: .9rem;
  background: rgba(255,255,255,.1); border: 1px solid rgba(255,255,255,.18); color: #D9DDF5;
}
.hero h1 {
  margin: 0; font-size: 2.5rem; font-weight: 800; letter-spacing: -.8px; position: relative; z-index: 1;
  background: linear-gradient(90deg, #FFFFFF, #C9C2FF, #9FE9F7, #FFFFFF);
  background-size: 300% 100%; animation: flow 10s ease infinite;
  -webkit-background-clip: text; background-clip: text; color: transparent;
}
.hero p {margin: .55rem 0 0; color: #C3C9DD; font-size: 1.05rem; max-width: 640px; position: relative; z-index: 1;}

/* ---------- cards ---------- */
.stat {
  position: relative; background: rgba(20,25,38,.75); backdrop-filter: blur(10px);
  border: 1px solid #263048; border-top: 3px solid var(--c); border-radius: 18px;
  padding: 1.1rem 1.2rem; transition: .25s;
}
.stat:hover {transform: translateY(-6px); box-shadow: 0 14px 34px rgba(0,0,0,.4), 0 0 0 1px var(--c);}
.stat .ico {width: 40px; height: 40px; border-radius: 12px; display: grid; place-items: center;
  font-size: 1.25rem; background: #1D2436; margin-bottom: .6rem;}
.stat .num {font-size: 2.1rem; font-weight: 800; line-height: 1;}
.stat .lbl {color: #8E98B0; font-size: .84rem; margin-top: .3rem;}

.feat {background: rgba(20,25,38,.75); border: 1px solid #263048; border-radius: 18px;
  padding: 1.25rem; height: 100%; transition: .25s;}
.feat:hover {transform: translateY(-5px); border-color: var(--c); box-shadow: 0 12px 30px rgba(0,0,0,.35);}
.feat .ico {font-size: 1.8rem; animation: floaty 4s ease-in-out infinite;}
.feat h4 {margin: .5rem 0 .25rem; font-size: 1.05rem; font-weight: 700;}
.feat p {margin: 0; color: #8E98B0; font-size: .87rem; line-height: 1.5;}

.step {display: flex; gap: .8rem; align-items: flex-start; background: rgba(20,25,38,.75);
  border: 1px solid #263048; border-radius: 16px; padding: 1rem 1.1rem; height: 100%;}
.step .n {flex: none; width: 30px; height: 30px; border-radius: 50%; display: grid; place-items: center;
  font-weight: 800; font-size: .85rem; color: #fff; background: linear-gradient(135deg,#7C6CF0,#4F8DF7);}
.step b {display: block; font-size: .95rem;}
.step span {color: #8E98B0; font-size: .82rem;}

.sec {font-size: 1.15rem; font-weight: 700; margin: 1.6rem 0 .8rem; display: flex; align-items: center; gap: .5rem;}
.sec::after {content: ""; flex: 1; height: 1px; background: linear-gradient(90deg,#2A3247,transparent);}

.src {background: rgba(14,18,28,.8); border: 1px solid #263048; border-left: 3px solid var(--c, #7C6CF0);
  border-radius: 12px; padding: .7rem .95rem; margin-bottom: .55rem;}
.src .meta {font-size: .88rem; font-weight: 600; display: flex; align-items: center; gap: .5rem; flex-wrap: wrap;}
.src .txt {color: #8E98B0; font-size: .82rem; margin-top: .3rem; line-height: 1.5;}

.tbadge {display: inline-flex; align-items: center; gap: .3rem; padding: .12rem .7rem; border-radius: 999px;
  font-size: .74rem; font-weight: 600; color: var(--c); border: 1px solid var(--c); background: rgba(255,255,255,.03);}
.loc {display: inline-block; padding: .12rem .65rem; border-radius: 999px; font-size: .74rem; font-weight: 600;
  background: rgba(124,108,240,.2); color: #BDB4FF;}

.empty {text-align: center; padding: 2.8rem 1rem; color: #8E98B0; border: 2px dashed #2A3247;
  border-radius: 20px; background: rgba(20,25,38,.4); margin-bottom: 1rem;}
.empty .big {font-size: 2.6rem; animation: floaty 4s ease-in-out infinite;}

.side-logo {display: flex; align-items: center; gap: .7rem; margin-bottom: .2rem;}
.side-logo .lg {width: 42px; height: 42px; border-radius: 13px; display: grid; place-items: center; font-size: 1.4rem;
  background: linear-gradient(135deg,#7C6CF0,#4F8DF7); box-shadow: 0 8px 24px rgba(124,108,240,.45);}
.side-logo b {font-size: 1.25rem; font-weight: 800; letter-spacing: -.3px;}
.side-logo small {display: block; color: #8E98B0; font-size: .72rem;}
.status {background: rgba(20,25,38,.8); border: 1px solid #263048; border-radius: 14px; padding: .85rem 1rem; margin-top: .4rem;}
.status .row {display: flex; justify-content: space-between; font-size: .82rem; color: #8E98B0; padding: .15rem 0;}
.status .row b {color: #E8EBF4;}
.dots {display: flex; gap: .4rem; margin-top: .5rem;}
.dots i {width: 9px; height: 9px; border-radius: 50%; background: var(--c);}
.live {display:inline-block; width:8px; height:8px; border-radius:50%; background:#3ECF8E; margin-right:.4rem;
  box-shadow:0 0 10px #3ECF8E; animation: glow 2s infinite;}

/* ---------- sidebar menu ---------- */
section[data-testid="stSidebar"] {background: rgba(12,15,24,.92); border-right: 1px solid #1F2638;}
section[data-testid="stSidebar"] div[role="radiogroup"] {gap: .3rem;}
section[data-testid="stSidebar"] div[role="radiogroup"] label {
  padding: .65rem 1rem; border-radius: 12px; width: 100%; transition: .18s; cursor: pointer;
  border: 1px solid transparent;}
section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {background: #1A2132; border-color: #2A3247;}
section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {display: none;}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
  background: linear-gradient(90deg,#7C6CF0,#4F8DF7); box-shadow: 0 8px 22px rgba(124,108,240,.35);}
section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {color: #fff; font-weight: 700;}

/* ---------- widgets ---------- */
div[data-testid="stChatMessage"] {background: rgba(20,25,38,.75); border: 1px solid #263048;
  border-radius: 18px; padding: 1rem 1.1rem; backdrop-filter: blur(8px);}
div[data-testid="stChatInput"] {border-radius: 18px; border: 1px solid #2F3850; box-shadow: 0 10px 30px rgba(0,0,0,.3);}
.stButton > button, .stDownloadButton > button {border-radius: 12px; font-weight: 600; transition: .2s;
  border: 1px solid #2F3850;}
.stButton > button:hover {transform: translateY(-2px); border-color: #7C6CF0; box-shadow: 0 8px 20px rgba(124,108,240,.25);}
.stButton > button[kind="primary"] {background: linear-gradient(135deg,#7C6CF0,#4F8DF7); border: 0; color: #fff;
  box-shadow: 0 8px 22px rgba(124,108,240,.35);}
div[data-testid="stFileUploader"] section {border: 2px dashed #36405A; border-radius: 18px;
  background: rgba(14,18,28,.7); padding: 1.5rem;}
div[data-testid="stFileUploader"] section:hover {border-color: #7C6CF0;}
div[data-baseweb="tab-list"] {gap: .4rem; background: rgba(20,25,38,.8); padding: .3rem; border-radius: 14px;
  border: 1px solid #263048; width: fit-content;}
button[data-baseweb="tab"] {border-radius: 10px; padding: .45rem 1.1rem; font-weight: 600; background: transparent;}
button[data-baseweb="tab"][aria-selected="true"] {background: linear-gradient(135deg,#7C6CF0,#4F8DF7); color: #fff;}
div[data-baseweb="tab-highlight"], div[data-baseweb="tab-border"] {display: none;}
div[data-testid="stExpander"] {border: 1px solid #263048; border-radius: 14px; background: rgba(14,18,28,.6);}
::-webkit-scrollbar {width: 9px;} ::-webkit-scrollbar-thumb {background: #2A3247; border-radius: 9px;}
</style>
""", unsafe_allow_html=True)

# ------------------------------------------------------------------ constants
ICON = {"pdf": "📄", "text": "📝", "voice": "🎙️", "video": "🎬"}
LABEL = {"pdf": "PDF", "text": "Text", "voice": "Voice", "video": "Video"}
COLOR = {"pdf": "#F97316", "text": "#4F8DF7", "voice": "#3ECF8E", "video": "#A78BFA"}
NAV = ["🏠  Home", "💬  Chat", "➕  Add content", "📚  Library"]

for k, v in {"messages": [], "toast": None, "transcript": None,
             "pending": None, "nav": NAV[0]}.items():
    st.session_state.setdefault(k, v)

if st.session_state.toast:
    st.toast(st.session_state.toast, icon="✅")
    st.session_state.toast = None


# ------------------------------------------------------------------ helpers
def goto(page):
    st.session_state.nav = page


def hero(pill, title, sub):
    st.markdown(f'<div class="hero"><span class="pill">{pill}</span>'
                f'<h1>{title}</h1><p>{sub}</p></div>', unsafe_allow_html=True)


def section(text):
    st.markdown(f'<div class="sec">{text}</div>', unsafe_allow_html=True)


def stat(col, icon, num, label, color):
    col.markdown(f'<div class="stat" style="--c:{color}"><div class="ico">{icon}</div>'
                 f'<div class="num">{num}</div><div class="lbl">{label}</div></div>',
                 unsafe_allow_html=True)


def feat(col, icon, title, text, color):
    col.markdown(f'<div class="feat" style="--c:{color}"><div class="ico">{icon}</div>'
                 f'<h4>{title}</h4><p>{text}</p></div>', unsafe_allow_html=True)


def step(col, n, title, text):
    col.markdown(f'<div class="step"><div class="n">{n}</div><div><b>{title}</b>'
                 f'<span>{text}</span></div></div>', unsafe_allow_html=True)


def empty(icon, text):
    st.markdown(f'<div class="empty"><div class="big">{icon}</div>{text}</div>',
                unsafe_allow_html=True)


def tbadge(kind):
    c = COLOR.get(kind, "#7C6CF0")
    return (f'<span class="tbadge" style="--c:{c}">{ICON.get(kind, "📄")} '
            f'{LABEL.get(kind, kind)}</span>')


def chunk_counts():
    metas = collection.get(include=["metadatas"])["metadatas"] or []
    return Counter(m["source"] for m in metas)


def stream_text(text):
    for word in text.split(" "):
        yield word + " "
        time.sleep(0.012)


def finish(chunks, name):
    if not chunks:
        st.error("No content found to index.")
        return
    if name in get_stats()["sources"]:
        st.warning(f"'{name}' is already indexed.")
        return
    with st.spinner("Indexing..."):
        add_chunks(chunks)
    st.session_state.toast = f"Indexed {len(chunks)} chunks from {name}"
    st.rerun()


def handle_media(file, name, kind):
    os.makedirs("data", exist_ok=True)
    path = os.path.join("data", name)
    with open(path, "wb") as f:
        f.write(file.getvalue())
    try:
        with st.status("Processing...", expanded=True) as status:
            st.write("⬆️ Uploading to Gemini and transcribing...")
            text = transcribe(path, is_video=(kind == "video"))
            st.write("✂️ Building timestamped chunks...")
            chunks = transcript_to_chunks(text, name, kind)
            status.update(label="Transcription complete", state="complete")
        st.session_state.transcript = text
        finish(chunks, name)
    except Exception as e:
        st.error(f"Error: {e}")


def show_sources(sources):
    with st.expander(f"📚 Sources ({len(sources)})"):
        for h in sources:
            c = COLOR.get(h["type"], "#7C6CF0")
            st.markdown(
                f'<div class="src" style="--c:{c}"><div class="meta">'
                f'{ICON.get(h["type"], "📄")} {html.escape(h["source"])}'
                f'<span class="loc">{html.escape(str(h["location"]))}</span></div>'
                f'<div class="txt">{html.escape(h["text"][:260])}...</div></div>',
                unsafe_allow_html=True)


def transcript_box():
    if st.session_state.transcript:
        with st.expander("📜 Last transcript"):
            st.text(st.session_state.transcript)


# ------------------------------------------------------------------ sidebar
stats = get_stats()
counts = Counter(stats["sources"].values())

with st.sidebar:
    st.markdown('<div class="side-logo"><div class="lg">🧠</div><div><b>OmniMind</b>'
                '<small>Multimodal Agentic RAG</small></div></div>', unsafe_allow_html=True)
    st.write("")
    page = st.radio("Navigate", NAV, key="nav", label_visibility="collapsed")

    dots = "".join(f'<i style="--c:{COLOR[k]}" title="{LABEL[k]}"></i>'
                   for k in COLOR for _ in range(min(counts.get(k, 0), 4)))
    st.markdown(
        f'<div class="status"><div class="row"><span><span class="live"></span>Knowledge base</span></div>'
        f'<div class="row"><span>Sources</span><b>{len(stats["sources"])}</b></div>'
        f'<div class="row"><span>Chunks</span><b>{stats["chunks"]}</b></div>'
        f'<div class="dots">{dots}</div></div>', unsafe_allow_html=True)
    st.write("")
    if st.session_state.messages:
        md = "\n\n".join(
            f"**{'You' if m['role'] == 'user' else 'OmniMind'}:** {m['content']}"
            for m in st.session_state.messages)
        st.download_button("⬇️ Export chat", md, "omnimind_chat.md", use_container_width=True)
        if st.button("🧹 Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

# ------------------------------------------------------------------ HOME
if page == NAV[0]:
    hero("● GEMINI · CHROMADB · BGE EMBEDDINGS", "Welcome to OmniMind",
         "One workspace to search your PDFs, notes, voice recordings and videos, with answers you can trace back to the source.")

    b1, b2, _ = st.columns([1.2, 1.2, 4])
    b1.button("💬 Start chatting", type="primary", on_click=goto, args=(NAV[1],), use_container_width=True)
    b2.button("➕ Add content", on_click=goto, args=(NAV[2],), use_container_width=True)

    st.write("")
    cols = st.columns(5)
    stat(cols[0], "📦", len(stats["sources"]), "Total sources", "#7C6CF0")
    stat(cols[1], "📄", counts.get("pdf", 0), "PDFs", COLOR["pdf"])
    stat(cols[2], "📝", counts.get("text", 0), "Text notes", COLOR["text"])
    stat(cols[3], "🎙️", counts.get("voice", 0), "Voice", COLOR["voice"])
    stat(cols[4], "🎬", counts.get("video", 0), "Videos", COLOR["video"])

    section("⚙️ How it works")
    s = st.columns(4)
    step(s[0], 1, "Add", "Upload a PDF, paste text, record voice or add a video.")
    step(s[1], 2, "Extract", "Text and timestamped transcripts are pulled out.")
    step(s[2], 3, "Embed", "Chunks become vectors stored in ChromaDB.")
    step(s[3], 4, "Ask", "Gemini answers from the top matches, with citations.")

    section("✨ What you can add")
    f = st.columns(4)
    feat(f[0], "📄", "PDF", "Answers cite the exact page number.", COLOR["pdf"])
    feat(f[1], "📝", "Text", "Paste notes or upload .txt and .md files.", COLOR["text"])
    feat(f[2], "🎙️", "Voice", "Record or upload audio, searchable by timestamp.", COLOR["voice"])
    feat(f[3], "🎬", "Video", "Speech and key visuals become searchable text.", COLOR["video"])

    section("📚 Knowledge base")
    left, right = st.columns([3, 2])
    with left:
        if stats["sources"]:
            for name, kind in stats["sources"].items():
                st.markdown(
                    f'<div class="src" style="--c:{COLOR.get(kind, "#7C6CF0")}"><div class="meta">'
                    f'{ICON.get(kind, "📄")} {html.escape(name)}{tbadge(kind)}</div></div>',
                    unsafe_allow_html=True)
        else:
            empty("📭", "Nothing indexed yet.<br>Open <b>Add content</b> from the menu.")
    with right:
        if stats["sources"]:
            st.bar_chart({LABEL.get(k, k): v for k, v in counts.items()}, color="#7C6CF0")
        else:
            st.caption("A chart will appear here after you add content.")

# ------------------------------------------------------------------ CHAT
elif page == NAV[1]:
    hero("● GROUNDED ANSWERS", "Ask anything",
         "Every answer comes only from your content and shows exactly where it was found.")

    if not stats["sources"]:
        empty("💬", "Your knowledge base is empty.<br>Add content first, then ask questions here.")
    elif not st.session_state.messages:
        c = st.columns(3)
        if c[0].button("📋 Summarize my content", use_container_width=True):
            st.session_state.pending = "Give me a short summary of all my content."
        if c[1].button("🔑 List the key points", use_container_width=True):
            st.session_state.pending = "List the key points from my content."
        if c[2].button("✅ Any action items?", use_container_width=True):
            st.session_state.pending = "List any action items or decisions mentioned."

    for m in st.session_state.messages:
        with st.chat_message(m["role"], avatar="🧑" if m["role"] == "user" else "🧠"):
            st.markdown(m["content"])
            if m.get("sources"):
                show_sources(m["sources"])

    typed = st.chat_input("Ask a question about your content...")
    question = typed or st.session_state.pending
    st.session_state.pending = None

    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user", avatar="🧑"):
            st.markdown(question)
        with st.chat_message("assistant", avatar="🧠"):
            with st.spinner("Searching and thinking..."):
                try:
                    answer, hits = answer_question(question)
                except Exception as e:
                    answer, hits = f"Error: {e}", []
            st.write_stream(stream_text(answer))
            if hits:
                show_sources(hits)
        st.session_state.messages.append(
            {"role": "assistant", "content": answer, "sources": hits})

# ------------------------------------------------------------------ ADD CONTENT
elif page == NAV[2]:
    hero("● PDF · TEXT · VOICE · VIDEO", "Add content",
         "Pick a type below. Everything you add becomes searchable in Chat.")
    t_pdf, t_text, t_voice, t_video = st.tabs(["📄 PDF", "📝 Text", "🎙️ Voice", "🎬 Video"])

    with t_pdf:
        st.caption("Answers will cite the exact page number.")
        pdf = st.file_uploader("Drag and drop a PDF here", type="pdf")
        if pdf and st.button("Index PDF", type="primary"):
            os.makedirs("data", exist_ok=True)
            path = os.path.join("data", pdf.name)
            with open(path, "wb") as fh:
                fh.write(pdf.getbuffer())
            with st.spinner("Reading PDF..."):
                chunks = load_pdf(path)
            finish(chunks, pdf.name)

    with t_text:
        sub1, sub2 = st.tabs(["✍️ Paste text", "📁 Upload file"])
        with sub1:
            title = st.text_input("Title", placeholder="e.g. Meeting notes")
            body = st.text_area("Content", height=240)
            if st.button("Index text", type="primary"):
                if title.strip() and body.strip():
                    finish(load_text(body, title.strip()), title.strip())
                else:
                    st.warning("Please enter a title and some text.")
        with sub2:
            txt = st.file_uploader("Choose a text file", type=["txt", "md"])
            if txt and st.button("Index file", type="primary"):
                content = txt.getvalue().decode("utf-8", errors="ignore")
                finish(load_text(content, txt.name), txt.name)

    with t_voice:
        st.caption("Answers will cite timestamps.")
        sub1, sub2 = st.tabs(["🎙️ Record", "📁 Upload"])
        with sub1:
            rec = st.audio_input("Click the mic and speak")
            if rec and st.button("Transcribe & index recording", type="primary"):
                handle_media(rec, f"recording_{datetime.now():%Y%m%d_%H%M%S}.wav", "voice")
        with sub2:
            up = st.file_uploader("Choose an audio file", type=["mp3", "wav", "m4a", "ogg", "flac"])
            if up:
                st.audio(up)
                if st.button("Transcribe & index audio", type="primary"):
                    handle_media(up, up.name, "voice")
        transcript_box()

    with t_video:
        st.caption("Tip: use short videos (1 to 5 minutes) on the free tier.")
        vid = st.file_uploader("Drag and drop a video here", type=["mp4", "mov", "webm", "mkv"])
        if vid:
            st.video(vid)
            if st.button("Transcribe & index video", type="primary"):
                handle_media(vid, vid.name, "video")
        transcript_box()

# ------------------------------------------------------------------ LIBRARY
elif page == NAV[3]:
    hero("● YOUR DATA", "Library", "Everything you have indexed. Remove anything you no longer need.")
    if not stats["sources"]:
        empty("📭", "Nothing indexed yet.<br>Open <b>Add content</b> from the menu.")
    else:
        per_source = chunk_counts()
        h = st.columns([5, 2, 1.5, 1])
        for col, t in zip(h, ["NAME", "TYPE", "CHUNKS", ""]):
            col.caption(t)
        for name, kind in stats["sources"].items():
            r = st.columns([5, 2, 1.5, 1])
            r[0].markdown(f"{ICON.get(kind, '📄')} **{name}**")
            r[1].markdown(tbadge(kind), unsafe_allow_html=True)
            r[2].markdown(f"`{per_source.get(name, 0)}`")
            if r[3].button("🗑️", key=f"del_{name}", help=f"Delete {name}"):
                collection.delete(where={"source": name})
                st.session_state.toast = f"Removed {name}"
                st.rerun()
        st.divider()
        if st.button("🗑️ Clear entire knowledge base"):
            reset_index()
            st.session_state.messages = []
            st.session_state.toast = "Knowledge base cleared"
            st.rerun()