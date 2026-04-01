"""
main.py — GraphRAG 增强型问答系统主界面
《红楼梦》知识图谱 + FAISS 向量检索 + DeepSeek 大模型
"""

import os
import json
import logging
import tempfile
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

try:
    from pyvis.network import Network
    PYVIS_AVAILABLE = True
except ImportError:
    PYVIS_AVAILABLE = False

try:
    from graph_retriever import GraphRetriever, SubGraph
    GRAPH_MODULE_AVAILABLE = True
except ImportError:
    GRAPH_MODULE_AVAILABLE = False

# ──────────────────────────────────────────────
# 页面配置
# ──────────────────────────────────────────────
st.set_page_config(
    page_title="GraphRAG · 红楼梦智能问答",
    page_icon="🔮",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────
# 自定义 CSS
# ──────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Serif+SC:wght@400;700&family=Inter:wght@400;500;600&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', 'Noto Serif SC', sans-serif;
}

/* 渐变背景标题 */
.main-title {
    background: linear-gradient(135deg, #c0392b 0%, #8e44ad 50%, #2c3e50 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    font-size: 2.4rem;
    font-weight: 700;
    text-align: center;
    margin-bottom: 0.2rem;
}
.sub-title {
    text-align: center;
    color: #888;
    font-size: 0.9rem;
    margin-bottom: 1.5rem;
}

/* 聊天气泡 */
.chat-user {
    background: linear-gradient(135deg, #667eea, #764ba2);
    color: white;
    padding: 0.75rem 1rem;
    border-radius: 18px 18px 4px 18px;
    margin: 0.5rem 0;
    max-width: 80%;
    margin-left: auto;
    box-shadow: 0 2px 8px rgba(102,126,234,0.3);
}
.chat-assistant {
    background: linear-gradient(135deg, #f5f7fa, #c3cfe2);
    color: #2c3e50;
    padding: 0.75rem 1rem;
    border-radius: 18px 18px 18px 4px;
    margin: 0.5rem 0;
    max-width: 85%;
    box-shadow: 0 2px 8px rgba(0,0,0,0.08);
}

/* 状态标签 */
.badge-on  { background:#27ae60; color:white; padding:2px 10px; border-radius:12px; font-size:0.75rem; }
.badge-off { background:#e74c3c; color:white; padding:2px 10px; border-radius:12px; font-size:0.75rem; }
.badge-deg { background:#f39c12; color:white; padding:2px 10px; border-radius:12px; font-size:0.75rem; }

/* 分隔线 */
.hr-fancy { border: none; height: 1px; background: linear-gradient(to right, transparent, #ccc, transparent); margin: 1rem 0; }

/* 图谱面板 */
.graph-panel {
    border: 1px solid #e0e0e0;
    border-radius: 12px;
    overflow: hidden;
    box-shadow: 0 4px 20px rgba(0,0,0,0.08);
}
</style>
""", unsafe_allow_html=True)

# ──────────────────────────────────────────────
# 路径常量
# ──────────────────────────────────────────────
FAISS_INDEX_PATH = "./faiss_index_sghy"
TXT_PATH         = "《三国演义》.txt"

# ──────────────────────────────────────────────
# 系统提示词（GraphRAG核心Prompt）
# ──────────────────────────────────────────────
GRAPHRAG_SYSTEM_PROMPT = """你是一位精通《三国演义》的智能历史助手，擅长逻辑推理与多跳问答。

你将收到两类参考信息：
1. 【知识图谱三元组+原文依据】：结构化实体关系，每条三元组下方附有【原文依据】指明出处
2. 【向量检索原文片段】：来自《红楼梦》的相关段落

回答规则：
- 优先利用知识图谱进行推理（尤其是多跳问题），再用原文片段补充细节
- 回答详细问题时，要结合三元组对应的《三国演义》原文依据进行综合回答
- 如两者均无法回答，明确说明"根据已有信息，无法确定……"，不要编造
- 回答要准确、有条理，可适当引用原文
- 对于多跳推理（如"A的B的C是谁"），请展示推理步骤

【知识图谱三元组+原文依据】
{graph_triples}

【向量检索原文片段】
{vector_context}
"""

# ──────────────────────────────────────────────
# 缓存资源初始化
# ──────────────────────────────────────────────

@st.cache_resource(show_spinner="⏳ 加载向量 Embedding 模型（首次需下载，约1分钟）...")
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="moka-ai/m3e-base")


@st.cache_resource(show_spinner="⏳ 构建 FAISS 向量库（首次需几分钟）...")
def get_vector_store():
    embeddings = get_embeddings()
    if os.path.exists(FAISS_INDEX_PATH):
        return FAISS.load_local(
            FAISS_INDEX_PATH, embeddings, allow_dangerous_deserialization=True
        )
    if not os.path.exists(TXT_PATH):
        return None
    loader   = TextLoader(TXT_PATH, encoding="utf-8")
    docs     = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=100,
        separators=["\n\n", "\n", "。", "！", "？", " ", ""],
    )
    splits = splitter.split_documents(docs)
    vs     = FAISS.from_documents(splits, embeddings)
    vs.save_local(FAISS_INDEX_PATH)
    return vs


def try_connect_neo4j(url, user, password):
    """尝试连接 Neo4j，返回 GraphRetriever 或 None。"""
    if not GRAPH_MODULE_AVAILABLE:
        return None
    try:
        retriever = GraphRetriever(url, user, password)
        if retriever.is_connected:
            return retriever
    except Exception:
        pass
    return None

# ──────────────────────────────────────────────
# 知识图谱可视化
# ──────────────────────────────────────────────

def render_subgraph(subgraph: "SubGraph", height: int = 420) -> str:
    """用 pyvis 渲染子图，返回 HTML 字符串。"""
    if not PYVIS_AVAILABLE or subgraph.is_empty():
        return ""
    net = Network(height=f"{height}px", width="100%", bgcolor="#1a1a2e", font_color="#eee")
    net.set_options(json.dumps({
        "nodes": {
            "shape": "dot",
            "size": 22,
            "font": {"size": 13, "color": "#ffffff"},
            "borderWidth": 2,
        },
        "edges": {
            "color": {"color": "#7f8c8d"},
            "font": {"size": 11, "color": "#bdc3c7", "strokeWidth": 0},
            "smooth": {"type": "curvedCW", "roundness": 0.2},
            "arrows": {"to": {"enabled": True, "scaleFactor": 0.6}},
        },
        "physics": {
            "enabled": True,
            "barnesHut": {"gravitationalConstant": -3000, "centralGravity": 0.3},
        },
        "interaction": {"hover": True, "tooltipDelay": 100},
    }))
    for node in subgraph.nodes:
        net.add_node(node["id"], label=node["label"], color=node["color"], title=node["label"])
    for edge in subgraph.edges:
        net.add_edge(edge["from"], edge["to"], title=edge["label"], label=edge["label"])
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".html", mode="w", encoding="utf-8") as f:
            net.save_graph(f.name)
            f.seek(0)
        with open(f.name, "r", encoding="utf-8") as fh:
            return fh.read()
    except Exception as e:
        return f"<p>图谱渲染失败: {e}</p>"

# ──────────────────────────────────────────────
# 侧边栏 UI
# ──────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 🔮 GraphRAG 配置")
    st.markdown("<hr class='hr-fancy'>", unsafe_allow_html=True)

    # API Key
    api_key = st.text_input(
        "硅基流动 API Key",
        type="password",
        placeholder="sk-...",
        help="前往 https://cloud.siliconflow.cn 获取",
    )

    st.markdown("### 🗄️ Neo4j 图数据库")
    neo4j_url  = st.text_input("Neo4j URL",      value="bolt://localhost:7687")
    neo4j_user = st.text_input("用户名",          value="neo4j")
    neo4j_pass = st.text_input("密码",            type="password", placeholder="neo4j密码")

    connect_btn = st.button("🔌 连接 Neo4j", use_container_width=True)

    if connect_btn or "graph_retriever" not in st.session_state:
        if neo4j_url and neo4j_user and neo4j_pass:
            gr = try_connect_neo4j(neo4j_url, neo4j_user, neo4j_pass)
            st.session_state["graph_retriever"] = gr
        else:
            st.session_state["graph_retriever"] = None

    gr = st.session_state.get("graph_retriever")
    if gr and gr.is_connected:
        entity_cnt = gr.get_entity_count()
        rel_cnt    = gr.get_relation_count()
        st.markdown(f"<span class='badge-on'>● 已连接</span>　节点: **{entity_cnt}**　关系: **{rel_cnt}**",
                    unsafe_allow_html=True)
    else:
        st.markdown("<span class='badge-off'>● 未连接</span>　降级为纯向量检索",
                    unsafe_allow_html=True)

    st.markdown("<hr class='hr-fancy'>", unsafe_allow_html=True)
    st.markdown("### ⚙️ 检索参数")
    retrieval_mode = st.selectbox(
        "检索模式",
        ["混合检索（推荐）", "仅向量检索", "仅图谱检索"],
        disabled=(gr is None or not gr.is_connected),
    )
    top_k = st.slider("向量检索 Top-K", 2, 10, 5)
    hop   = st.slider("图谱多跳深度",   1, 3, 2)

    st.markdown("<hr class='hr-fancy'>", unsafe_allow_html=True)
    st.markdown("""
**📖 使用说明**
1. 输入 API Key
2. （可选）填写 Neo4j 信息并连接
3. 首次使用会自动构建 FAISS 索引
4. 提问后在答案下方查看引用来源与知识子图

**🛠️ 构建知识图谱**
```bash
python kg_builder.py \\
  --api_key sk-xxx \\
  --neo4j_password 密码 \\
  --max_chunks 50
```
""")
    if st.button("🗑️ 清空对话", use_container_width=True):
        st.session_state["messages"] = []
        st.rerun()

# ──────────────────────────────────────────────
# 主界面标题
# ──────────────────────────────────────────────
col_l, col_m, col_r = st.columns([1, 3, 1])
with col_m:
    st.markdown('<h1 class="main-title">🔮 GraphRAG · 三国演义智能问答</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-title">知识图谱增强检索 · 多跳推理 · 可视化溯源</p>', unsafe_allow_html=True)

# ──────────────────────────────────────────────
# Gate: 需要 API Key
# ──────────────────────────────────────────────
if not api_key:
    st.info("👈 请在左侧栏输入硅基流动 API Key 即可开始使用。")
    with st.expander("💡 示例问题（连接 Neo4j 后体验最佳）"):
        st.markdown("""
- 刘备和诸葛亮是什么关系？
- 赤壁之战是谁发动的？结果如何？
- 关羽的主公是谁？他镇守哪里？
- 张飞的性格特点是什么？
- 曹操手下的谋士有哪些？（多跳推理示例）
""")
    st.stop()

# ──────────────────────────────────────────────
# 初始化 LLM 和向量库
# ──────────────────────────────────────────────
try:
    llm = ChatOpenAI(
        model="Pro/MiniMaxAI/MiniMax-M2.5",
        api_key=api_key,
        base_url="https://api.siliconflow.cn/v1",
        max_tokens=1500,
        temperature=0.1,
    )
    vs = get_vector_store()
    if vs is None:
        st.error(f"❌ 未找到 {PDF_PATH}，请将 PDF 放在项目目录下。")
        st.stop()
    retriever = vs.as_retriever(search_kwargs={"k": top_k})
except Exception as e:
    st.error(f"❌ 初始化失败: {e}")
    st.stop()

# ──────────────────────────────────────────────
# 对话历史
# ──────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state["messages"] = []

chat_col, info_col = st.columns([3, 2])

with chat_col:
    st.markdown("### 💬 对话")
    # 渲染历史消息
    for msg in st.session_state["messages"]:
        role    = msg["role"]
        content = msg["content"]
        if role == "user":
            with st.chat_message("user", avatar="👤"):
                st.markdown(content)
        else:
            with st.chat_message("assistant", avatar="🔮"):
                st.markdown(content)

    # 用户输入
    user_input = st.chat_input("提问关于《三国演义》的问题，如：刘备与诸葛亮的关系？")

with info_col:
    st.markdown("### 🔍 知识溯源")
    source_placeholder = st.empty()

# ──────────────────────────────────────────────
# 问答推理 Pipeline
# ──────────────────────────────────────────────
if user_input:
    # 保存用户消息
    st.session_state["messages"].append({"role": "user", "content": user_input})

    with chat_col:
        with st.chat_message("user", avatar="👤"):
            st.markdown(user_input)

        with st.chat_message("assistant", avatar="🔮"):
            with st.spinner("🧠 正在检索与推理..."):
                try:
                    # 1. 向量检索
                    use_vector = retrieval_mode != "仅图谱检索"
                    use_graph  = retrieval_mode != "仅向量检索"

                    vector_docs  = retriever.invoke(user_input) if use_vector else []
                    vector_ctx   = "\n\n".join(d.page_content for d in vector_docs) if vector_docs else "（未启用向量检索）"

                    # 2. 图谱检索
                    gr          = st.session_state.get("graph_retriever")
                    subgraph    = SubGraph() if not GRAPH_MODULE_AVAILABLE else SubGraph()
                    entities    = []

                    if use_graph and gr and gr.is_connected:
                        with st.spinner("🔗 正在查询知识图谱..."):
                            entities = gr.extract_entities(user_input, llm)
                            subgraph = gr.query_subgraph(entities, hops=hop)
                    
                    graph_ctx = subgraph.to_text_with_sources() if not subgraph.is_empty() else "（未找到相关图谱信息或图谱未连接）"

                    # 3. 构建 Prompt 并生成答案
                    prompt = ChatPromptTemplate.from_messages([
                        ("system", GRAPHRAG_SYSTEM_PROMPT),
                        ("human", "{question}"),
                    ])
                    chain  = prompt | llm | StrOutputParser()
                    answer = chain.invoke({
                        "graph_triples":  graph_ctx,
                        "vector_context": vector_ctx,
                        "question":       user_input,
                    })

                    st.markdown(answer)
                    st.session_state["messages"].append({"role": "assistant", "content": answer})

                    # 4. 溯源展示（右侧面板）
                    with source_placeholder.container():
                        # 图谱可视化
                        if not subgraph.is_empty() and PYVIS_AVAILABLE:
                            st.markdown("**🕸️ 知识图谱子图**")
                            st.caption(f"实体: {', '.join(entities)} · 节点: {len(subgraph.nodes)} · 关系: {len(subgraph.edges)}")
                            html_str = render_subgraph(subgraph, height=380)
                            if html_str:
                                st.markdown('<div class="graph-panel">', unsafe_allow_html=True)
                                components.html(html_str, height=385, scrolling=False)
                                st.markdown('</div>', unsafe_allow_html=True)

                            # 三元组列表 + 来源原文
                            st.markdown("**📋 引用三元组＋原文依据**")
                            with st.expander(f"展开查看 {len(subgraph.triples)} 条三元组", expanded=False):
                                for t in subgraph.triples[:30]:
                                    st.markdown(
                                        f"<span style='color:#c0392b'>**{t.head}**</span> "
                                        f"<span style='color:#7f8c8d'>─[{t.relation}]→</span> "
                                        f"<span style='color:#2980b9'>**{t.tail}**</span>",
                                        unsafe_allow_html=True
                                    )
                                    if t.source_text:
                                        st.caption(f"📝《红楼梦》覟路: {t.source_text[:120]}…")
                                    st.markdown("<hr style='margin:4px 0;border-color:#333'>", unsafe_allow_html=True)
                            # 去重后的原文块
                            unique_srcs = subgraph.unique_sources()
                            if unique_srcs:
                                st.markdown("**📚 图谱关联原文**")
                                with st.expander(f"展开查看 {len(unique_srcs)} 个原文片段", expanded=False):
                                    for i, src in enumerate(unique_srcs[:5]):
                                        st.markdown(f"**片段 {i+1}**")
                                        st.caption(src[:300] + ("…" if len(src) > 300 else ""))
                                        st.markdown("---")
                        elif not subgraph.is_empty():
                            st.markdown("**📋 图谱三元组**")
                            st.text(subgraph.to_text())

                        # 向量检索原文
                        if vector_docs:
                            st.markdown("**📚 向量检索原文**")
                            with st.expander(f"展开查看 {len(vector_docs)} 个文本片段", expanded=False):
                                for i, doc in enumerate(vector_docs):
                                    page = doc.metadata.get("page", "?")
                                    st.markdown(f"**片段 {i+1}**（第 {page} 页）")
                                    st.caption(doc.page_content[:400] + ("..." if len(doc.page_content) > 400 else ""))
                                    st.markdown("---")

                        # 模式标签
                        mode_labels = []
                        if use_vector and vector_docs:
                            mode_labels.append(f"向量 Top-{len(vector_docs)}")
                        if use_graph and not subgraph.is_empty():
                            mode_labels.append(f"图谱 {hop}跳")
                        if mode_labels:
                            st.markdown(f"<span class='badge-on'>✓ {' + '.join(mode_labels)}</span>",
                                        unsafe_allow_html=True)

                except Exception as e:
                    err = str(e)
                    if "balance" in err or "30001" in err:
                        msg = "❌ 账户余额不足，请前往硅基流动控制台充值。"
                    elif "401" in err or "Authentication" in err:
                        msg = "❌ API Key 无效，请重新输入。"
                    elif "429" in err:
                        msg = "❌ 请求太频繁，请稍等后重试。"
                    else:
                        msg = f"❌ 出错：{err}"
                    st.error(msg)
                    st.session_state["messages"].append({"role": "assistant", "content": msg})

# 若无对话，在右侧展示欢迎信息
if not st.session_state["messages"]:
    with source_placeholder.container():
        st.markdown("""
<div style="text-align:center; padding: 2rem; color: #888;">
    <div style="font-size:3rem">🕸️</div>
    <p>提问后，这里将展示</p>
    <p><b>知识图谱子图</b> 与 <b>原文引用</b></p>
    <p style="font-size:0.8rem">让您看到模型如何「思考」</p>
</div>
""", unsafe_allow_html=True)
