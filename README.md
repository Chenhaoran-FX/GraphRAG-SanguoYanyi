
# 🔮 GraphRAG · 三国演义智能问答系统

> 基于**知识图谱增强检索（GraphRAG）**的《三国演义》智能问答系统，结合 Neo4j 图数据库、FAISS 向量检索与大语言模型，实现多跳推理、可视化溯源与原文引用。

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.x-red)
![Neo4j](https://img.shields.io/badge/Neo4j-5.x-brightgreen)
![LangChain](https://img.shields.io/badge/LangChain-0.2%2B-yellow)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## 📖 项目简介

传统 RAG（检索增强生成）系统仅依赖向量相似度检索原文片段，难以处理**多跳推理**（如"曹操的谋士的老师是谁"）和**关系型问题**（如"刘备的结拜兄弟都参与了哪些战役"）。

本项目在传统 RAG 基础上引入**知识图谱**，通过以下流程实现更精准的问答：

```
《三国演义》.txt
      │
      ▼
  文本分块（LangChain TextSplitter）
      │
      ├─────────────────────┐
      ▼                     ▼
 LLM 三元组抽取         FAISS 向量索引
（实体 + 类型 + 关系）   （moka-ai/m3e-base）
      │
      ▼
  Neo4j 图数据库
（实体类型 + 来源原文）
      │
      ▼
  Streamlit 问答界面
 （混合检索 + 图可视化 + 原文溯源）
```

---

## ✨ 核心功能

### 1. 🏗️ 知识图谱自动构建（`kg_builder.py`）

- **文本加载**：支持 `.txt` 格式，使用 LangChain `TextLoader` 读取
- **智能分块**：`RecursiveCharacterTextSplitter`，块大小 1500 字，重叠 150 字
- **一体化三元组抽取**：单次 LLM 调用同时输出：
  - 头实体 & 尾实体（自动规范化全名）
  - 实体类型（**人物 / 地点 / 事件 / 物品 / 组织**）
  - 实体关系
- **别名自动对齐**：内置 40+ 条三国别名映射（"孔明"→"诸葛亮"、"玄德"→"刘备"等）
- **来源原文存储**：每条关系写入时附带原文前 300 字（`source_text` 属性）
- **断线重连**：每批次写入前自动重建 Neo4j 连接，防止 LLM 处理耗时导致超时
- **调试模式**：`--max_chunks N` 参数仅处理前 N 块，快速验证流程

### 2. 🔍 混合检索引擎（`graph_retriever.py` + FAISS）

#### 图谱检索
- **实体识别**：LLM 从用户问题中抽取关键实体，自动别名对齐
- **多跳 Cypher 查询**：支持 1~3 跳图遍历（可在 UI 调节）
- **上下文返回**：每条三元组同时返回 `source_text` 和节点 `entity_type`

#### 向量检索
- **Embedding 模型**：`moka-ai/m3e-base`（中文语义向量，本地推理）
- **向量库**：FAISS（本地持久化，首次构建后秒速加载）
- **Top-K 参数**：可在 UI 动态调节（2~10）

#### 混合融合
- 两路检索结果统一传入 LLM，Prompt 中明确标注来源类型
- 三种检索模式可选：**混合检索（推荐）/ 仅向量 / 仅图谱**

### 3. 🧠 LLM 推理与回答（`main.py`）

- **模型**：通过硅基流动（SiliconFlow）API 调用，默认 `Pro/MiniMaxAI/MiniMax-M2.5`，可换为 `deepseek-ai/DeepSeek-V3` 等
- **系统提示词设计**：
  - 告知 LLM 每条三元组附有【原文依据】
  - 回答详细问题时综合原文依据进行多角度综合
  - 多跳推理问题展示推理步骤
- **优雅降级**：Neo4j 未连接时自动切换为纯向量检索，不影响基础问答

### 4. 🎨 Streamlit 可视化界面（`main.py`）

- **双栏布局**：
  - 左侧：对话区（聊天气泡式历史记录 + 输入框）
  - 右侧：知识溯源区（图谱子图 + 三元组 + 原文依据）
- **交互式知识图谱可视化**（pyvis）：
  - 节点按实体类型着色（人物🔴 地点🟢 事件🔵 物品🟡 组织🟣）
  - 支持拖拽、缩放、悬停查看详情
- **三元组 + 原文依据面板**：每条三元组展示对应原文片段（来源凭据）
- **向量检索原文面板**：展示检索到的原始文本段落及页码
- **侧边栏配置**：
  - API Key 输入
  - Neo4j 连接配置（URL/用户名/密码）
  - 检索模式切换
  - 向量 Top-K 调节（2~10）
  - 图谱多跳深度调节（1~3）
  - 一键清空对话

---

## 🗂️ 项目结构

```
GraphRAG/
├── 《三国演义》.txt       # 原著文本（TXT 格式）
├── kg_builder.py          # 知识图谱构建脚本（一次性运行）
├── graph_retriever.py     # 图谱检索模块
├── main.py                # Streamlit 主界面
├── requirements.txt       # Python 依赖
├── run.bat                # 一键启动脚本（Windows）
├── faiss_index_sghy/      # FAISS 向量库（自动生成）
└── README.md
```

---

## 🚀 快速开始

### 前置条件

| 工具 | 版本 | 说明 |
|------|------|------|
| Python | 3.10+ | 推荐 3.11 |
| Neo4j Desktop | 2.x | 本地图数据库 |
| 硅基流动账号 | — | 获取 API Key |

### 第一步：安装依赖

```bash
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate    # Linux/Mac

pip install -r requirements.txt
```

### 第二步：启动 Neo4j

1. 打开 **Neo4j Desktop**
2. 创建或选择一个本地实例，点击 **▶ Start** 启动
3. 确认实例状态为 `● RUNNING`，默认端口 `7687`

### 第三步：构建知识图谱（一次性）

```bash
# 调试模式（推荐先跑30块验证）
venv\Scripts\python.exe kg_builder.py \
  --api_key sk-你的Key \
  --neo4j_url bolt://127.0.0.1:7687 \
  --neo4j_password 你的Neo4j密码 \
  --max_chunks 30 \
  --clear

# 完整构建（全书，约需 1~2 小时）
venv\Scripts\python.exe kg_builder.py \
  --api_key sk-你的Key \
  --neo4j_url bolt://127.0.0.1:7687 \
  --neo4j_password 你的Neo4j密码 \
  --clear
```

构建完成后输出示例：
```
✅ 知识图谱构建完成！
   总三元组写入：1842
   图谱节点数：634
   图谱关系数：1756
```

### 第四步：启动问答界面

```bash
# 方式一：直接运行
venv\Scripts\streamlit.exe run main.py

# 方式二：双击 run.bat（Windows）
```

浏览器打开 **http://localhost:8501**，在左侧栏输入 API Key 并连接 Neo4j 即可开始使用。

---

## ⚙️ 参数说明

### `kg_builder.py` 参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--api_key` | 必填 | 硅基流动 API Key（`sk-...`）|
| `--neo4j_url` | `bolt://localhost:7687` | Neo4j 连接地址 |
| `--neo4j_user` | `neo4j` | Neo4j 用户名 |
| `--neo4j_password` | 必填 | Neo4j 密码 |
| `--txt_path` | `《三国演义》.txt` | 输入文本路径 |
| `--max_chunks` | 无限制 | 仅处理前 N 块（调试用）|
| `--clear` | `False` | 构建前清空现有图谱 |
| `--sleep` | `0.5` | 每次 API 调用间隔（秒）|

---

## 🔄 切换其他书籍/语料

1. 将 TXT 文件放入项目目录
2. 修改 `kg_builder.py` 中的 `ALIAS_MAP` 和 `EXTRACTION_PROMPT`
3. 修改 `graph_retriever.py` 中的 `PERSON_KEYWORDS`、`PLACE_KEYWORDS` 和实体抽取 Prompt
4. 修改 `main.py` 中的 `TXT_PATH`、系统提示词和标题
5. 重新运行 `kg_builder.py --clear`

---

## 💡 问答示例

以下是系统擅长回答的问题类型：

### 示例 1：人物关系查询

**问**：刘备和诸葛亮是什么关系？

**系统推理**：
- 图谱检索：`(刘备) -[三顾茅庐请出]-> (诸葛亮)`，`(诸葛亮) -[效忠于]-> (刘备)`
- 原文依据："…玄德恳求再三，诸葛亮方才出山…"

**答**：刘备与诸葛亮是君臣关系。刘备三顾茅庐，诚心求贤，终于请出隐居隆中的诸葛亮出山辅佐，此后诸葛亮成为蜀汉首席谋士与丞相，两人关系亲密如鱼水。

---

### 示例 2：事件经过询问

**问**：赤壁之战是怎么发生的？

**系统推理**（多跳）：
- `(曹操) -[南征]-> (赤壁)`
- `(周瑜) -[联合]-> (诸葛亮)` → `(诸葛亮) -[借东风]-> (赤壁之战)`
- `(黄盖) -[苦肉计]-> (赤壁之战)`

**答**：建安十三年，曹操统一北方后率大军南下，意图吞并江东。孙权与刘备联合，以周瑜为都督迎战。诸葛亮借东风，黄盖施苦肉计诈降，火烧曹操战船，曹军大败，此役奠定三国鼎立格局。

---

### 示例 3：属地/归属关系

**问**：荆州归谁管辖？经历了哪些争夺？

**答（基于图谱多跳）**：荆州先属刘表，赤壁后刘备借荆州，后吕蒙白衣渡江袭取荆州，关羽败走麦城被杀。荆州最终归东吴所有。

---

### 示例 4：多跳推理

**问**：曹操手下的谋士有哪些？他们各自有什么贡献？

**图谱路径**：`(曹操) -[麾下谋士]-> {郭嘉, 荀彧, 荀攸, 程昱, 贾诩}`

**答**：曹操麾下谋士众多：郭嘉"鬼才"善出奇谋，助曹操定北方；荀彧"王佐之才"主掌后方；荀攸善用兵法；程昱刚毅果决；贾诩计深如海，官渡之战等关键战役均有重要谋划。

---

### 示例 5：人物性格分析

**问**：张飞是一个什么样的人？

**答（结合图谱 + 原文）**：张飞字翼德，性格豪爽暴烈，忠勇过人。他长坂坡只身一喝退曹军，义释严颜显其侠义，但因性格急躁酗酒鞭打士卒，最终被部将范疆、张达所害。《三国演义》以"猛张飞"著称其勇，但也借其结局警示粗暴之弊。

---

## 🛠️ 技术栈

| 组件 | 技术 |
|------|------|
| 大语言模型 | SiliconFlow API（MiniMax-M2.5 / DeepSeek-V3） |
| 图数据库 | Neo4j 5.x（本地部署）|
| 向量检索 | FAISS + moka-ai/m3e-base |
| LLM 框架 | LangChain 0.2+ |
| 前端界面 | Streamlit 1.x |
| 图可视化 | pyvis |
| 文档加载 | LangChain TextLoader |

---

## 📝 注意事项

- **API 费用**：完整构建全书图谱约需调用 LLM 220+ 次，请确保账户余额充足
- **首次启动慢**：首次运行 Streamlit 会下载 `moka-ai/m3e-base` Embedding 模型（约 400MB），需耐心等待
- **Neo4j 需保持运行**：问答期间 Neo4j 实例须处于 RUNNING 状态
- **503 错误**：SiliconFlow 服务繁忙时会返回 503，稍等重试即可；或在 `kg_builder.py` 中换用更稳定的 `deepseek-ai/DeepSeek-V3`

---

## 📄 License

MIT License © 2026

# GraphRAG-SanguoYanyi
A GraphRAG system for Romance of the Three Kingdoms — combines Neo4j knowledge graph, FAISS vector search, and LLM (via SiliconFlow API) to enable multi-hop reasoning and evidence-grounded Q&amp;A with interactive graph visualization. Built with LangChain + Streamlit.

