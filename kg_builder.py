"""
kg_builder.py — 知识图谱构建脚本（一次性运行）
从《三国演义》TXT 抽取实体关系三元组并写入 Neo4j 图数据库。

使用方法：
    python kg_builder.py \
        --api_key  sk-xxxx \
        --neo4j_url  bolt://localhost:7687 \
        --neo4j_user neo4j \
        --neo4j_password your_password \
        [--max_chunks 50]   # 调试时先用少量块

优化说明：
- 抽取 Prompt 中同步输出 head_type / tail_type（实体分类），零额外 LLM 调用
- 每条关系写入时附带 source_text（来源原文前300字），用于回答时引用
"""

import os
import re
import json
import time
import argparse
import logging
from pathlib import Path

from tqdm import tqdm
from neo4j import GraphDatabase
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# 实体别名对齐字典（三国演义常见别名/字号）
# ──────────────────────────────────────────────
ALIAS_MAP: dict[str, str] = {
    # 蜀汉
    "玄德":   "刘备",
    "刘玄德": "刘备",
    "子龙":   "赵云",
    "翼德":   "张飞",
    "云长":   "关羽",
    "关公":   "关羽",
    "关二爷": "关羽",
    "孔明":   "诸葛亮",
    "卧龙":   "诸葛亮",
    "诸葛先生": "诸葛亮",
    "士元":   "庞统",
    "凤雏":   "庞统",
    "元直":   "徐庶",
    "孝直":   "法正",
    "汉升":   "黄忠",
    "孟起":   "马超",
    "文长":   "魏延",
    "伯约":   "姜维",
    "阿斗":   "刘禅",
    # 曹魏
    "孟德":   "曹操",
    "丞相":   "曹操",
    "子桓":   "曹丕",
    "子建":   "曹植",
    "仲达":   "司马懿",
    "子元":   "司马师",
    "子上":   "司马昭",
    "文远":   "张辽",
    "妙才":   "夏侯渊",
    "元让":   "夏侯惇",
    "子孝":   "曹仁",
    "文谦":   "乐进",
    "子廉":   "曹洪",
    # 东吴
    "仲谋":   "孙权",
    "伯符":   "孙策",
    "公瑾":   "周瑜",
    "子敬":   "鲁肃",
    "子明":   "吕蒙",
    "伯言":   "陆逊",
    "义封":   "甘宁",
    # 其他
    "奉先":   "吕布",
    "本初":   "袁绍",
    "公路":   "袁术",
    "景升":   "刘表",
    "季玉":   "刘璋",
    "文优":   "李儒",
    "奉孝":   "郭嘉",
    "仲德":   "程昱",
    "文若":   "荀彧",
    "公达":   "荀攸",
}

# ──────────────────────────────────────────────
# 优化A：同一 Prompt 同步输出实体类型，零额外 LLM 调用
# ──────────────────────────────────────────────
EXTRACTION_PROMPT = """请从下面的《三国演义》文本片段中，抽取实体关系三元组，并对每个实体进行分类。

要求：
1. 只输出JSON数组，每个元素格式如下：
   [{{"head": "实体名", "head_type": "类型", "relation": "关系", "tail": "实体名", "tail_type": "类型"}}]
2. head_type 和 tail_type 只能从以下选择：人物 / 地点 / 事件 / 物品 / 组织
3. 实体尽量使用全名（如"刘备"而非"玄德"，"诸葛亮"而非"孔明"）
4. 关系使用简洁的动词短语（如"是...的主公"、"居住在"、"参与"、"效忠于"等）
5. 每段文本抽取5到20个三元组，优先抽取人物关系、征战事件、地点归属
6. 不要输出任何解释，只输出JSON数组
7. 没有可抽取的内容就输出 []

文本：
{text}

JSON数组："""


def align_entity(name: str) -> str:
    """别名对齐：将别名/字号统一映射到规范名。"""
    return ALIAS_MAP.get(name.strip(), name.strip())


def extract_triples_from_chunk(chunk_text: str, llm: ChatOpenAI) -> list[dict]:
    """调用LLM抽取三元组（含实体类型），同时附带来源原文片段。"""
    prompt = EXTRACTION_PROMPT.format(text=chunk_text[:2000])
    # 优化B：保留前300字作为来源凭据，存入 Neo4j 关系的 source_text 字段
    source_snippet = chunk_text[:300].strip()
    try:
        response = llm.invoke(prompt)
        content  = response.content.strip()
        json_match = re.search(r'\[.*\]', content, re.DOTALL)
        if json_match:
            triples = json.loads(json_match.group())
            aligned = []
            for t in triples:
                if isinstance(t, dict) and "head" in t and "relation" in t and "tail" in t:
                    aligned.append({
                        "head":      align_entity(str(t["head"])),
                        "head_type": str(t.get("head_type", "人物")).strip(),
                        "relation":  str(t["relation"]).strip(),
                        "tail":      align_entity(str(t["tail"])),
                        "tail_type": str(t.get("tail_type", "人物")).strip(),
                        "source":    source_snippet,
                    })
            return aligned
    except (json.JSONDecodeError, AttributeError) as e:
        logger.warning(f"解析三元组失败: {e}")
    return []


class Neo4jWriter:
    def __init__(self, url: str, user: str, password: str):
        self._url      = url
        self._user     = user
        self._password = password
        self.driver    = None
        self._reconnect()

    def _reconnect(self):
        """（重新）创建 driver，每次写入前调用以避免连接池超时。"""
        try:
            if self.driver:
                self.driver.close()
        except Exception:
            pass
        self.driver = GraphDatabase.driver(
            self._url,
            auth=(self._user, self._password),
            connection_timeout=30,
            max_connection_lifetime=600,
            max_connection_pool_size=5,
        )
        with self.driver.session() as s:
            s.run("RETURN 1")
        logger.info("Neo4j 连接成功")

    def close(self):
        if self.driver:
            self.driver.close()

    def create_indexes(self):
        with self.driver.session() as session:
            session.run("CREATE INDEX entity_name IF NOT EXISTS FOR (n:Entity) ON (n.name)")
        logger.info("节点索引已创建/确认")

    def clear_graph(self):
        with self.driver.session() as session:
            session.run("MATCH (n) DETACH DELETE n")
        logger.info("图谱已清空")

    def write_triples(self, triples: list[dict]):
        """批量写入三元组（含实体类型 + 来源原文）。"""
        if not triples:
            return
        try:
            self._reconnect()
        except Exception as e:
            logger.error(f"Neo4j 重连失败，跳过本批次: {e}")
            return

        with self.driver.session() as session:
            for triple in triples:
                head      = triple["head"]
                rel       = triple["relation"]
                tail      = triple["tail"]
                head_type = triple.get("head_type", "人物")
                tail_type = triple.get("tail_type", "人物")
                source    = triple.get("source", "")[:300]
                if not head or not tail or not rel:
                    continue
                rel_type = re.sub(r'[^\w\u4e00-\u9fff]', '_', rel)
                if not rel_type:
                    rel_type = "关联"
                cypher = f"""
                    MERGE (h:Entity {{name: $head}})
                    ON CREATE SET h.entity_type = $head_type
                    ON MATCH SET  h.entity_type = CASE WHEN h.entity_type IS NULL
                                                       THEN $head_type ELSE h.entity_type END
                    MERGE (t:Entity {{name: $tail}})
                    ON CREATE SET t.entity_type = $tail_type
                    ON MATCH SET  t.entity_type = CASE WHEN t.entity_type IS NULL
                                                       THEN $tail_type ELSE t.entity_type END
                    MERGE (h)-[r:`{rel_type}` {{name: $rel}}]->(t)
                    ON CREATE SET r.source_text = $source
                """
                try:
                    session.run(cypher,
                                head=head, tail=tail, rel=rel,
                                head_type=head_type, tail_type=tail_type,
                                source=source)
                except Exception as e:
                    logger.warning(f"写入三元组失败 {triple}: {e}")

    def get_stats(self) -> dict:
        try:
            self._reconnect()
            with self.driver.session() as session:
                nodes = session.run("MATCH (n:Entity) RETURN count(n) AS cnt").single()["cnt"]
                rels  = session.run("MATCH ()-[r]->() RETURN count(r) AS cnt").single()["cnt"]
            return {"nodes": nodes, "relationships": rels}
        except Exception as e:
            logger.warning(f"获取统计失败: {e}")
            return {"nodes": 0, "relationships": 0}


def build_text_chunks(txt_path: str) -> list:
    """加载TXT并分块，返回文本块列表。"""
    loader   = TextLoader(txt_path, encoding="utf-8")
    docs     = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1500,
        chunk_overlap=150,
        separators=["\n\n", "\n", "。", "！", "？", "；", " ", ""],
    )
    splits = splitter.split_documents(docs)
    logger.info(f"共分割为 {len(splits)} 个文本块")
    return splits


def main():
    parser = argparse.ArgumentParser(description="GraphRAG 知识图谱构建工具（三国演义）")
    parser.add_argument("--api_key",        required=True,  help="硅基流动 API Key (sk-...)")
    parser.add_argument("--neo4j_url",      default="bolt://localhost:7687")
    parser.add_argument("--neo4j_user",     default="neo4j")
    parser.add_argument("--neo4j_password", required=True,  help="Neo4j 密码")
    parser.add_argument("--txt_path",       default="《三国演义》.txt")
    parser.add_argument("--max_chunks",     type=int, default=None, help="最多处理块数（调试用）")
    parser.add_argument("--clear",          action="store_true", help="构建前清空现有图谱")
    parser.add_argument("--sleep",          type=float, default=0.5, help="每次API调用间隔(秒)")
    args = parser.parse_args()

    if not Path(args.txt_path).exists():
        logger.error(f"未找到 {args.txt_path}，请确认文件在当前目录下")
        return

    llm = ChatOpenAI(
        model="Pro/MiniMaxAI/MiniMax-M2.5",
        api_key=args.api_key,
        base_url="https://api.siliconflow.cn/v1",
        max_tokens=2048,
        temperature=0.0,
    )

    writer = Neo4jWriter(args.neo4j_url, args.neo4j_user, args.neo4j_password)
    writer.create_indexes()
    if args.clear:
        writer.clear_graph()

    logger.info(f"正在加载 {args.txt_path} ...")
    splits = build_text_chunks(args.txt_path)

    if args.max_chunks:
        splits = splits[:args.max_chunks]
        logger.info(f"调试模式：仅处理前 {args.max_chunks} 个块")

    total_triples = 0
    for i, doc in enumerate(tqdm(splits, desc="抽取三元组")):
        triples = extract_triples_from_chunk(doc.page_content, llm)
        if triples:
            writer.write_triples(triples)
            total_triples += len(triples)
            logger.debug(f"[块{i+1}] 抽取 {len(triples)} 个三元组")
        time.sleep(args.sleep)

    stats = writer.get_stats()
    writer.close()
    logger.info(f"✅ 知识图谱构建完成！")
    logger.info(f"   总三元组写入：{total_triples}")
    logger.info(f"   图谱节点数：{stats['nodes']}")
    logger.info(f"   图谱关系数：{stats['relationships']}")


if __name__ == "__main__":
    main()
