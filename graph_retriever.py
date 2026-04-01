"""
graph_retriever.py — 知识图谱检索模块（三国演义版）
封装 Neo4j 连接与图谱查询逻辑，供 main.py 调用。
"""

import re
import json
import logging
from dataclasses import dataclass, field
from typing import Optional

from neo4j import GraphDatabase
from langchain_openai import ChatOpenAI

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────
# 数据结构
# ──────────────────────────────────────────────

@dataclass
class Triple:
    head: str
    relation: str
    tail: str
    source_text: str = ""

    def __str__(self):
        return f"({self.head}) -[{self.relation}]-> ({self.tail})"


@dataclass
class SubGraph:
    """用于可视化和上下文传递的子图数据。"""
    nodes: list[dict] = field(default_factory=list)
    edges: list[dict] = field(default_factory=list)
    triples: list[Triple] = field(default_factory=list)

    def to_text(self) -> str:
        if not self.triples:
            return "（未找到相关知识图谱信息）"
        return "\n".join(str(t) for t in self.triples)

    def to_text_with_sources(self) -> str:
        """三元组 + 对应来源原文，供回答详细问题时使用。"""
        if not self.triples:
            return "（未找到相关知识图谱信息）"
        parts = []
        seen_sources: set[str] = set()
        for t in self.triples:
            parts.append(str(t))
            if t.source_text and t.source_text not in seen_sources:
                seen_sources.add(t.source_text)
                parts.append(f"  【原文依据】{t.source_text[:150]}…")
        return "\n".join(parts)

    def unique_sources(self) -> list[str]:
        """返回去重后的来源原文列表，供 UI 展示。"""
        seen, result = set(), []
        for t in self.triples:
            if t.source_text and t.source_text not in seen:
                seen.add(t.source_text)
                result.append(t.source_text)
        return result

    def is_empty(self) -> bool:
        return len(self.triples) == 0


# ──────────────────────────────────────────────
# 实体抽取 Prompt
# ──────────────────────────────────────────────

ENTITY_EXTRACT_PROMPT = """请从下面的用户问题中，抽取《三国演义》中的关键实体（人物名、地点名、战役名等）。

要求：
1. 只输出JSON数组，格式：["实体1", "实体2", ...]
2. 使用全名（如"刘备"而非"玄德"，"诸葛亮"而非"孔明"）
3. 最多5个实体
4. 如果没有明确实体，输出空数组 []

用户问题：{question}

JSON数组："""

# 别名对齐字典（与 kg_builder.py 保持一致）
ALIAS_MAP: dict[str, str] = {
    "玄德": "刘备", "刘玄德": "刘备",
    "子龙": "赵云", "翼德": "张飞",
    "云长": "关羽", "关公": "关羽", "关二爷": "关羽",
    "孔明": "诸葛亮", "卧龙": "诸葛亮", "诸葛先生": "诸葛亮",
    "士元": "庞统", "凤雏": "庞统",
    "元直": "徐庶", "孝直": "法正",
    "汉升": "黄忠", "孟起": "马超",
    "文长": "魏延", "伯约": "姜维", "阿斗": "刘禅",
    "孟德": "曹操", "丞相": "曹操",
    "子桓": "曹丕", "子建": "曹植",
    "仲达": "司马懿", "文远": "张辽",
    "妙才": "夏侯渊", "元让": "夏侯惇",
    "仲谋": "孙权", "伯符": "孙策",
    "公瑾": "周瑜", "子敬": "鲁肃",
    "子明": "吕蒙", "伯言": "陆逊",
    "奉先": "吕布", "本初": "袁绍",
    "奉孝": "郭嘉", "文若": "荀彧",
}


def align_entity(name: str) -> str:
    return ALIAS_MAP.get(name.strip(), name.strip())


# ──────────────────────────────────────────────
# 节点颜色（按实体类型）
# ──────────────────────────────────────────────

ENTITY_TYPE_COLORS = {
    "人物": "#FF6B6B",
    "地点": "#4ECDC4",
    "事件": "#45B7D1",
    "物品": "#FFD93D",
    "组织": "#C3A6FF",
    "person": "#FF6B6B",
    "place":  "#4ECDC4",
    "event":  "#45B7D1",
}

PERSON_KEYWORDS = {
    "刘备", "曹操", "孙权", "关羽", "张飞", "赵云", "诸葛亮", "周瑜",
    "吕布", "董卓", "貂蝉", "曹丕", "司马懿", "刘禅", "姜维", "邓艾",
    "鲁肃", "黄忠", "马超", "魏延", "庞统", "徐庶", "法正", "孙策",
    "大乔", "小乔", "曹仁", "夏侯惇", "夏侯渊", "张辽", "袁绍", "袁术",
    "刘表", "刘璋", "张鲁", "公孙瓒", "陶谦", "吕蒙", "陆逊", "甘宁",
    "典韦", "许褚", "郭嘉", "荀彧", "荀攸", "程昱", "贾诩", "司马师",
    "司马昭", "钟会", "孙坚", "孙尚香", "丁奉", "丁原", "何进",
}

PLACE_KEYWORDS = {
    "荆州", "益州", "扬州", "兖州", "冀州", "幽州", "凉州", "并州",
    "许昌", "洛阳", "长安", "成都", "江陵", "南郡", "建业", "襄阳",
    "赤壁", "街亭", "五丈原", "华容道", "官渡", "夷陵", "汉中",
    "东吴", "蜀汉", "曹魏", "西蜀", "徐州", "濮阳", "下邳", "白帝城",
}


def _get_node_color(name: str, entity_type: str = "") -> str:
    if entity_type and entity_type in ENTITY_TYPE_COLORS:
        return ENTITY_TYPE_COLORS[entity_type]
    if name in PERSON_KEYWORDS:
        return ENTITY_TYPE_COLORS["人物"]
    if name in PLACE_KEYWORDS:
        return ENTITY_TYPE_COLORS["地点"]
    return "#96CEB4"


# ──────────────────────────────────────────────
# 图谱检索器
# ──────────────────────────────────────────────

class GraphRetriever:
    def __init__(self, neo4j_url: str, neo4j_user: str, neo4j_password: str):
        self._url      = neo4j_url
        self._user     = neo4j_user
        self._password = neo4j_password
        self._driver   = None
        self._connected = False
        self._connect()

    def _connect(self):
        try:
            self._driver = GraphDatabase.driver(
                self._url, auth=(self._user, self._password)
            )
            with self._driver.session() as session:
                session.run("RETURN 1")
            self._connected = True
            logger.info("Neo4j 连接成功")
        except Exception as e:
            self._connected = False
            logger.warning(f"Neo4j 连接失败: {e}")

    @property
    def is_connected(self) -> bool:
        return self._connected

    def close(self):
        if self._driver:
            self._driver.close()

    def extract_entities(self, question: str, llm: ChatOpenAI) -> list[str]:
        try:
            prompt  = ENTITY_EXTRACT_PROMPT.format(question=question)
            resp    = llm.invoke(prompt)
            content = resp.content.strip()
            match   = re.search(r'\[.*?\]', content, re.DOTALL)
            if match:
                entities = json.loads(match.group())
                return [align_entity(e) for e in entities if isinstance(e, str) and e.strip()]
        except Exception as e:
            logger.warning(f"实体抽取失败: {e}")
        return []

    def query_subgraph(self, entities: list[str], hops: int = 2) -> SubGraph:
        if not self._connected or not entities:
            return SubGraph()

        nodes_map: dict[str, dict] = {}
        edges_set: set[tuple]      = set()
        triples:   list[Triple]    = []

        with self._driver.session() as session:
            for entity in entities:
                cypher = f"""
                    MATCH (n:Entity {{name: $entity}})-[r*1..{hops}]-(m:Entity)
                    UNWIND r AS rel
                    RETURN startNode(rel).name              AS head,
                           startNode(rel).entity_type       AS head_type,
                           rel.name                         AS relation,
                           rel.source_text                  AS source_text,
                           endNode(rel).name                AS tail,
                           endNode(rel).entity_type         AS tail_type
                    LIMIT 60
                """
                try:
                    result = session.run(cypher, entity=entity)
                    for record in result:
                        head        = record["head"]
                        relation    = record["relation"]
                        tail        = record["tail"]
                        head_type   = record.get("head_type") or ""
                        tail_type   = record.get("tail_type") or ""
                        source_text = record.get("source_text") or ""
                        if not head or not tail:
                            continue

                        for name, etype in ((head, head_type), (tail, tail_type)):
                            if name not in nodes_map:
                                nodes_map[name] = {
                                    "id":          name,
                                    "label":       name,
                                    "color":       _get_node_color(name, etype),
                                    "entity_type": etype,
                                }

                        edge_key = (head, relation, tail)
                        if edge_key not in edges_set:
                            edges_set.add(edge_key)
                            triples.append(Triple(head, relation, tail, source_text))

                except Exception as e:
                    logger.warning(f"查询实体 '{entity}' 失败: {e}")

        edges_list = [{"from": h, "to": t, "label": r} for h, r, t in edges_set]
        return SubGraph(nodes=list(nodes_map.values()), edges=edges_list, triples=triples)

    def get_entity_count(self) -> int:
        if not self._connected:
            return 0
        try:
            with self._driver.session() as session:
                return session.run("MATCH (n:Entity) RETURN count(n) AS cnt").single()["cnt"]
        except Exception:
            return 0

    def get_relation_count(self) -> int:
        if not self._connected:
            return 0
        try:
            with self._driver.session() as session:
                return session.run("MATCH ()-[r]->() RETURN count(r) AS cnt").single()["cnt"]
        except Exception:
            return 0
