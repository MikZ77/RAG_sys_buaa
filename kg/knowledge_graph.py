"""
知识图谱模块：构建和查询知识图谱以增强RAG系统
"""
from __future__ import annotations

import json
import os
from collections import defaultdict
from typing import Dict, List, Optional, Set, Tuple

import networkx as nx

import sys
import os
# 添加项目根目录到路径
project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if project_root not in sys.path:
    sys.path.insert(0, project_root)
from core import config


class KnowledgeGraph:
    """
    知识图谱：用于存储实体、关系和属性
    """
    
    def __init__(self, graph_path: str = None):
        """
        初始化知识图谱
        
        Args:
            graph_path: 图谱保存路径
        """
        self.graph = nx.MultiDiGraph()  # 有向多重图，支持多条边
        self.graph_path = graph_path or os.path.join(config.CACHE_PATH, "knowledge_graph.json")
        os.makedirs(os.path.dirname(self.graph_path), exist_ok=True)
        
        # 实体索引
        self.entity_index: Dict[str, Dict] = {}
        
        # 加载已有图谱
        if os.path.exists(self.graph_path):
            self.load()
    
    def add_entity(self, entity: str, entity_type: str = "Entity", properties: Dict = None):
        """
        添加实体
        
        Args:
            entity: 实体名称
            entity_type: 实体类型（如：公司、人物、概念等）
            properties: 实体属性
        """
        if entity not in self.graph.nodes:
            self.graph.add_node(entity, type=entity_type, properties=properties or {})
            self.entity_index[entity] = {
                "type": entity_type,
                "properties": properties or {},
            }
        else:
            # 更新属性
            if properties:
                current_props = self.graph.nodes[entity].get("properties", {})
                current_props.update(properties)
                self.graph.nodes[entity]["properties"] = current_props
                self.entity_index[entity]["properties"] = current_props
    
    def add_relation(self, source: str, target: str, relation_type: str, properties: Dict = None):
        """
        添加关系
        
        Args:
            source: 源实体
            target: 目标实体
            relation_type: 关系类型（如：拥有、属于、相关等）
            properties: 关系属性
        """
        # 确保实体存在
        if source not in self.graph.nodes:
            self.add_entity(source)
        if target not in self.graph.nodes:
            self.add_entity(target)
        
        # 添加关系
        self.graph.add_edge(
            source,
            target,
            relation=relation_type,
            properties=properties or {},
        )
    
    def extract_entities_from_text(self, text: str, source: str = None) -> List[Tuple[str, str]]:
        """
        从文本中提取实体（简单实现，实际应使用NER模型）
        
        Args:
            text: 文本内容
            source: 来源标识
            
        Returns:
            实体列表，每个元素为(实体名, 实体类型)
        """
        # 这里使用简单的关键词匹配，实际应使用NER模型
        entities = []
        
        # 常见实体模式
        import re
        
        # 公司名称（中英文）
        company_pattern = r'([A-Z][a-zA-Z\s&]+(?:公司|集团|企业|股份|有限|Corporation|Inc|Ltd))|([\u4e00-\u9fa5]{2,10}(?:公司|集团|企业|股份|有限))'
        companies = re.findall(company_pattern, text)
        for match in companies:
            company = match[0] if match[0] else match[1]
            if company:
                entities.append((company.strip(), "Company"))
        
        # 数字（可能是金额、年份等）
        numbers = re.findall(r'\d+[\.\d]*', text)
        # 这里可以进一步判断是年份、金额等
        
        # 年份
        years = re.findall(r'20\d{2}|19\d{2}', text)
        for year in years:
            entities.append((year, "Year"))
        
        return entities
    
    def extract_relations_from_text(self, text: str) -> List[Tuple[str, str, str]]:
        """
        从文本中提取关系（简单实现，实际应使用关系抽取模型）
        
        Args:
            text: 文本内容
            
        Returns:
            关系列表，每个元素为(源实体, 关系类型, 目标实体)
        """
        relations = []
        
        # 简单的关系模式匹配
        import re
        
        # "A拥有B"、"A属于B"等模式
        patterns = [
            (r'([\u4e00-\u9fa5A-Za-z]+)\s*拥有\s*([\u4e00-\u9fa5A-Za-z]+)', "拥有"),
            (r'([\u4e00-\u9fa5A-Za-z]+)\s*属于\s*([\u4e00-\u9fa5A-Za-z]+)', "属于"),
            (r'([\u4e00-\u9fa5A-Za-z]+)\s*的\s*([\u4e00-\u9fa5A-Za-z]+)', "的"),
        ]
        
        for pattern, rel_type in patterns:
            matches = re.findall(pattern, text)
            for match in matches:
                if len(match) == 2:
                    relations.append((match[0], rel_type, match[1]))
        
        return relations
    
    def build_from_documents(self, documents: List[str], metadata: List[Dict] = None):
        """
        从文档中构建知识图谱
        
        Args:
            documents: 文档列表
            metadata: 元数据列表
        """
        print("正在从文档构建知识图谱...")
        
        for idx, doc in enumerate(documents):
            meta = metadata[idx] if metadata and idx < len(metadata) else {}
            source = meta.get("source", f"doc_{idx}")
            
            # 提取实体
            entities = self.extract_entities_from_text(doc, source)
            for entity, entity_type in entities:
                self.add_entity(entity, entity_type, {"source": source})
            
            # 提取关系
            relations = self.extract_relations_from_text(doc)
            for source_entity, rel_type, target_entity in relations:
                self.add_relation(source_entity, target_entity, rel_type, {"source": source})
        
        print(f"✓ 知识图谱构建完成，包含 {len(self.graph.nodes)} 个实体，{len(self.graph.edges)} 条关系")
    
    def query_related_entities(self, entity: str, max_depth: int = 2) -> List[Tuple[str, str, float]]:
        """
        查询与实体相关的其他实体
        
        Args:
            entity: 查询实体
            max_depth: 最大搜索深度
            
        Returns:
            相关实体列表，每个元素为(实体, 关系类型, 相关性分数)
        """
        if entity not in self.graph.nodes:
            return []
        
        related = []
        visited = {entity}
        
        # BFS搜索
        queue = [(entity, 0, "")]  # (当前节点, 深度, 关系类型)
        
        while queue:
            current, depth, rel_type = queue.pop(0)
            
            if depth >= max_depth:
                continue
            
            # 查找邻居节点
            for neighbor in self.graph.neighbors(current):
                if neighbor not in visited:
                    visited.add(neighbor)
                    # 获取关系类型
                    edge_data = self.graph.get_edge_data(current, neighbor)
                    if edge_data:
                        for edge_key, edge_info in edge_data.items():
                            relation = edge_info.get("relation", "相关")
                            score = 1.0 / (depth + 1)  # 深度越近，分数越高
                            related.append((neighbor, relation, score))
                            queue.append((neighbor, depth + 1, relation))
        
        # 去重并排序
        entity_scores = defaultdict(float)
        entity_relations = defaultdict(set)
        
        for ent, rel, score in related:
            entity_scores[ent] = max(entity_scores[ent], score)
            entity_relations[ent].add(rel)
        
        result = [
            (ent, ", ".join(entity_relations[ent]), entity_scores[ent])
            for ent in entity_scores
        ]
        result.sort(key=lambda x: x[2], reverse=True)
        
        return result
    
    def enhance_query(self, query: str) -> str:
        """
        使用知识图谱增强查询
        
        Args:
            query: 原始查询
            
        Returns:
            增强后的查询
        """
        # 提取查询中的实体
        entities = self.extract_entities_from_text(query)
        
        if not entities:
            return query
        
        # 查找相关实体
        related_terms = []
        for entity, _ in entities[:3]:  # 最多处理3个实体
            related = self.query_related_entities(entity, max_depth=1)
            for rel_entity, _, score in related[:2]:  # 每个实体最多2个相关实体
                if score > 0.5:
                    related_terms.append(rel_entity)
        
        # 构建增强查询
        if related_terms:
            enhanced = f"{query} {' '.join(related_terms)}"
            return enhanced
        
        return query
    
    def save(self):
        """保存知识图谱"""
        data = {
            "nodes": [
                {
                    "id": node,
                    "type": self.graph.nodes[node].get("type", "Entity"),
                    "properties": self.graph.nodes[node].get("properties", {}),
                }
                for node in self.graph.nodes
            ],
            "edges": [
                {
                    "source": source,
                    "target": target,
                    "relation": data.get("relation", "相关"),
                    "properties": data.get("properties", {}),
                }
                for source, target, data in self.graph.edges(data=True)
            ],
        }
        
        with open(self.graph_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        print(f"知识图谱已保存到 {self.graph_path}")
    
    def load(self):
        """加载知识图谱"""
        try:
            with open(self.graph_path, "r", encoding="utf-8") as f:
                data = json.load(f)
            
            # 加载节点
            for node_data in data.get("nodes", []):
                self.add_entity(
                    node_data["id"],
                    node_data.get("type", "Entity"),
                    node_data.get("properties", {}),
                )
            
            # 加载边
            for edge_data in data.get("edges", []):
                self.add_relation(
                    edge_data["source"],
                    edge_data["target"],
                    edge_data.get("relation", "相关"),
                    edge_data.get("properties", {}),
                )
            
            print(f"✓ 知识图谱已加载，包含 {len(self.graph.nodes)} 个实体，{len(self.graph.edges)} 条关系")
        except Exception as e:
            print(f"加载知识图谱失败: {e}")
    
    def get_stats(self) -> Dict:
        """获取图谱统计信息"""
        return {
            "nodes": len(self.graph.nodes),
            "edges": len(self.graph.edges),
            "entity_types": len(set(n[1].get("type", "Entity") for n in self.graph.nodes(data=True))),
        }


if __name__ == "__main__":
    # 测试代码
    kg = KnowledgeGraph()
    
    # 添加一些测试数据
    kg.add_entity("中国石油", "Company", {"industry": "能源"})
    kg.add_entity("中石化", "Company", {"industry": "能源"})
    kg.add_entity("2024年", "Year")
    
    kg.add_relation("中国石油", "中石化", "竞争对手")
    kg.add_relation("中国石油", "2024年", "年报年份")
    
    # 查询相关实体
    related = kg.query_related_entities("中国石油")
    print("与中国石油相关的实体:")
    for ent, rel, score in related:
        print(f"  {ent} ({rel}) - 相关性: {score:.2f}")
    
    # 保存
    kg.save()

