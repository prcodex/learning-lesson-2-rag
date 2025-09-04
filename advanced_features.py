"""
Advanced RAG Features - Analytics, Export, and Hybrid Search

This module adds advanced features to the RAG chatbot:
- Hybrid search (combining vector and keyword search)
- Analytics and insights
- Export conversations
- Query optimization
"""

import os
import json
import pandas as pd
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime, timedelta
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import re

# Import base chatbot
from chatbot import ArticleRAGChatbot, CHAT_MODEL, client


class AdvancedRAGChatbot(ArticleRAGChatbot):
    """Extended chatbot with advanced features"""
    
    def __init__(self, db_path: str = "./lancedb_articles"):
        super().__init__(db_path)
        self.query_cache = {}  # Cache for repeated queries
        
    def hybrid_search(self, query: str, limit: int = 5, 
                     vector_weight: float = 0.7,
                     keyword_weight: float = 0.3) -> List[Dict]:
        """
        Hybrid search combining vector similarity and keyword matching
        
        Args:
            query: Search query
            limit: Number of results
            vector_weight: Weight for vector similarity (0-1)
            keyword_weight: Weight for keyword matching (0-1)
        """
        # Get vector search results
        vector_results = self.search_similar_chunks(query, limit=limit*2)
        
        # Get keyword search results
        keyword_results = self.keyword_search(query, limit=limit*2)
        
        # Combine and rerank results
        combined_results = {}
        
        # Add vector results with weighted scores
        for result in vector_results:
            chunk_id = result.get('chunk_id')
            if chunk_id:
                combined_results[chunk_id] = {
                    **result,
                    'combined_score': result.get('similarity_score', 0) * vector_weight
                }
        
        # Add keyword results with weighted scores
        for result in keyword_results:
            chunk_id = result.get('chunk_id')
            if chunk_id:
                if chunk_id in combined_results:
                    # Combine scores if already exists
                    combined_results[chunk_id]['combined_score'] += (
                        result.get('keyword_score', 0) * keyword_weight
                    )
                else:
                    combined_results[chunk_id] = {
                        **result,
                        'combined_score': result.get('keyword_score', 0) * keyword_weight
                    }
        
        # Sort by combined score and return top results
        sorted_results = sorted(
            combined_results.values(),
            key=lambda x: x['combined_score'],
            reverse=True
        )
        
        return sorted_results[:limit]
    
    def keyword_search(self, query: str, limit: int = 10) -> List[Dict]:
        """
        Keyword-based search using BM25-like scoring
        """
        # Tokenize query
        query_tokens = set(query.lower().split())
        
        # Search all chunks
        all_chunks = self.chunks_table.search().limit(1000).to_list()
        
        scored_chunks = []
        for chunk in all_chunks:
            text = chunk.get('chunk_text', '').lower()
            
            # Calculate keyword score
            score = 0
            for token in query_tokens:
                # Count occurrences
                occurrences = text.count(token)
                if occurrences > 0:
                    # Simple TF scoring
                    score += min(occurrences / len(text.split()), 0.1)
            
            if score > 0:
                chunk['keyword_score'] = score
                scored_chunks.append(chunk)
        
        # Sort by score
        scored_chunks.sort(key=lambda x: x['keyword_score'], reverse=True)
        
        return scored_chunks[:limit]
    
    def analyze_query_intent(self, query: str) -> Dict:
        """
        Analyze the intent and type of the user query
        """
        prompt = """Analyze this query and classify it:
        
        Query: "{}"
        
        Return a JSON with:
        - intent: one of [search_specific, summarize, compare, analyze, list, explain]
        - temporal: is it asking about a specific time? (true/false)
        - entities: list of specific entities mentioned (companies, people, etc)
        - requires_multiple_sources: does it need info from multiple articles? (true/false)
        - complexity: low/medium/high
        
        Return ONLY the JSON.""".format(query)
        
        try:
            response = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1
            )
            
            return json.loads(response.choices[0].message.content.strip())
        except:
            return {
                "intent": "search_specific",
                "temporal": False,
                "entities": [],
                "requires_multiple_sources": False,
                "complexity": "medium"
            }
    
    def optimized_chat(self, query: str) -> Tuple[str, List[Dict], Dict]:
        """
        Optimized chat with query analysis and hybrid search
        """
        # Check cache first
        cache_key = query.lower().strip()
        if cache_key in self.query_cache:
            cached = self.query_cache[cache_key]
            if (datetime.now() - cached['timestamp']).seconds < 300:  # 5 min cache
                print("📦 Using cached response")
                return cached['response'], cached['chunks'], cached['analytics']
        
        print(f"\n🧠 Analyzing query intent...")
        # Analyze query intent
        intent = self.analyze_query_intent(query)
        print(f"   Intent: {intent['intent']}, Complexity: {intent['complexity']}")
        
        # Determine search strategy based on intent
        if intent['complexity'] == 'high' or intent['requires_multiple_sources']:
            # Use hybrid search for complex queries
            print("🔄 Using hybrid search (vector + keyword)...")
            chunks = self.hybrid_search(query, limit=7)
        else:
            # Use standard vector search for simple queries
            print("🔍 Using vector search...")
            chunks = self.search_similar_chunks(query, limit=5)
        
        # Build context
        context = self.build_context(chunks)
        
        # Generate response with intent-aware prompting
        response = self.generate_intent_aware_response(query, context, intent)
        
        # Analytics
        analytics = {
            "intent": intent,
            "chunks_retrieved": len(chunks),
            "unique_sources": len(set(c.get('article_source', '') for c in chunks)),
            "avg_similarity": sum(c.get('similarity_score', 0) for c in chunks) / len(chunks) if chunks else 0,
            "response_length": len(response),
            "timestamp": datetime.now().isoformat()
        }
        
        # Cache the response
        self.query_cache[cache_key] = {
            'response': response,
            'chunks': chunks,
            'analytics': analytics,
            'timestamp': datetime.now()
        }
        
        return response, chunks, analytics
    
    def generate_intent_aware_response(self, query: str, context: str, intent: Dict) -> str:
        """
        Generate response based on query intent
        """
        # Customize system prompt based on intent
        intent_prompts = {
            "summarize": "Forneça um resumo conciso e bem estruturado das informações.",
            "compare": "Compare e contraste as diferentes perspectivas ou informações apresentadas.",
            "analyze": "Faça uma análise profunda, identificando padrões e insights.",
            "list": "Organize as informações em uma lista clara e bem formatada.",
            "explain": "Explique de forma didática e clara, como se fosse para alguém não familiarizado com o tema.",
            "search_specific": "Responda de forma direta e precisa à pergunta específica."
        }
        
        intent_instruction = intent_prompts.get(intent['intent'], "Responda de forma apropriada.")
        
        system_prompt = f"""Você é um assistente especializado em artigos de notícias.
        
        Instrução específica para esta resposta: {intent_instruction}
        
        Regras gerais:
        1. Use APENAS informações do contexto fornecido
        2. Cite fontes apropriadamente
        3. Mantenha o foco na intenção do usuário
        4. Use formatação markdown para clareza"""
        
        user_prompt = f"""Contexto:
{context}

Pergunta: {query}

Responda de acordo com a instrução específica."""
        
        try:
            response = client.chat.completions.create(
                model=CHAT_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.3,
                max_tokens=1500
            )
            
            return response.choices[0].message.content
        except Exception as e:
            return f"Erro ao gerar resposta: {str(e)}"
    
    def get_analytics_dashboard(self) -> Dict:
        """
        Generate analytics about the database content
        """
        print("📊 Generating analytics dashboard...")
        
        # Get all metadata
        metadata = self.metadata_table.search().limit(1000).to_list()
        
        # Analyze sources
        sources = [m.get('fonte', 'Unknown') for m in metadata if m.get('fonte')]
        source_counts = Counter(sources)
        
        # Analyze dates
        dates = [m.get('data', '') for m in metadata if m.get('data')]
        
        # Analyze themes
        all_themes = []
        for m in metadata:
            if m.get('temas'):
                all_themes.extend(m['temas'])
        theme_counts = Counter(all_themes)
        
        # Get chunks statistics
        chunks = self.chunks_table.search().limit(1000).to_list()
        chunk_sizes = [c.get('chunk_size', 0) for c in chunks]
        
        analytics = {
            "total_articles": len(metadata),
            "total_chunks": len(chunks),
            "sources": {
                "unique_count": len(source_counts),
                "distribution": dict(source_counts),
                "most_common": source_counts.most_common(1)[0] if source_counts else None
            },
            "themes": {
                "unique_count": len(theme_counts),
                "top_10": theme_counts.most_common(10),
                "distribution": dict(theme_counts)
            },
            "chunks": {
                "avg_size": sum(chunk_sizes) / len(chunk_sizes) if chunk_sizes else 0,
                "min_size": min(chunk_sizes) if chunk_sizes else 0,
                "max_size": max(chunk_sizes) if chunk_sizes else 0,
                "total_characters": sum(chunk_sizes)
            },
            "dates": {
                "unique_dates": len(set(dates)),
                "date_range": f"{min(dates) if dates else 'N/A'} to {max(dates) if dates else 'N/A'}"
            },
            "generated_at": datetime.now().isoformat()
        }
        
        return analytics
    
    def export_conversation(self, format: str = "json", filename: Optional[str] = None) -> str:
        """
        Export conversation history in various formats
        
        Args:
            format: 'json', 'txt', or 'html'
            filename: Optional filename, auto-generated if not provided
        """
        if not self.chat_history:
            return "No conversation history to export"
        
        if not filename:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"chat_export_{timestamp}.{format}"
        
        if format == "json":
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(self.chat_history, f, ensure_ascii=False, indent=2)
        
        elif format == "txt":
            with open(filename, 'w', encoding='utf-8') as f:
                f.write("RAG Chatbot - Conversation History\n")
                f.write("="*50 + "\n\n")
                for item in self.chat_history:
                    f.write(f"Time: {item['timestamp']}\n")
                    f.write(f"Q: {item['query']}\n")
                    f.write(f"A: {item['response']}\n")
                    f.write("-"*50 + "\n\n")
        
        elif format == "html":
            html_content = """
            <html>
            <head>
                <title>RAG Chatbot - Conversation History</title>
                <style>
                    body { font-family: Arial, sans-serif; margin: 40px; }
                    .conversation { margin-bottom: 30px; padding: 20px; 
                                   border: 1px solid #ddd; border-radius: 10px; }
                    .timestamp { color: #666; font-size: 0.9em; }
                    .query { background: #f0f0f0; padding: 10px; 
                            border-radius: 5px; margin: 10px 0; }
                    .response { padding: 10px; margin: 10px 0; }
                </style>
            </head>
            <body>
                <h1>RAG Chatbot - Conversation History</h1>
            """
            
            for item in self.chat_history:
                html_content += f"""
                <div class="conversation">
                    <div class="timestamp">⏰ {item['timestamp']}</div>
                    <div class="query"><strong>👤 Question:</strong> {item['query']}</div>
                    <div class="response"><strong>🤖 Answer:</strong> {item['response']}</div>
                </div>
                """
            
            html_content += "</body></html>"
            
            with open(filename, 'w', encoding='utf-8') as f:
                f.write(html_content)
        
        else:
            return f"Unsupported format: {format}"
        
        return f"Conversation exported to {filename}"
    
    def generate_insights_report(self) -> str:
        """
        Generate an AI-powered insights report about the articles
        """
        print("🎯 Generating insights report...")
        
        # Get analytics
        analytics = self.get_analytics_dashboard()
        
        # Get sample of articles for analysis
        metadata_sample = self.metadata_table.search().limit(20).to_list()
        
        # Create prompt for insights
        themes_str = ", ".join([t[0] for t in analytics['themes']['top_10'][:5]])
        sources_str = ", ".join(analytics['sources']['distribution'].keys())
        
        prompt = f"""Based on a database of {analytics['total_articles']} news articles with the following characteristics:

        - Main sources: {sources_str}
        - Top themes: {themes_str}
        - Date range: {analytics['dates']['date_range']}
        - Total content: {analytics['chunks']['total_characters']:,} characters in {analytics['total_chunks']} chunks
        
        Sample articles summaries:
        {json.dumps([m.get('resumo', '') for m in metadata_sample[:5]], ensure_ascii=False)}
        
        Please generate an executive insights report that includes:
        1. Key trends and patterns observed
        2. Most significant themes and their implications
        3. Coverage analysis by source
        4. Potential gaps in coverage
        5. Recommended areas for further investigation
        
        Format the report professionally with clear sections and bullet points where appropriate.
        Write in Portuguese."""
        
        try:
            response = client.chat.completions.create(
                model=CHAT_MODEL,
                messages=[
                    {"role": "system", "content": "You are a senior news analyst creating executive reports."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.5,
                max_tokens=2000
            )
            
            report = response.choices[0].message.content
            
            # Add header with metadata
            full_report = f"""# 📊 RELATÓRIO DE INSIGHTS - ANÁLISE DE ARTIGOS
            
**Data de Geração:** {datetime.now().strftime('%d/%m/%Y %H:%M')}
**Total de Artigos Analisados:** {analytics['total_articles']}
**Período Coberto:** {analytics['dates']['date_range']}

---

{report}

---

## 📈 Estatísticas Detalhadas

### Distribuição por Fonte:
"""
            for source, count in analytics['sources']['distribution'].items():
                full_report += f"- **{source}**: {count} artigos\n"
            
            full_report += "\n### Top 10 Temas:\n"
            for theme, count in analytics['themes']['top_10']:
                full_report += f"- **{theme}**: {count} menções\n"
            
            return full_report
            
        except Exception as e:
            return f"Erro ao gerar relatório: {str(e)}"


def demo_advanced_features():
    """Demonstrate advanced features"""
    chatbot = AdvancedRAGChatbot()
    
    print("\n" + "="*60)
    print("🚀 Advanced RAG Chatbot Demo")
    print("="*60)
    
    # 1. Show analytics dashboard
    print("\n1️⃣ Analytics Dashboard:")
    analytics = chatbot.get_analytics_dashboard()
    print(f"   📰 Total Articles: {analytics['total_articles']}")
    print(f"   📄 Total Chunks: {analytics['total_chunks']}")
    print(f"   📊 Unique Sources: {analytics['sources']['unique_count']}")
    print(f"   🏷️ Unique Themes: {analytics['themes']['unique_count']}")
    
    # 2. Test hybrid search
    print("\n2️⃣ Testing Hybrid Search:")
    test_query = "economia brasileira inflação"
    
    print(f"   Query: '{test_query}'")
    print("\n   Vector Search Results:")
    vector_results = chatbot.search_similar_chunks(test_query, limit=3)
    for i, r in enumerate(vector_results, 1):
        print(f"   {i}. Score: {r.get('similarity_score', 0):.3f} - {r.get('article_title', 'N/A')[:50]}")
    
    print("\n   Hybrid Search Results (Vector + Keyword):")
    hybrid_results = chatbot.hybrid_search(test_query, limit=3)
    for i, r in enumerate(hybrid_results, 1):
        print(f"   {i}. Score: {r.get('combined_score', 0):.3f} - {r.get('article_title', 'N/A')[:50]}")
    
    # 3. Query intent analysis
    print("\n3️⃣ Query Intent Analysis:")
    test_queries = [
        "Resuma as notícias sobre tecnologia",
        "Compare Bloomberg e Estadão sobre economia",
        "O que aconteceu em março?",
        "Liste as empresas mencionadas"
    ]
    
    for q in test_queries:
        intent = chatbot.analyze_query_intent(q)
        print(f"   '{q[:40]}...'")
        print(f"      Intent: {intent['intent']}, Complexity: {intent['complexity']}")
    
    # 4. Generate insights report
    print("\n4️⃣ Generating Insights Report...")
    report = chatbot.generate_insights_report()
    print("   Report generated! (First 500 chars):")
    print(f"   {report[:500]}...")
    
    # Save report
    with open("insights_report.md", "w", encoding="utf-8") as f:
        f.write(report)
    print("   ✅ Full report saved to 'insights_report.md'")
    
    # 5. Export demo
    print("\n5️⃣ Export Capabilities:")
    print("   - JSON format: chat_export.json")
    print("   - HTML format: chat_export.html")
    print("   - TXT format: chat_export.txt")
    
    print("\n" + "="*60)
    print("✅ Advanced features demonstration complete!")
    print("="*60)


if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "demo":
        demo_advanced_features()
    else:
        print("Advanced RAG Features Module")
        print("\nUsage:")
        print("  python advanced_features.py demo    # Run demonstration")
        print("\nOr import in your code:")
        print("  from advanced_features import AdvancedRAGChatbot")
        print("  chatbot = AdvancedRAGChatbot()")
        print("  response, chunks, analytics = chatbot.optimized_chat('your query')")
