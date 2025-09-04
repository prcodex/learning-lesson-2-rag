"""
RAG Chatbot with LanceDB - Uses vector embeddings and metadata for intelligent responses

Requirements:
pip install openai lancedb numpy gradio

Usage:
1. Terminal version: python chatbot.py
2. Web interface: python chatbot.py --web
"""

import os
import sys
import argparse
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
import json
import lancedb
import numpy as np
from openai import OpenAI
import gradio as gr

# Configure OpenAI
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "your-api-key-here")
client = OpenAI(api_key=OPENAI_API_KEY)

# Configuration
EMBEDDING_MODEL = "text-embedding-3-small"
CHAT_MODEL = "gpt-4o-mini"  # or "gpt-4" for better results
DB_PATH = "./lancedb_articles"
MAX_CONTEXT_CHUNKS = 5  # Maximum number of chunks to use as context


class ArticleRAGChatbot:
    """RAG Chatbot that uses LanceDB with vector search and metadata filtering"""
    
    def __init__(self, db_path: str = DB_PATH):
        """Initialize the chatbot with database connection"""
        self.db_path = db_path
        self.db = None
        self.chunks_table = None
        self.metadata_table = None
        self.chat_history = []
        self._connect_db()
    
    def _connect_db(self):
        """Connect to LanceDB and load tables"""
        try:
            self.db = lancedb.connect(self.db_path)
            self.chunks_table = self.db.open_table("article_chunks")
            self.metadata_table = self.db.open_table("articles_metadata")
            print(f"✅ Connected to database at {self.db_path}")
        except Exception as e:
            print(f"❌ Error connecting to database: {e}")
            print("Make sure you've run the PDF processing script first!")
            sys.exit(1)
    
    def generate_embedding(self, text: str) -> List[float]:
        """Generate embedding vector for a text"""
        try:
            response = client.embeddings.create(
                input=text,
                model=EMBEDDING_MODEL
            )
            return response.data[0].embedding
        except Exception as e:
            print(f"Error generating embedding: {e}")
            return [0.0] * 1536
    
    def search_similar_chunks(self, query: str, limit: int = MAX_CONTEXT_CHUNKS, 
                            source_filter: Optional[str] = None,
                            date_filter: Optional[str] = None,
                            theme_filter: Optional[str] = None) -> List[Dict]:
        """
        Search for similar chunks using vector similarity and optional metadata filters
        """
        # Generate embedding for the query
        query_embedding = self.generate_embedding(query)
        
        # Start with vector search
        search_query = self.chunks_table.search(query_embedding).metric("cosine")
        
        # Apply metadata filters if provided
        filter_conditions = []
        
        if source_filter:
            filter_conditions.append(f"article_source = '{source_filter}'")
        
        if date_filter:
            filter_conditions.append(f"article_date = '{date_filter}'")
        
        if theme_filter:
            # Search if theme is in the themes array
            # Note: This is a simplified filter, LanceDB SQL might need adjustment
            filter_conditions.append(f"array_contains(article_themes, '{theme_filter}')")
        
        # Apply filters if any
        if filter_conditions:
            where_clause = " AND ".join(filter_conditions)
            try:
                search_query = search_query.where(where_clause)
            except:
                # If complex filtering fails, just proceed without filters
                print(f"Note: Some filters couldn't be applied")
        
        # Execute search
        results = search_query.limit(limit).to_list()
        
        # Calculate similarity scores (convert distance to similarity)
        for result in results:
            result['similarity_score'] = 1 - result.get('_distance', 0)
        
        return results
    
    def extract_metadata_from_query(self, query: str) -> Dict:
        """
        Use GPT to extract metadata filters from the user query
        """
        prompt = """Analyze the following query and extract any metadata filters mentioned.
        Return a JSON with these fields (use null if not mentioned):
        - source: news source (Bloomberg, Estado de São Paulo, Folha, etc)
        - date: specific date in DD/MM/YYYY format
        - theme: main theme or topic
        - time_period: general time reference (hoje, ontem, semana passada, março, etc)
        
        Query: "{}"
        
        Return ONLY the JSON, no additional text.""".format(query)
        
        try:
            response = client.chat.completions.create(
                model="gpt-3.5-turbo",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1
            )
            
            result = response.choices[0].message.content.strip()
            return json.loads(result)
        except:
            return {"source": None, "date": None, "theme": None, "time_period": None}
    
    def build_context(self, chunks: List[Dict]) -> str:
        """Build context string from retrieved chunks"""
        if not chunks:
            return "Não foram encontradas informações relevantes no banco de dados."
        
        context_parts = []
        for i, chunk in enumerate(chunks, 1):
            source = chunk.get('article_source', 'Fonte desconhecida')
            title = chunk.get('article_title', 'Sem título')
            date = chunk.get('article_date', 'Sem data')
            text = chunk.get('chunk_text', '')
            similarity = chunk.get('similarity_score', 0)
            
            context_part = f"""
[Documento {i}]
Fonte: {source}
Título: {title}
Data: {date}
Relevância: {similarity:.2%}
Conteúdo: {text}
---"""
            context_parts.append(context_part)
        
        return "\n".join(context_parts)
    
    def generate_response(self, query: str, context: str, metadata: Dict = None) -> str:
        """Generate response using GPT with context"""
        
        # Build system prompt
        system_prompt = """Você é um assistente especializado em responder perguntas baseadas em artigos de notícias em português.
        
        Instruções:
        1. Use APENAS as informações fornecidas no contexto para responder
        2. Sempre cite a fonte, data e título do artigo quando mencionar informações
        3. Se a informação não estiver no contexto, diga claramente que não encontrou a informação
        4. Mantenha as respostas em português
        5. Seja preciso e objetivo
        6. Se múltiplos artigos forem relevantes, mencione todos
        7. Use formatação markdown para melhor legibilidade
        
        Quando citar informações, use o formato:
        "Segundo [Fonte] em [Data], no artigo '[Título]'..."
        """
        
        # Build user prompt
        user_prompt = f"""Contexto dos artigos encontrados:
{context}

Pergunta do usuário: {query}

Por favor, responda a pergunta baseando-se APENAS nas informações do contexto fornecido."""

        # Add metadata hint if extracted
        if metadata and any(metadata.values()):
            filters_used = []
            if metadata.get('source'):
                filters_used.append(f"fonte: {metadata['source']}")
            if metadata.get('date'):
                filters_used.append(f"data: {metadata['date']}")
            if metadata.get('theme'):
                filters_used.append(f"tema: {metadata['theme']}")
            
            if filters_used:
                user_prompt += f"\n\nNota: O usuário está interessado especificamente em artigos com {', '.join(filters_used)}."
        
        try:
            response = client.chat.completions.create(
                model=CHAT_MODEL,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.3,
                max_tokens=1000
            )
            
            return response.choices[0].message.content
        
        except Exception as e:
            return f"Erro ao gerar resposta: {str(e)}"
    
    def chat(self, query: str, use_smart_filters: bool = True) -> Tuple[str, List[Dict]]:
        """
        Main chat function that processes queries and returns responses
        
        Returns:
            Tuple of (response_text, retrieved_chunks)
        """
        print(f"\n🤔 Processando: '{query}'")
        
        # Step 1: Extract metadata filters from query
        metadata = {}
        if use_smart_filters:
            print("📋 Extraindo filtros da pergunta...")
            metadata = self.extract_metadata_from_query(query)
            if any(metadata.values()):
                print(f"   Filtros detectados: {metadata}")
        
        # Step 2: Search for relevant chunks
        print("🔍 Buscando informações relevantes...")
        chunks = self.search_similar_chunks(
            query=query,
            source_filter=metadata.get('source'),
            date_filter=metadata.get('date'),
            theme_filter=metadata.get('theme')
        )
        
        print(f"   Encontrados {len(chunks)} chunks relevantes")
        
        # Step 3: Build context from chunks
        context = self.build_context(chunks)
        
        # Step 4: Generate response
        print("💭 Gerando resposta...")
        response = self.generate_response(query, context, metadata)
        
        # Step 5: Add to chat history
        self.chat_history.append({
            "timestamp": datetime.now().isoformat(),
            "query": query,
            "response": response,
            "chunks_used": len(chunks),
            "metadata_filters": metadata
        })
        
        return response, chunks
    
    def get_available_sources(self) -> List[str]:
        """Get list of unique sources in the database"""
        try:
            results = self.metadata_table.search().limit(100).to_list()
            sources = set()
            for result in results:
                if result.get('fonte'):
                    sources.add(result['fonte'])
            return sorted(list(sources))
        except:
            return []
    
    def get_available_themes(self) -> List[str]:
        """Get list of unique themes in the database"""
        try:
            results = self.metadata_table.search().limit(100).to_list()
            themes = set()
            for result in results:
                if result.get('temas'):
                    for tema in result['temas']:
                        themes.add(tema)
            return sorted(list(themes))
        except:
            return []


# Terminal Interface
def terminal_interface():
    """Simple terminal chat interface"""
    chatbot = ArticleRAGChatbot()
    
    print("\n" + "="*60)
    print("🤖 RAG Chatbot - Artigos de Notícias")
    print("="*60)
    print("\nComandos especiais:")
    print("  /sources - Listar fontes disponíveis")
    print("  /themes - Listar temas disponíveis")
    print("  /history - Mostrar histórico do chat")
    print("  /clear - Limpar histórico")
    print("  /help - Mostrar ajuda")
    print("  /exit - Sair")
    print("\n💡 Dica: Você pode mencionar fonte, data ou tema na sua pergunta!")
    print("   Ex: 'O que a Bloomberg disse sobre inflação?'")
    print("="*60)
    
    while True:
        try:
            # Get user input
            query = input("\n👤 Você: ").strip()
            
            # Handle special commands
            if query.lower() == '/exit':
                print("\n👋 Até logo!")
                break
            
            elif query.lower() == '/sources':
                sources = chatbot.get_available_sources()
                print("\n📰 Fontes disponíveis:")
                for source in sources:
                    print(f"  • {source}")
                continue
            
            elif query.lower() == '/themes':
                themes = chatbot.get_available_themes()
                print("\n🏷️ Temas disponíveis:")
                for theme in themes:
                    print(f"  • {theme}")
                continue
            
            elif query.lower() == '/history':
                if not chatbot.chat_history:
                    print("\n📜 Histórico vazio")
                else:
                    print("\n📜 Histórico do chat:")
                    for i, item in enumerate(chatbot.chat_history, 1):
                        print(f"\n{i}. {item['timestamp']}")
                        print(f"   Q: {item['query']}")
                        print(f"   Chunks usados: {item['chunks_used']}")
                continue
            
            elif query.lower() == '/clear':
                chatbot.chat_history = []
                print("\n🗑️ Histórico limpo!")
                continue
            
            elif query.lower() == '/help':
                print("\n📖 Exemplos de perguntas:")
                print("  • O que dizem sobre economia?")
                print("  • Quais notícias da Bloomberg temos?")
                print("  • O que foi publicado em março sobre tecnologia?")
                print("  • Resuma as notícias sobre inflação")
                print("  • Quais são os principais temas do Estado de São Paulo?")
                continue
            
            elif not query:
                continue
            
            # Process chat query
            response, chunks = chatbot.chat(query)
            
            # Display response
            print(f"\n🤖 Assistente:\n{response}")
            
            # Show sources used
            if chunks:
                print(f"\n📚 Baseado em {len(chunks)} trechos relevantes")
                unique_sources = set()
                for chunk in chunks:
                    if chunk.get('article_title'):
                        unique_sources.add(f"{chunk.get('article_source', 'N/A')} - {chunk.get('article_title')}")
                
                if unique_sources:
                    print("   Artigos consultados:")
                    for source in list(unique_sources)[:3]:
                        print(f"   • {source}")
        
        except KeyboardInterrupt:
            print("\n\n👋 Até logo!")
            break
        except Exception as e:
            print(f"\n❌ Erro: {str(e)}")
            continue


# Gradio Web Interface
def create_gradio_interface():
    """Create Gradio web interface"""
    chatbot = ArticleRAGChatbot()
    
    def process_message(message, history):
        """Process message and return response"""
        response, chunks = chatbot.chat(message)
        
        # Add source information
        if chunks:
            sources_info = f"\n\n---\n*Consultados {len(chunks)} trechos relevantes*"
            response += sources_info
        
        return response
    
    def get_metadata_info():
        """Get information about available metadata"""
        sources = chatbot.get_available_sources()
        themes = chatbot.get_available_themes()
        
        info = "## 📊 Informações Disponíveis\n\n"
        info += "### 📰 Fontes:\n"
        for source in sources[:10]:
            info += f"- {source}\n"
        
        info += "\n### 🏷️ Principais Temas:\n"
        for theme in themes[:15]:
            info += f"- {theme}\n"
        
        return info
    
    # Create Gradio interface
    with gr.Blocks(title="RAG Chatbot - Artigos", theme=gr.themes.Soft()) as demo:
        gr.Markdown("""
        # 🤖 RAG Chatbot - Artigos de Notícias
        
        Faça perguntas sobre os artigos no banco de dados. O chatbot usa busca semântica
        e metadados para encontrar as informações mais relevantes.
        
        **💡 Dicas:**
        - Mencione fontes específicas: "O que a Bloomberg disse sobre..."
        - Pergunte por datas: "Notícias de março sobre..."
        - Busque por temas: "Artigos sobre tecnologia"
        """)
        
        with gr.Row():
            with gr.Column(scale=2):
                chatbot_interface = gr.ChatInterface(
                    process_message,
                    examples=[
                        "O que dizem os artigos sobre economia brasileira?",
                        "Quais notícias temos da Bloomberg?",
                        "O que foi publicado sobre tecnologia?",
                        "Resuma as principais notícias sobre inflação",
                        "Quais são os temas cobertos pelo Estado de São Paulo?",
                        "O que aconteceu em março segundo os artigos?",
                    ],
                    title=None,
                    retry_btn="🔄 Tentar Novamente",
                    undo_btn="↩️ Desfazer",
                    clear_btn="🗑️ Limpar Chat",
                    submit_btn="📤 Enviar"
                )
            
            with gr.Column(scale=1):
                gr.Markdown(get_metadata_info())
                
                gr.Markdown("""
                ### ❓ Como usar:
                
                1. Digite sua pergunta
                2. O bot busca informações relevantes
                3. Responde baseado nos artigos
                
                ### 🎯 Exemplos de filtros:
                
                - **Por fonte**: "Bloomberg"
                - **Por data**: "15/03/2024"
                - **Por tema**: "economia"
                """)
    
    return demo


# Main execution
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="RAG Chatbot for Articles")
    parser.add_argument("--web", action="store_true", help="Launch web interface")
    parser.add_argument("--port", type=int, default=7860, help="Port for web interface")
    
    args = parser.parse_args()
    
    if args.web:
        # Launch Gradio web interface
        print("🌐 Iniciando interface web...")
        demo = create_gradio_interface()
        demo.launch(server_port=args.port, share=True)
    else:
        # Launch terminal interface
        terminal_interface()
