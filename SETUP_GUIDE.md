# 📖 Guia de Configuração - RAG Chatbot

## 🚀 Início Rápido (5 minutos)

### 1. Clone o Repositório
```bash
git clone https://github.com/seu-usuario/learning-lesson-2-rag.git
cd learning-lesson-2-rag
```

### 2. Crie um Ambiente Virtual (Recomendado)
```bash
# No Windows
python -m venv venv
venv\Scripts\activate

# No Linux/Mac
python3 -m venv venv
source venv/bin/activate
```

### 3. Instale as Dependências
```bash
pip install -r requirements.txt
```

### 4. Configure a API Key da OpenAI

#### Opção A: Variável de Ambiente (Recomendado)
```bash
# Linux/Mac
export OPENAI_API_KEY="sk-..."

# Windows (Command Prompt)
set OPENAI_API_KEY="sk-..."

# Windows (PowerShell)
$env:OPENAI_API_KEY="sk-..."
```

#### Opção B: Arquivo .env
Crie um arquivo `.env` na raiz do projeto:
```
OPENAI_API_KEY=sk-...
```

### 5. Teste o Sistema
```bash
# Interface Terminal
python chatbot.py

# Interface Web
python chatbot.py --web
```

## 📚 Preparando os Dados

### Importante: Processar PDFs Primeiro

Este chatbot precisa de dados processados no LanceDB. Você precisa:

1. **Ter PDFs processados** usando o script de processamento (não incluído neste repo)
2. **Ou baixar um banco de dados exemplo** (se disponibilizado pelo professor)

### Estrutura Esperada do Banco de Dados

O sistema espera encontrar em `./lancedb_articles/`:
- Tabela `article_chunks` - Chunks de texto com embeddings
- Tabela `articles_metadata` - Metadados dos artigos

## 🔧 Solução de Problemas

### Erro: "No module named 'openai'"
```bash
pip install openai --upgrade
```

### Erro: "Error connecting to database"
Certifique-se de que processou os PDFs primeiro ou baixou o banco de exemplo.

### Erro: "Invalid API Key"
Verifique se a API key está configurada corretamente:
```python
import os
print(os.getenv("OPENAI_API_KEY"))  # Deve mostrar sua key
```

### Interface web não abre
```bash
# Tente com share=False
python chatbot.py --web --port 7860
```

## 💡 Dicas para Estudantes

### 1. Entenda o Fluxo
- Leia o código do `chatbot.py` linha por linha
- Coloque `print()` statements para entender o fluxo
- Use o debugger do VS Code

### 2. Experimente com os Parâmetros
```python
# Em chatbot.py, experimente mudar:
MAX_CONTEXT_CHUNKS = 3  # Menos chunks = respostas mais rápidas
CHAT_MODEL = "gpt-3.5-turbo"  # Mais barato que gpt-4
EMBEDDING_MODEL = "text-embedding-3-small"  # Modelo de embeddings
```

### 3. Monitore os Custos
```python
# Adicione logging de custos
def track_cost(model, tokens):
    costs = {
        "gpt-3.5-turbo": 0.001,  # por 1K tokens
        "gpt-4": 0.03,  # por 1K tokens
    }
    return costs.get(model, 0) * (tokens / 1000)
```

### 4. Teste Diferentes Queries
```python
# Queries simples
"O que dizem sobre economia?"

# Queries com filtros
"Notícias da Bloomberg sobre inflação"

# Queries complexas
"Compare as perspectivas sobre tecnologia"
```

## 📊 Estrutura de Dados

### article_chunks
```python
{
    "chunk_id": "uuid",
    "chunk_text": "texto do chunk",
    "chunk_size": 500,
    "article_title": "Título do Artigo",
    "article_source": "Bloomberg",
    "article_date": "15/03/2024",
    "article_themes": ["economia", "inflação"],
    "embedding": [0.1, 0.2, ...]  # 1536 dimensões
}
```

### articles_metadata
```python
{
    "id": "uuid",
    "titulo": "Título Completo",
    "fonte": "Nome da Fonte",
    "data": "DD/MM/YYYY",
    "temas": ["tema1", "tema2"],
    "resumo": "Resumo do artigo..."
}
```

## 🎯 Próximos Passos

1. **Execute o demo de features avançadas:**
```bash
python advanced_features.py demo
```

2. **Explore a interface web:**
```bash
python chatbot.py --web
```

3. **Customize para seu caso de uso:**
- Modifique os prompts em `generate_response()`
- Adicione novos comandos em `terminal_interface()`
- Crie novos tipos de busca em `AdvancedRAGChatbot`

## 📝 Checklist de Aprendizado

- [ ] Entendi o que são embeddings
- [ ] Entendi como funciona a busca vetorial
- [ ] Consegui rodar o chatbot localmente
- [ ] Modifiquei um prompt e vi a diferença
- [ ] Adicionei um novo comando no terminal
- [ ] Entendi a diferença entre busca vetorial e keyword
- [ ] Implementei uma nova feature simples

## 🆘 Suporte

- Abra uma issue no GitHub
- Consulte a documentação da OpenAI
- Veja os exemplos em `advanced_features.py`

Boa sorte com seu aprendizado! 🚀
