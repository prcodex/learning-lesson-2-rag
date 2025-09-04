# 🎓 Learning Lesson 2: RAG - Sistema de Chatbot com Recuperação Aumentada

## 📚 Para Estudantes de IA e Engenharia de Software

Este repositório contém um sistema completo de RAG (Retrieval-Augmented Generation) desenvolvido para fins educacionais. O objetivo é demonstrar como construir um chatbot inteligente que responde perguntas baseando-se em documentos específicos, evitando alucinações.

## 🤖 O Que o Chatbot Faz

### Funcionalidades Básicas:

#### 🔍 Busca Inteligente
- Busca por similaridade (vetores)
- Busca por metadados (fonte, data, tema)
- Combina as duas para melhor resultado

#### 💬 Conversa Natural
- Entende perguntas em português
- Responde baseado APENAS nos artigos
- Sempre cita as fontes

#### 🖥️ Duas Interfaces
- **Terminal**: Simples e direto
- **Web (Gradio)**: Interface bonita e interativa

### Funcionalidades Avançadas:

#### 🔄 Busca Híbrida
- Combina busca vetorial + palavras-chave
- Melhor para queries complexas

#### 🧠 Análise de Intenção
- Entende se você quer resumir, comparar, listar, etc.
- Adapta a resposta ao tipo de pergunta

#### 📊 Analytics Dashboard
- Estatísticas sobre os artigos
- Distribuição por fonte e tema
- Insights automáticos

#### 💾 Exportação
- Salva conversas em JSON, HTML ou TXT
- Gera relatórios executivos

## 📦 Instalação

### Pré-requisitos
- Python 3.8 ou superior
- Conta na OpenAI com API key

### Instalação das Dependências
```bash
# Clone o repositório
git clone https://github.com/seu-usuario/learning-lesson-2-rag.git
cd learning-lesson-2-rag

# Instalar dependências
pip install -r requirements.txt

# Configurar OpenAI API Key
export OPENAI_API_KEY="sua-chave-aqui"
```

## 🎮 Como Usar

### Opção 1: Interface Terminal
```bash
python chatbot.py
```

### Opção 2: Interface Web
```bash
python chatbot.py --web
```

### Opção 3: Recursos Avançados
```python
from advanced_features import AdvancedRAGChatbot

chatbot = AdvancedRAGChatbot()

# Busca otimizada com análise de intenção
response, chunks, analytics = chatbot.optimized_chat(
    "Compare o que Bloomberg e Estadão dizem sobre economia"
)

# Gerar relatório de insights
report = chatbot.generate_insights_report()

# Exportar conversa
chatbot.export_conversation("html", "minha_conversa.html")
```

## 💡 Exemplos de Perguntas

### Busca Simples:
- "O que dizem sobre inflação?"
- "Quais são as notícias de tecnologia?"

### Busca com Filtros:
- "O que a Bloomberg publicou em março?"
- "Notícias do Estadão sobre economia"

### Análises Complexas:
- "Compare as visões sobre o mercado financeiro"
- "Resuma os principais temas de política"
- "Quais empresas foram mais mencionadas?"

## 🔧 Como Funciona Por Baixo dos Panos

### Fluxo de uma Pergunta:

1. **Você pergunta**: "O que dizem sobre economia?"

2. **Análise da Pergunta**:
   - Extrai metadados (fonte? data? tema?)
   - Identifica intenção (buscar? resumir? comparar?)

3. **Busca Inteligente**:
   - Gera vetor da sua pergunta (1536 números)
   - Compara com vetores dos chunks
   - Encontra os 5-7 mais similares

4. **Construção do Contexto**:
   - Pega os chunks relevantes
   - Adiciona metadata (fonte, data, título)

5. **Geração da Resposta**:
   - Envia contexto + pergunta para GPT
   - GPT responde APENAS com base no contexto
   - Adiciona citações das fontes

6. **Cache e Analytics**:
   - Salva no histórico
   - Armazena em cache por 5 minutos
   - Gera estatísticas de uso

## 🎯 Vantagens do Sistema

### ✅ Precisão
- Responde APENAS com informações dos artigos
- Sempre cita as fontes
- Não inventa informações

### ⚡ Performance
- Cache de respostas repetidas
- Busca vetorial rápida no LanceDB
- Batching de embeddings

### 🔍 Inteligência
- Entende contexto e sinônimos
- Combina múltiplas fontes
- Adapta resposta à intenção

### 📊 Insights
- Analytics automático
- Relatórios executivos
- Visualização de padrões

## 🛠️ Comandos Especiais no Terminal

- `/sources` - Lista todas as fontes
- `/themes` - Lista todos os temas
- `/history` - Mostra histórico do chat
- `/clear` - Limpa histórico
- `/help` - Ajuda
- `/exit` - Sair

## 📁 Estrutura do Projeto

```
learning-lesson-2-rag/
│
├── README.md                 # Este arquivo
├── requirements.txt          # Dependências do projeto
├── chatbot.py               # Chatbot principal com interface terminal e web
├── advanced_features.py     # Funcionalidades avançadas
├── LICENSE                  # Licença MIT
└── .gitignore              # Arquivos ignorados pelo Git
```

## 🚨 Dicas Importantes

1. **Sempre processe o PDF primeiro** (código anterior necessário)
2. **Configure a API Key da OpenAI** antes de usar
3. **O bot responde melhor** com perguntas específicas
4. **Use filtros** para resultados mais precisos
5. **A interface web** é mais amigável para usuários iniciantes

## 🎓 Material de Estudo

Este projeto é ideal para estudantes que querem aprender:
- Conceitos de RAG (Retrieval-Augmented Generation)
- Embeddings e busca vetorial
- Integração com APIs de IA (OpenAI)
- Desenvolvimento de chatbots inteligentes
- Processamento de linguagem natural
- Arquitetura de sistemas de IA

## 📝 Exercícios Propostos

1. **Básico**: Adicione novos comandos ao terminal
2. **Intermediário**: Implemente filtro por período de datas
3. **Avançado**: Crie um sistema de feedback para melhorar as respostas
4. **Expert**: Implemente re-ranking com modelos de ML

## 🤝 Contribuindo

Contribuições são bem-vindas! Por favor:
1. Faça um Fork do projeto
2. Crie uma branch para sua feature (`git checkout -b feature/AmazingFeature`)
3. Commit suas mudanças (`git commit -m 'Add some AmazingFeature'`)
4. Push para a branch (`git push origin feature/AmazingFeature`)
5. Abra um Pull Request

## 📄 Licença

Distribuído sob a licença MIT. Veja `LICENSE` para mais informações.

## 🙏 Agradecimentos

- OpenAI pela API GPT
- LanceDB pela base de dados vetorial
- Gradio pela interface web
- Comunidade Python

## 📧 Contato

Para dúvidas sobre o projeto educacional, abra uma issue no GitHub.

---

**O sistema está pronto para uso!** É um chatbot profissional com RAG (Retrieval-Augmented Generation) que combina o melhor de busca vetorial com inteligência artificial generativa. 🎉

## ⭐ Se este projeto te ajudou, considere dar uma estrela!
