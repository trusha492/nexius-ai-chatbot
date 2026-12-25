
# ✦ Nexus AI — Interactive Full-Stack AI Chatbot

Nexus AI is an intelligent conversational workspace built using
Python, Streamlit, LangChain, and Google Gemini.

It combines real-time AI conversations, Retrieval-Augmented
Generation (RAG), and autonomous multi-tool execution into a
unified chatbot with persistent conversation memory.

## 🏷️ Technology Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-121212?style=for-the-badge&logo=langchain&logoColor=white)
![Google Gemini](https://img.shields.io/badge/Google_Gemini-4285F4?style=for-the-badge&logo=google&logoColor=white)
![Hugging Face](https://img.shields.io/badge/Hugging_Face-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)
![ChromaDB](https://img.shields.io/badge/ChromaDB-6366F1?style=for-the-badge)
![SQLite](https://img.shields.io/badge/SQLite-003B57?style=for-the-badge&logo=sqlite&logoColor=white)

## 🚀 Features

- Real-time LLM response streaming
- Interactive Streamlit chatbot interface
- Three intelligent assistant modes
- Persistent chat history using SQLite
- Multiple independent conversations
- Context-aware conversation memory
- Retrieval-Augmented Generation (RAG)
- Multiple document uploads
- Local Hugging Face embeddings
- ChromaDB vector storage
- Document citations with filenames and PDF page numbers
- Autonomous multi-tool selection
- Real-time web search
- Safe mathematical calculations
- Local file reading and analysis
- Tool execution observations
- Clickable web source links
- Downloadable conversation reports
- Custom dark-themed interface

## 🤖 Assistant Modes

### 1. General Chat

- Natural language conversations
- Context-aware responses
- Educational explanations
- Coding assistance
- Follow-up question understanding

### 2. Document Q&A

- Upload PDF, TXT, CSV, JSON and Markdown files.
- Extract and split document content.
- Generate local vector embeddings.
- Retrieve relevant passages using ChromaDB.
- Generate document-grounded responses with citations.
- Maintain independent document indexes for conversations.

### 3. Autonomous Tool Agent

The AI agent automatically selects appropriate tools
based on user requirements.

| Tool | Function |
|---|---|
| Web Search | Retrieve current web information |
| Calculator | Perform mathematical calculations |
| File Reader | Read and analyze local documents |

The agent can use multiple tools to solve compound queries.

## 📸 Application Screenshots

### Main Dashboard

<!-- ![Dashboard](screenshots/dashboard.png) -->

### General AI Conversation

<!-- ![General Chat](screenshots/general-chat.png) -->

### Document Question Answering

<!-- ![Document Q&A](screenshots/document-qa.png) -->

### Autonomous Tool Execution

<!-- ![Tool Agent](screenshots/tool-agent.png) -->

## 🧠 System Architecture

```mermaid
flowchart TD
    A[User Query] --> B[Streamlit Interface]
    B --> C{Assistant Mode}
    C --> D[General Chat]
    C --> E[Document Q&A]
    C --> F[Autonomous Agent]
    E <--> G[Hugging Face Embeddings and ChromaDB]
    F <--> H[Web Search / Calculator / File Reader]
    D --> I[Google Gemini LLM]
    E --> I
    F --> I
    I --> J[Real-Time Response Streaming]
    J --> B
    B <--> K[(SQLite Chat History)]
```

## 🛠️ Tools and Technologies

| Technology | Purpose |
|---|---|
| Python 3 | Backend programming |
| Streamlit | Interactive web interface |
| LangChain | RAG and autonomous agent framework |
| Google Gemini | Language model and response generation |
| Hugging Face | Local vector embeddings |
| Sentence Transformers | Semantic text representation |
| ChromaDB | Vector database |
| SQLite | Persistent conversation storage |
| DuckDuckGo | Real-time web search |
| PyPDF | PDF extraction |
| Python AST | Safe mathematical evaluation |
| Python-dotenv | Environment configuration |
| Git & GitHub | Version control |

## 📁 Project Structure

```text
nexus-ai-chatbot/
│
├── .streamlit/
│   └── config.toml
│
├── data/
│   ├── sample.txt
│   ├── chats.sqlite3
│   └── workspaces/
│
├── src/
│   ├── __init__.py
│   ├── llm.py
│   ├── storage.py
│   ├── rag.py
│   ├── calculator.py
│   └── agent.py
│
├── app.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

The SQLite database and document workspaces are
automatically generated during application usage.

## ⚙️ Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/trusha492/nexus-ai-chatbot.git
cd nexus-ai-chatbot
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Activate on Linux or macOS:

```bash
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a .env file in the project root.

```env
GOOGLE_API_KEY=your_gemini_api_key
GEMINI_MODEL=gemini-2.5-flash
```

Generate your Gemini API key from Google AI Studio:

https://aistudio.google.com/apikey

The model can be changed through the GEMINI_MODEL variable
if the configured model is unavailable.

Never commit your actual API key to GitHub.

### 5. Run the application

```bash
python -m streamlit run app.py
```

Open your browser and navigate to:

http://localhost:8501

## ⚡ Real-Time Streaming

Nexus AI uses LangChain's streaming interface to receive
partial responses from Gemini as they are generated.

Streamlit displays these response chunks progressively
using st.write_stream().

```python
for chunk in llm.stream(messages):
    text = extract_text(chunk)
    if text:
        yield text
```

This provides genuine real-time response streaming rather
than an artificial typing animation.

In Tool Agent mode, research and tool execution occur
before a separate streaming final-answer call.

## 💾 Conversation Memory

Nexus AI implements persistent conversation storage
with SQLite.

Users can:

- Create new conversations.
- Switch between previous conversations.
- Continue conversations after restarting the application.
- Ask context-aware follow-up questions.
- Clear conversation history.
- Download conversations as Markdown files.

Recent conversation messages are supplied to Gemini
to maintain conversational context.

## 🔍 RAG Pipeline

1. Upload documents.
2. Extract document text and metadata.
3. Split text into overlapping chunks.
4. Generate Hugging Face embeddings.
5. Store embeddings in ChromaDB.
6. Retrieve relevant document passages.
7. Generate answers using Gemini.
8. Display retrieved source references.

Embedding model:

sentence-transformers/all-MiniLM-L6-v2

## 💬 Example Queries

### General Chat

> Explain artificial intelligence in simple terms.

### Conversation Memory

> Can you explain that with a practical example?

### Document Q&A

> Summarize the uploaded research paper and cite
> the relevant pages.

### Mathematical Calculation

> Calculate 18% GST on 45000 and give the total amount.

### Multi-Tool Research

> Read sample.txt, calculate total and average monthly
> sales, and search the web for recent AI automation trends.

## 🔐 Security and Privacy

- API keys are managed through environment variables.
- Uploaded documents and local databases are excluded
  from Git tracking.
- File reading is restricted to the local workspace.
- Mathematical operations use a restricted AST evaluator.
- Individual documents have a 10 MB upload limit.
- External content is treated as untrusted data.

The application is intended for local, single-user
operation and is not an authenticated production service.

## ⚠️ Current Limitations

- Gemini API usage is subject to model availability
  and quota limits.
- Internet access is required for Gemini and web search.
- Scanned PDFs require additional OCR support.
- Conversation context is limited to recent messages.
- Generated answers and citations should be verified.
- Retrieved document content may be transmitted to Gemini.
- Uploaded documents and previous index snapshots may
  remain on local storage.
- Clearing chat history does not delete indexed documents.

## 🔮 Future Enhancements

- Voice-based interaction
- Multimodal image understanding
- User authentication
- Advanced document retrieval and reranking
- PDF research report generation
- Agent performance evaluation
- Docker containerization
- Cloud deployment

## 🎯 Learning Outcomes

This project demonstrates practical knowledge of:

- Full-Stack AI Application Development
- Generative AI
- Large Language Models
- Agentic AI
- Retrieval-Augmented Generation
- Vector Embeddings
- Semantic Search
- Function and Tool Calling
- Real-Time Token Streaming
- Conversation Memory
- Database Integration
- Session State Management
- Prompt Engineering
- Streamlit Development

## 👩‍💻 Author

**Trusha**

![Output](<Screenshot 2026-12-25 131505.png>)
![Output2](<Screenshot 2026-12-25 131505-1.png>)

## ⭐ Support

If you find this project useful, consider giving
the repository a star.

---

Built with Python, Streamlit, LangChain and Google Gemini.