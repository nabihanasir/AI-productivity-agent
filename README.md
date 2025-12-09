# Productivity AI Agent

An AI-powered chatbot to boost employee productivity, built with FastAPI and Google Gemini.

## Features

- **Task Management**: Organize, prioritize, and break down tasks
- **Time Management**: Time-blocking strategies and schedule optimization
- **Email Drafting**: Compose professional emails and responses
- **Meeting Preparation**: Create agendas and action items
- **Document Summarization**: Condense documents into key points
- **Brainstorming**: Generate ideas and creative solutions
- **Goal Setting**: SMART goals and progress tracking
- **Work-Life Balance**: Tips for healthy boundaries
- **Real-time Streaming**: See AI responses as they're generated
- **Dark Theme UI**: Modern, responsive chat interface

## Quick Start

### 1. Get a Free API Key

Get your free Google Gemini API key from: https://makersuite.google.com/app/apikey

### 2. Install Dependencies

```bash
cd productivity-ai-agent
python -m venv .venv
.venv\Scripts\activate  # Windows
# source .venv/bin/activate  # macOS/Linux
pip install -r requirements.txt
```

### 3. Configure Environment

Create a `.env` file:

```
GOOGLE_API_KEY=your_actual_api_key_here
```

### 4. Run the Application

```bash
uvicorn main:app --reload
```

### 5. Open the Chat Interface

Visit: http://localhost:8000

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | Chat interface (HTML) |
| `/chat` | POST | Send message, get full response |
| `/chat/stream` | POST | Send message, get streaming response |
| `/health` | GET | Health check |

## API Usage Example

```python
import requests

response = requests.post("http://localhost:8000/chat", json={
    "message": "Help me prioritize my tasks for today",
    "history": []
})

print(response.json()["response"])
```

## Tech Stack

- **Backend**: FastAPI (Python 3.12)
- **LLM**: Google Gemini 2.0 Flash
- **Frontend**: Vanilla JS with marked.js for markdown
- **Styling**: Custom CSS with dark theme

## Project Structure

```
productivity-ai-agent/
├── main.py              # FastAPI application
├── requirements.txt     # Python dependencies
├── .env                 # Your API key (create this)
├── bg.jpg               # Background image
├── README.md            # This file
├── docs/                # AI-Assisted Development Documentation
│   ├── 1_PROJECT_PLANNING.md    # Requirements, user stories, use cases
│   ├── 2_SYSTEM_DESIGN.md       # Architecture, UI/UX, workflows
│   ├── 3_IMPLEMENTATION.md      # AI prompts and code snippets
│   ├── 4_TESTING.md             # Unit tests, bug detection
│   └── 5_DOCUMENTATION.md       # API docs, user manual
└── tests/               # Unit tests
    └── test_main.py
```

## Running Tests

```bash
pip install pytest
pytest tests/test_main.py -v
```

## AI-Assisted Development

This project demonstrates AI usage across all SDLC phases:

| Phase | Documentation | AI Contribution |
|-------|---------------|-----------------|
| **1. Planning** | [1_PROJECT_PLANNING.md](docs/1_PROJECT_PLANNING.md) | Requirements, user stories, use cases, acceptance criteria |
| **2. Design** | [2_SYSTEM_DESIGN.md](docs/2_SYSTEM_DESIGN.md) | Architecture diagrams, UI/UX design, data flow, workflows |
| **3. Implementation** | [3_IMPLEMENTATION.md](docs/3_IMPLEMENTATION.md) | Code generation, debugging assistance |
| **4. Testing** | [4_TESTING.md](docs/4_TESTING.md) | Unit tests, test cases, bug detection |
| **5. Documentation** | [5_DOCUMENTATION.md](docs/5_DOCUMENTATION.md) | README, API docs, user manual |

### AI Tools Used

- **Claude AI** - Code generation, documentation, debugging
- **Google Gemini** - AI backend for productivity assistance

## Free Tier Limits (Gemini)

- 15 requests per minute
- 1 million tokens per minute
- 1,500 requests per day

## Customization

### Modify the AI Personality

Edit the `SYSTEM_PROMPT` variable in `main.py` to customize the AI's behavior and capabilities.

### Add New Features

The modular design makes it easy to add:
- User authentication
- Chat history persistence (add a database)
- File upload for document summarization
- Integration with calendar APIs
- Team collaboration features

## License

MIT
