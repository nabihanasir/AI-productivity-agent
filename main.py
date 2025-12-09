import os
from fastapi import FastAPI, Request, HTTPException, UploadFile, File
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from typing import List, Optional
import google.generativeai as genai
from dotenv import load_dotenv
import json
import asyncio
import PyPDF2
import docx
import io

load_dotenv()

app = FastAPI(title="Productivity AI Agent", description="AI-powered employee productivity assistant")

# Mount static files for background image
app.mount("/static", StaticFiles(directory="."), name="static")

# Configure Gemini
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
if GOOGLE_API_KEY:
    genai.configure(api_key=GOOGLE_API_KEY)

# System prompt for productivity assistant
SYSTEM_PROMPT = """You are an AI productivity assistant designed to help employees work more efficiently. Your capabilities include:

1. **Task Management**: Help organize, prioritize, and break down tasks
2. **Time Management**: Suggest time-blocking strategies, pomodoro techniques, and schedule optimization
3. **Email Drafting**: Help compose professional emails, responses, and follow-ups
4. **Meeting Preparation**: Create agendas, summarize discussion points, and generate action items
5. **Document Summarization**: Condense long documents into key points
6. **Brainstorming**: Generate ideas and help with creative problem-solving
7. **Goal Setting**: Help set SMART goals and track progress
8. **Work-Life Balance**: Provide tips for maintaining healthy boundaries

Always be:
- Concise and actionable in your responses
- Professional yet friendly
- Proactive in suggesting productivity improvements
- Specific with examples when helpful

Format your responses clearly with bullet points, numbered lists, or headers when appropriate."""


class Message(BaseModel):
    role: str  # "user" or "assistant"
    content: str


class ChatRequest(BaseModel):
    message: str
    history: Optional[List[Message]] = []


class ChatResponse(BaseModel):
    response: str


# In-memory session storage (use Redis/DB in production)
sessions = {}


def get_gemini_model():
    """Get the Gemini model instance."""
    return genai.GenerativeModel(model_name="gemini-2.5-flash")


def format_history_for_gemini(history: List[Message]):
    """Convert chat history to Gemini format."""
    gemini_history = []
    for msg in history:
        role = "user" if msg.role == "user" else "model"
        gemini_history.append({
            "role": role,
            "parts": [msg.content]
        })
    return gemini_history


def prepend_system_prompt(message: str) -> str:
    """Prepend system prompt for older API versions."""
    return f"{SYSTEM_PROMPT}\n\nUser request: {message}"


@app.get("/", response_class=HTMLResponse)
async def root(request: Request):
    """Serve the chat interface."""
    return HTMLResponse(content=get_chat_html(), status_code=200)


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Handle chat messages and return AI response."""
    if not GOOGLE_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="API key not configured. Please set GOOGLE_API_KEY in .env file"
        )

    try:
        model = get_gemini_model()

        # Start chat with history
        gemini_history = format_history_for_gemini(request.history)
        chat_session = model.start_chat(history=gemini_history)

        # Prepend system prompt if no history (first message)
        message = request.message
        if not request.history:
            message = prepend_system_prompt(message)

        # Send message and get response
        response = chat_session.send_message(message)

        return ChatResponse(response=response.text)

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """Handle chat messages with streaming response."""
    if not GOOGLE_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="API key not configured. Please set GOOGLE_API_KEY in .env file"
        )

    async def generate():
        try:
            model = get_gemini_model()
            gemini_history = format_history_for_gemini(request.history)
            chat_session = model.start_chat(history=gemini_history)

            # Prepend system prompt if no history (first message)
            message = request.message
            if not request.history:
                message = prepend_system_prompt(message)

            response = chat_session.send_message(message, stream=True)

            for chunk in response:
                if chunk.text:
                    yield f"data: {json.dumps({'content': chunk.text})}\n\n"
                    await asyncio.sleep(0.01)

            yield "data: [DONE]\n\n"

        except Exception as e:
            yield f"data: {json.dumps({'error': str(e)})}\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        }
    )


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "api_configured": bool(GOOGLE_API_KEY)
    }


def extract_text_from_file(file_content: bytes, filename: str) -> str:
    """Extract text from various file types."""
    ext = filename.lower().split('.')[-1]

    if ext == 'txt':
        return file_content.decode('utf-8')

    elif ext == 'pdf':
        pdf_reader = PyPDF2.PdfReader(io.BytesIO(file_content))
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text() + "\n"
        return text

    elif ext == 'docx':
        doc = docx.Document(io.BytesIO(file_content))
        text = "\n".join([para.text for para in doc.paragraphs])
        return text

    else:
        raise ValueError(f"Unsupported file type: {ext}")


@app.post("/upload")
async def upload_file(file: UploadFile = File(...)):
    """Upload a file and get AI summary."""
    if not GOOGLE_API_KEY:
        raise HTTPException(
            status_code=500,
            detail="API key not configured. Please set GOOGLE_API_KEY in .env file"
        )

    allowed_extensions = ['txt', 'pdf', 'docx']
    ext = file.filename.lower().split('.')[-1]

    if ext not in allowed_extensions:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type. Allowed: {', '.join(allowed_extensions)}"
        )

    try:
        content = await file.read()
        text = extract_text_from_file(content, file.filename)

        if not text.strip():
            raise HTTPException(status_code=400, detail="Could not extract text from file")

        # Limit text length to avoid token limits
        max_chars = 30000
        if len(text) > max_chars:
            text = text[:max_chars] + "\n\n[Document truncated due to length...]"

        model = get_gemini_model()
        prompt = f"""{SYSTEM_PROMPT}

Please summarize the following document. Provide:
1. A brief overview (2-3 sentences)
2. Key points (bullet points)
3. Action items or recommendations (if applicable)

Document content:
{text}"""

        response = model.generate_content(prompt)
        return {"summary": response.text, "filename": file.filename}

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


def get_chat_html():
    """Return the chat interface HTML."""
    return '''<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Productivity AI Agent</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&family=Outfit:wght@400;500;600;700&display=swap" rel="stylesheet">
    <style>
        @font-face {
            font-family: 'Winter Sans';
            src: local('Winter Sans'), local('Outfit');
            font-weight: normal;
        }
    </style>
    <link rel="stylesheet" href="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/styles/github-dark.min.css">
    <script src="https://cdnjs.cloudflare.com/ajax/libs/highlight.js/11.9.0/highlight.min.js"></script>
    <script src="https://cdnjs.cloudflare.com/ajax/libs/marked/11.1.1/marked.min.js"></script>
    <style>
        * {
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }

        /* Modern Scrollbar */
        ::-webkit-scrollbar {
            width: 8px;
            height: 8px;
        }

        ::-webkit-scrollbar-track {
            background: rgba(255, 255, 255, 0.05);
            border-radius: 10px;
        }

        ::-webkit-scrollbar-thumb {
            background: linear-gradient(135deg, #F80195 0%, #F80195 100%);
            border-radius: 10px;
        }

        ::-webkit-scrollbar-thumb:hover {
            background: linear-gradient(135deg, #F80195 0%, #F80195 100%);
        }

        * {
            scrollbar-width: thin;
            scrollbar-color: #F80195 rgba(255, 255, 255, 0.05);
        }

        body {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
            background: url('/static/bg.jpeg') center/cover no-repeat fixed;
            min-height: 100vh;
            color: #ffffff;
        }

        body::before {
            content: '';
            position: fixed;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            background: rgba(0, 0, 0, 0.85);
            z-index: -1;
        }

        .container {
            max-width: 900px;
            margin: 0 auto;
            height: 100vh;
            display: flex;
            flex-direction: column;
        }

        header {
            padding: 20px;
            text-align: center;
            border-bottom: 1px solid rgba(255,255,255,0.1);
        }

        header h1 {
            font-size: 1.5rem;
            font-weight: 600;
            background: linear-gradient(90deg, #F80195 0%, #F80195 100%);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            background-clip: text;
        }

        header p {
            color: #888;
            font-size: 0.875rem;
            margin-top: 5px;
        }

        .chat-container {
            flex: 1;
            overflow-y: auto;
            padding: 20px;
            scroll-behavior: smooth;
        }

        .welcome-message {
            text-align: center;
            padding: 40px 20px;
            color: #888;
        }

        .welcome-message h2 {
            font-size: 1.25rem;
            margin-bottom: 15px;
            color: #a0a0a0;
        }

        .suggestions {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 10px;
            margin-top: 20px;
        }

        .suggestion {
            background: rgba(255,255,255,0.05);
            border: 1px solid rgba(255,255,255,0.1);
            border-radius: 12px;
            padding: 15px;
            cursor: pointer;
            transition: all 0.2s;
            text-align: left;
        }

        .suggestion:hover {
            background: rgba(255,255,255,0.1);
            border-color: rgba(248, 1, 149, 0.5);
        }

        .suggestion-title {
            font-weight: 500;
            font-size: 0.875rem;
            color: #e0e0e0;
        }

        .suggestion-desc {
            font-size: 0.75rem;
            color: #888;
            margin-top: 5px;
        }

        .message {
            display: flex;
            gap: 15px;
            margin-bottom: 20px;
            animation: fadeIn 0.3s ease;
        }

        @keyframes fadeIn {
            from { opacity: 0; transform: translateY(10px); }
            to { opacity: 1; transform: translateY(0); }
        }

        .message-avatar {
            width: 36px;
            height: 36px;
            border-radius: 8px;
            display: flex;
            align-items: center;
            justify-content: center;
            font-weight: 600;
            font-size: 0.875rem;
            flex-shrink: 0;
        }

        .user .message-avatar {
            background: linear-gradient(135deg, #F80195 0%, #F80195 100%);
        }

        .assistant .message-avatar {
            background: linear-gradient(135deg, #11998e 0%, #38ef7d 100%);
        }

        .message-content {
            flex: 1;
            line-height: 1.6;
        }

        .message-content p {
            margin-bottom: 10px;
        }

        .message-content p:last-child {
            margin-bottom: 0;
        }

        .message-content ul, .message-content ol {
            margin: 10px 0;
            padding-left: 20px;
        }

        .message-content li {
            margin: 5px 0;
        }

        .message-content code {
            background: rgba(0,0,0,0.3);
            padding: 2px 6px;
            border-radius: 4px;
            font-family: 'Fira Code', monospace;
            font-size: 0.875em;
        }

        .message-content pre {
            background: #1e1e1e;
            border-radius: 8px;
            padding: 15px;
            overflow-x: auto;
            margin: 10px 0;
        }

        .message-content pre code {
            background: none;
            padding: 0;
        }

        .message-content h1, .message-content h2, .message-content h3 {
            margin: 15px 0 10px 0;
            color: #fff;
        }

        .message-content strong {
            color: #fff;
        }

        .input-container {
            padding: 20px;
            border-top: 1px solid rgba(255,255,255,0.1);
            background: rgba(0,0,0,0.2);
        }

        .input-wrapper {
            display: flex;
            gap: 10px;
            background: rgba(255,255,255,0.05);
            border: 1px solid rgba(255,255,255,0.1);
            border-radius: 16px;
            padding: 10px 15px;
            transition: border-color 0.2s;
        }

        .input-wrapper:focus-within {
            border-color: rgba(248, 1, 149, 0.5);
        }

        #message-input {
            flex: 1;
            background: none;
            border: none;
            color: #e0e0e0;
            font-size: 1rem;
            font-family: inherit;
            resize: none;
            max-height: 150px;
            outline: none;
        }

        #message-input::placeholder {
            color: #666;
        }

        #send-button {
            background: linear-gradient(135deg, #F80195 0%, #F80195 100%);
            border: none;
            border-radius: 10px;
            width: 40px;
            height: 40px;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            transition: opacity 0.2s, transform 0.2s;
        }

        #send-button:hover {
            opacity: 0.9;
            transform: scale(1.05);
        }

        #send-button:disabled {
            opacity: 0.5;
            cursor: not-allowed;
            transform: none;
        }

        #send-button svg {
            width: 20px;
            height: 20px;
            fill: white;
        }

        #upload-button {
            background: transparent;
            border: 2px solid rgba(255, 255, 255, 0.5);
            border-radius: 10px;
            width: 40px;
            height: 40px;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            transition: all 0.2s;
        }

        #upload-button:hover {
            border-color: white;
            background: rgba(255, 255, 255, 0.1);
            transform: scale(1.05);
        }

        #upload-button:disabled {
            opacity: 0.5;
            cursor: not-allowed;
            transform: none;
        }

        #upload-button svg {
            width: 20px;
            height: 20px;
            fill: none;
            stroke: white;
            stroke-width: 2;
        }

        .file-info {
            display: flex;
            align-items: center;
            gap: 8px;
            padding: 8px 12px;
            background: rgba(255, 255, 255, 0.1);
            border: 1px solid rgba(255, 255, 255, 0.3);
            border-radius: 8px;
            margin-bottom: 10px;
            font-size: 0.875rem;
        }

        .file-info .filename {
            flex: 1;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
        }

        .file-info .remove-file {
            cursor: pointer;
            color: #ff5252;
            font-weight: bold;
        }

        .typing-indicator {
            display: flex;
            gap: 5px;
            padding: 10px 0;
        }

        .typing-indicator span {
            width: 8px;
            height: 8px;
            background: #F80195;
            border-radius: 50%;
            animation: bounce 1.4s infinite ease-in-out;
        }

        .typing-indicator span:nth-child(1) { animation-delay: -0.32s; }
        .typing-indicator span:nth-child(2) { animation-delay: -0.16s; }

        @keyframes bounce {
            0%, 80%, 100% { transform: scale(0); }
            40% { transform: scale(1); }
        }

        .error-message {
            background: rgba(255, 82, 82, 0.1);
            border: 1px solid rgba(255, 82, 82, 0.3);
            color: #ff5252;
            padding: 15px;
            border-radius: 8px;
            margin: 10px 0;
        }

        /* Welcome Screen */
        .welcome-screen {
            position: fixed;
            top: 0;
            left: 0;
            width: 100%;
            height: 100vh;
            background: url('/static/bg.jpeg') center/cover no-repeat fixed;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            z-index: 1000;
            transition: transform 0.8s cubic-bezier(0.4, 0, 0.2, 1);
        }

        .welcome-screen.hidden {
            transform: translateY(-100%);
        }

        .welcome-screen h1 {
            font-family: 'Winter Sans', 'Outfit', sans-serif;
            font-size: 4rem;
            font-weight: 600;
            color: #ffffff;
            margin-bottom: 40px;
            text-shadow: 2px 2px 10px rgba(0,0,0,0.3);
        }

        .start-btn {
            background: linear-gradient(135deg, #F80195 0%, #F80195 100%);
            border: none;
            border-radius: 50px;
            padding: 18px 50px;
            font-size: 1.2rem;
            font-weight: 600;
            color: white;
            cursor: pointer;
            transition: transform 0.3s, box-shadow 0.3s;
            box-shadow: 0 10px 30px rgba(248, 1, 149, 0.4);
        }

        .start-btn:hover {
            transform: scale(1.05);
            box-shadow: 0 15px 40px rgba(248, 1, 149, 0.5);
        }

        .main-app {
            position: relative;
            z-index: 1;
        }
    </style>
</head>
<body>
    <!-- Welcome Screen -->
    <div class="welcome-screen" id="welcome-screen">
        <h1>Hi User</h1>
        <button class="start-btn" onclick="startApp()">Start Productivity</button>
    </div>

    <!-- Main App -->
    <div class="main-app">
    <div class="container">
        <header>
            <h1>Productivity AI Agent</h1>
            <p>Your intelligent assistant for workplace productivity</p>
        </header>

        <div class="chat-container" id="chat-container">
            <div class="welcome-message" id="welcome">
                <h2>How can I help you be more productive today?</h2>
                <p>I can help with task management, emails, meeting prep, and more.</p>
                <div class="suggestions">
                    <div class="suggestion" onclick="sendSuggestion('Help me prioritize my tasks for today. I have: respond to emails, finish quarterly report, prepare for team meeting, and review project proposals.')">
                        <div class="suggestion-title">Prioritize Tasks</div>
                        <div class="suggestion-desc">Get help organizing your to-do list</div>
                    </div>
                    <div class="suggestion" onclick="sendSuggestion('Draft a professional email to my manager requesting time off next week.')">
                        <div class="suggestion-title">Draft Email</div>
                        <div class="suggestion-desc">Compose professional emails quickly</div>
                    </div>
                    <div class="suggestion" onclick="sendSuggestion('Create a meeting agenda for a project kickoff meeting with 5 team members.')">
                        <div class="suggestion-title">Meeting Agenda</div>
                        <div class="suggestion-desc">Prepare structured meeting plans</div>
                    </div>
                    <div class="suggestion" onclick="sendSuggestion('Suggest a daily schedule using time-blocking for maximum productivity.')">
                        <div class="suggestion-title">Time Management</div>
                        <div class="suggestion-desc">Optimize your daily schedule</div>
                    </div>
                    <div class="suggestion" onclick="document.getElementById('file-input').click()">
                        <div class="suggestion-title">Summarize Document</div>
                        <div class="suggestion-desc">Upload PDF, DOCX, or TXT files</div>
                    </div>
                </div>
            </div>
        </div>

        <div class="input-container">
            <div id="file-info-container"></div>
            <div class="input-wrapper">
                <input type="file" id="file-input" accept=".txt,.pdf,.docx" style="display: none;" onchange="handleFileSelect(event)">
                <button id="upload-button" onclick="document.getElementById('file-input').click()" title="Upload file to summarize">
                    <svg viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg" fill="none" stroke="currentColor" stroke-width="2">
                        <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
                        <polyline points="14 2 14 8 20 8"/>
                        <line x1="12" y1="18" x2="12" y2="12"/>
                        <polyline points="9 15 12 12 15 15"/>
                    </svg>
                </button>
                <textarea
                    id="message-input"
                    placeholder="Ask me anything about productivity..."
                    rows="1"
                    onkeydown="handleKeyDown(event)"
                ></textarea>
                <button id="send-button" onclick="sendMessage()">
                    <svg viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
                        <path d="M2.01 21L23 12 2.01 3 2 10l15 2-15 2z"/>
                    </svg>
                </button>
            </div>
        </div>
    </div>
    </div>

    <script>
        marked.setOptions({
            highlight: function(code, lang) {
                if (lang && hljs.getLanguage(lang)) {
                    return hljs.highlight(code, { language: lang }).value;
                }
                return hljs.highlightAuto(code).value;
            },
            breaks: true
        });

        let chatHistory = [];
        let isStreaming = false;
        let selectedFile = null;

        const chatContainer = document.getElementById('chat-container');
        const messageInput = document.getElementById('message-input');
        const sendButton = document.getElementById('send-button');
        const uploadButton = document.getElementById('upload-button');
        const fileInput = document.getElementById('file-input');
        const fileInfoContainer = document.getElementById('file-info-container');
        const welcome = document.getElementById('welcome');

        // Auto-resize textarea
        messageInput.addEventListener('input', function() {
            this.style.height = 'auto';
            this.style.height = Math.min(this.scrollHeight, 150) + 'px';
        });

        function handleKeyDown(event) {
            if (event.key === 'Enter' && !event.shiftKey) {
                event.preventDefault();
                sendMessage();
            }
        }

        function sendSuggestion(text) {
            messageInput.value = text;
            sendMessage();
        }

        function addMessage(role, content) {
            if (welcome) {
                welcome.style.display = 'none';
            }

            const messageDiv = document.createElement('div');
            messageDiv.className = `message ${role}`;

            const avatar = role === 'user' ? 'You' : 'AI';

            messageDiv.innerHTML = `
                <div class="message-avatar">${avatar}</div>
                <div class="message-content">${role === 'user' ? escapeHtml(content) : marked.parse(content)}</div>
            `;

            chatContainer.appendChild(messageDiv);
            chatContainer.scrollTop = chatContainer.scrollHeight;

            return messageDiv;
        }

        function escapeHtml(text) {
            const div = document.createElement('div');
            div.textContent = text;
            return div.innerHTML;
        }

        function showTypingIndicator() {
            const indicator = document.createElement('div');
            indicator.className = 'message assistant';
            indicator.id = 'typing-indicator';
            indicator.innerHTML = `
                <div class="message-avatar">AI</div>
                <div class="message-content">
                    <div class="typing-indicator">
                        <span></span>
                        <span></span>
                        <span></span>
                    </div>
                </div>
            `;
            chatContainer.appendChild(indicator);
            chatContainer.scrollTop = chatContainer.scrollHeight;
        }

        function removeTypingIndicator() {
            const indicator = document.getElementById('typing-indicator');
            if (indicator) {
                indicator.remove();
            }
        }

        async function sendMessage() {
            const message = messageInput.value.trim();
            if (!message || isStreaming) return;

            isStreaming = true;
            sendButton.disabled = true;
            messageInput.value = '';
            messageInput.style.height = 'auto';

            // Add user message
            addMessage('user', message);
            chatHistory.push({ role: 'user', content: message });

            showTypingIndicator();

            try {
                // Use streaming endpoint
                const response = await fetch('/chat/stream', {
                    method: 'POST',
                    headers: {
                        'Content-Type': 'application/json',
                    },
                    body: JSON.stringify({
                        message: message,
                        history: chatHistory.slice(0, -1)
                    }),
                });

                removeTypingIndicator();

                if (!response.ok) {
                    throw new Error('Failed to get response');
                }

                const reader = response.body.getReader();
                const decoder = new TextDecoder();
                let assistantMessage = '';
                let messageDiv = null;

                while (true) {
                    const { done, value } = await reader.read();
                    if (done) break;

                    const chunk = decoder.decode(value);
                    const lines = chunk.split('\\n');

                    for (const line of lines) {
                        if (line.startsWith('data: ')) {
                            const data = line.slice(6);
                            if (data === '[DONE]') continue;

                            try {
                                const parsed = JSON.parse(data);
                                if (parsed.error) {
                                    throw new Error(parsed.error);
                                }
                                if (parsed.content) {
                                    assistantMessage += parsed.content;

                                    if (!messageDiv) {
                                        messageDiv = addMessage('assistant', assistantMessage);
                                    } else {
                                        const contentDiv = messageDiv.querySelector('.message-content');
                                        contentDiv.innerHTML = marked.parse(assistantMessage);
                                    }
                                    chatContainer.scrollTop = chatContainer.scrollHeight;
                                }
                            } catch (e) {
                                // Skip invalid JSON
                            }
                        }
                    }
                }

                chatHistory.push({ role: 'assistant', content: assistantMessage });

                // Apply syntax highlighting to code blocks
                document.querySelectorAll('pre code').forEach((block) => {
                    hljs.highlightElement(block);
                });

            } catch (error) {
                removeTypingIndicator();
                const errorDiv = document.createElement('div');
                errorDiv.className = 'error-message';
                errorDiv.textContent = `Error: ${error.message}. Please check your API key configuration.`;
                chatContainer.appendChild(errorDiv);
            }

            isStreaming = false;
            sendButton.disabled = false;
            messageInput.focus();
        }

        function handleFileSelect(event) {
            const file = event.target.files[0];
            if (!file) return;

            const allowedTypes = ['txt', 'pdf', 'docx'];
            const ext = file.name.split('.').pop().toLowerCase();

            if (!allowedTypes.includes(ext)) {
                alert('Unsupported file type. Please upload .txt, .pdf, or .docx files.');
                fileInput.value = '';
                return;
            }

            selectedFile = file;
            showFileInfo(file.name);
        }

        function showFileInfo(filename) {
            fileInfoContainer.innerHTML = `
                <div class="file-info">
                    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="white" stroke-width="2">
                        <path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>
                        <polyline points="14 2 14 8 20 8"/>
                    </svg>
                    <span class="filename">${escapeHtml(filename)}</span>
                    <span class="remove-file" onclick="removeFile()">x</span>
                </div>
            `;
        }

        function removeFile() {
            selectedFile = null;
            fileInput.value = '';
            fileInfoContainer.innerHTML = '';
        }

        async function uploadFile() {
            if (!selectedFile || isStreaming) return;

            isStreaming = true;
            sendButton.disabled = true;
            uploadButton.disabled = true;

            const fileToUpload = selectedFile;
            const filename = fileToUpload.name;

            addMessage('user', `Summarize file: ${filename}`);
            chatHistory.push({ role: 'user', content: `Summarize file: ${filename}` });

            removeFile();
            showTypingIndicator();

            try {
                const formData = new FormData();
                formData.append('file', fileToUpload);

                const response = await fetch('/upload', {
                    method: 'POST',
                    body: formData
                });

                removeTypingIndicator();

                if (!response.ok) {
                    const error = await response.json();
                    throw new Error(error.detail || 'Upload failed');
                }

                const data = await response.json();
                addMessage('assistant', data.summary);
                chatHistory.push({ role: 'assistant', content: data.summary });

                document.querySelectorAll('pre code').forEach((block) => {
                    hljs.highlightElement(block);
                });

            } catch (error) {
                removeTypingIndicator();
                const errorDiv = document.createElement('div');
                errorDiv.className = 'error-message';
                errorDiv.textContent = `Error: ${error.message}`;
                chatContainer.appendChild(errorDiv);
            }

            selectedFile = null;
            isStreaming = false;
            sendButton.disabled = false;
            uploadButton.disabled = false;
        }

        // Override sendMessage to handle file uploads
        const originalSendMessage = sendMessage;
        sendMessage = async function() {
            if (selectedFile) {
                await uploadFile();
            } else {
                await originalSendMessage();
            }
        };

        // Welcome screen transition
        function startApp() {
            const welcomeScreen = document.getElementById('welcome-screen');
            welcomeScreen.classList.add('hidden');
        }
    </script>
</body>
</html>'''


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
