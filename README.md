# AI Chatbot

This is a Python-based AI chatbot project with both command-line and web app support. The chatbot uses document-based retrieval with a FAISS index to answer user queries from local files/documents.

## Features

* AI chatbot built using Python
* Command-line chatbot interface
* Web-based chatbot interface
* Document-based question answering
* FAISS vector index for fast similarity search
* Environment variable support for API keys

## Project Structure

```text
ai-chatbot/
│
├── chatbot.py          # Main chatbot logic
├── cli_app.py          # Command-line chatbot app
├── web_app.py          # Web chatbot app
├── requirements.txt    # Python dependencies
├── .env.example        # Example environment variable file
├── .gitignore          # Files ignored by Git
├── docs/               # Documents used by the chatbot
└── faiss_index/        # FAISS vector index files
```

## How to Run the Project

### 1. Clone the repository

```bash
git clone https://github.com/bipashadeka01-pixel/ai-chatbot.git
cd ai-chatbot
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Create a `.env` file

Create a `.env` file in the project folder and add your API key:

```text
API_KEY=your_api_key_here
```

Do not upload your real `.env` file to GitHub.

### 4. Run the command-line chatbot

```bash
python cli_app.py
```

### 5. Run the web app

```bash
python web_app.py
```

## Technologies Used

* Python
* FAISS
* Vector search
* AI API integration
* Command-line interface
* Web app interface

## Author

Bipasha Deka
GitHub: [bipashadeka01-pixel](https://github.com/bipashadeka01-pixel)
