# Fake News Detection System
## AI BASED FAKE NEWS DETECTION SYSTEM
An AI-powered web application built by **Team Human Error** that analyzes news articles for misinformation by combining fake-news keyword detection with real-time verification via the **Google Gemini API** and a **Flask** backend.

## Features

- **Article Input Interface:** Clean web form where users can paste any news article or headline for instant evaluation.
- **Fake News Keyword Screening:** Scans text for sensationalist phrasing, clickbait triggers, and linguistic patterns commonly found in fabricated news.
- **AI & Credible Source Verification:** Uses the **Google Gemini API** to cross-check claims against credible reporting and assess overall factual validity.
- **Clear Verdict & Explanation:** Displays whether the article appears credible or misleading along with key reasoning behind the result.

## Tech Stack

- **Backend:** Python, Flask (Flask API)
- **AI / Verification Engine:** Google Gemini API (``)
- **Frontend:** HTML, CSS, JavaScript

## Project Structure

```text
Fake-News-Detection-System/
├── app.py                  # Flask server, API routes, and Gemini integration
└── README.md               # more changes after frontend and backend fully prepared
```

```bash
python app.py
```


## How It Works

1. **User Input:** The user enters a news article into the web interface and submits it to the Flask API.
2. **Keyword Analysis:** The backend checks the text for high-risk keywords and sensationalist patterns typically associated with fake news.
3. **Gemini Fact Verification:** The article is sent to the Google Gemini API to evaluate factual consistency and verify claims against credible sources.
4. **Result Output:** The combined assessment is returned via the Flask API and displayed on the webpage.

## Team

- **Team Human Error**

## Disclaimer

This tool is built as an AI-assisted verification aid. Always cross-check critical or breaking news with established primary news organizations and official sources.
