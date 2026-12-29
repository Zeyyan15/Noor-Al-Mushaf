# Noor Al Mushaf | نور المصحف

### AI-Powered Quran Recitation, Learning and Study Platform

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![React](https://img.shields.io/badge/React-20232A?style=flat-square&logo=react)
![TypeScript](https://img.shields.io/badge/TypeScript-3178C6?style=flat-square&logo=typescript&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=flat-square&logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![SQLite](https://img.shields.io/badge/SQLite-003B57?style=flat-square&logo=sqlite&logoColor=white)

---

## Overview

**Noor Al Mushaf** is an AI-powered Quran learning and recitation assistance platform designed to provide an interactive, accessible, and personalized Quran learning experience.

The platform integrates artificial intelligence, automatic speech recognition, natural language processing, and modern web technologies to assist users in reading, reciting, understanding, and memorizing the Holy Quran.

Through real-time recitation tracking, Arabic speech transcription, Urdu voice commands, interactive Quran reading, Tajweed learning, and personalized study tools, Noor Al Mushaf brings multiple Quran learning capabilities together within a unified digital platform.

---

## Problem Statement

Traditional digital Quran applications primarily focus on reading, listening, and accessing translations. Many provide limited interactive assistance for users who wish to improve their recitation, track their learning progress, or navigate the Quran using natural voice commands.

Noor Al Mushaf addresses these limitations by integrating AI-assisted recitation analysis, interactive learning tools, voice-based navigation, and personalized study features into a single platform.

---

## Project Objectives

- Develop an intelligent and interactive Quran learning platform.
- Provide real-time Arabic speech recognition during Quran recitation.
- Assist users in tracking their recitation against Quranic text.
- Support Urdu voice-based Quran navigation.
- Facilitate Quran memorization and structured practice.
- Provide accessible Quran and Hadith study resources.
- Offer an intuitive and responsive user interface.
- Maintain personalized learning progress through persistent storage.

---

## Key Features

### 1. Interactive Quran Reader

- Access to all 114 Surahs of the Holy Quran.
- Arabic Quranic text with structured Ayah navigation.
- Surah and Ayah selection.
- Interactive reading experience.
- Integrated Quran study and learning tools.
- Audio playback synchronized with the selected Ayah.

### 2. AI-Powered Live Recitation

- Real-time microphone-based Arabic speech recognition.
- Live transcription of user recitation.
- Recitation tracking against the selected Quranic passage.
- Visual indicators for recitation progress.
- AI-assisted comparison between recognized speech and reference text.
- Interactive feedback to support recitation practice.

### 3. Recitation Feedback

- Surah and Ayah selection for targeted recitation practice.
- Analysis of recorded or live recitation.
- Comparison with reference Quranic text.
- Text-based recitation feedback.
- Identification of potential recitation mismatches.
- Support for repeated practice and improvement.

### 4. Urdu Voice Commands

The platform supports Urdu voice-based navigation, allowing users to interact with Quranic content through spoken commands.

Supported navigation includes commands for moving between Ayahs and navigating Quranic content.

Example commands:

- اگلی آیت — Next Ayah
- پچھلی آیت — Previous Ayah

Recognized navigation commands are designed to execute directly without requiring an additional manual confirmation button.

### 5. Tajweed Learning

- Introduction to Quranic pronunciation and Tajweed concepts.
- Interactive Tajweed learning resources.
- Recitation practice support.
- Tajweed self-assessment.
- Guidance for improving Quranic pronunciation.

The Tajweed module is intended as a learning aid and does not replace guidance from a qualified Quran teacher.

### 6. Voice Comparison

- Comparison between user recitation and reference recitation.
- Listening-based pronunciation practice.
- Reference audio playback.
- Repeated recitation exercises.

### 7. Quran Memorization and Practice

- Structured memorization exercises.
- Ayah-based practice.
- Repetition-based learning.
- Personalized learning progress.
- Memorization scheduling and revision support.

### 8. Quran and Hadith Lookup

- Quranic content retrieval.
- Hadith lookup and study assistance.
- Access to relevant Islamic learning resources.
- Integrated study tools within the application.

### 9. Quran Audio Playback

- Reference Quran recitations.
- Support for reciters including Mishary Rashid Alafasy and Mahmoud Khalil Al-Husary.
- Ayah-based audio playback.
- Integration with Quran reading and practice workflows.

### 10. Modern User Interface

- Dedicated landing page.
- Responsive application layout.
- Animated interface elements.
- Organized navigation between application modules.
- Interactive Quran reading and recitation components.
- Unified learning and study experience.

### 11. Personalized Learning Progress

- Persistent user learning data.
- Practice and memorization progress tracking.
- Local database storage.
- Support for structured learning sessions.

---

## Technology Stack

### Frontend

| Technology | Purpose |
|---|---|
| React | Component-based user interface development |
| TypeScript | Type-safe frontend application development |
| JavaScript | Client-side functionality and supporting scripts |
| HTML5 | Web application structure |
| CSS3 | Styling, animations and responsive layouts |
| Web Audio and Media APIs | Microphone access and audio interaction |

### Backend

| Technology | Purpose |
|---|---|
| Python | Backend development and AI integration |
| FastAPI | REST API development and application services |
| Pydantic | API schemas and data validation |
| SQLAlchemy | Database models and persistence |
| Alembic | Database migration management |
| SQLite | Local data storage and learning progress |

### Artificial Intelligence and Machine Learning

| Technology | Purpose |
|---|---|
| PyTorch | Neural network execution and model inference |
| Wav2Vec2 | Arabic automatic speech recognition |
| CTC | Speech-to-text decoding and sequence alignment |
| Automatic Speech Recognition | Conversion of spoken recitation into text |
| Natural Language Processing | Text processing and command interpretation |
| Sliding Window Processing | Incremental audio processing |
| Text Alignment | Recitation tracking and reference comparison |

### Development and Testing

| Technology | Purpose |
|---|---|
| Node.js | Frontend development environment |
| npm | JavaScript dependency management |
| Python Virtual Environment | Backend dependency isolation |
| Git | Version control |
| GitHub | Repository management and collaboration |
| Automated Testing | Frontend and backend functionality validation |

---

## Artificial Intelligence Methodology

### Automatic Speech Recognition

Noor Al Mushaf integrates a Wav2Vec2-based Arabic automatic speech recognition model to process spoken Arabic recitation.

The model converts incoming audio into text, which can subsequently be processed and compared with the selected Quranic passage.

The speech recognition pipeline includes:

1. Audio acquisition from the user's microphone.
2. Audio preprocessing.
3. Acoustic model inference.
4. CTC-based decoding.
5. Arabic text processing.
6. Reference text comparison.
7. Recitation tracking and feedback.

### Wav2Vec2

Wav2Vec2 is a deep learning architecture designed for speech representation learning and automatic speech recognition.

Within Noor Al Mushaf, it provides the acoustic recognition capability required to convert Arabic speech into textual representations.

### Connectionist Temporal Classification (CTC)

Connectionist Temporal Classification enables speech recognition systems to map variable-length audio sequences to textual output without requiring explicit frame-level alignment.

CTC-based decoding supports the conversion of acoustic model predictions into recognized Arabic text.

### Sliding Window Processing

Incoming audio can be processed through successive audio windows to support incremental speech recognition.

This approach enables the application to provide interim transcription and recitation tracking during an active recitation session.

### Recitation Alignment

Recognized Arabic text is processed and compared against the selected Quranic reference passage.

This supports:

- Recitation position tracking.
- Reference text comparison.
- Potential mismatch identification.
- Visual recitation progress.
- Interactive learning feedback.

### Voice Command Processing

Recognized Urdu commands are interpreted and mapped to supported application navigation actions.

This enables users to navigate Quranic content through natural spoken interaction.

---

## System Architecture

Noor Al Mushaf follows a modular client-server architecture that separates the user interface, backend application services, machine learning components, and persistent storage.

```mermaid
flowchart TD
    A[User] --> B[React and TypeScript Frontend]
    B --> C[Quran Reader and Study Tools]
    B --> D[Microphone and Audio Input]
    B --> E[FastAPI Backend]
    D --> E
    E --> F[AI Speech Recognition Services]
    F --> G[Wav2Vec2 Acoustic Model]
    G --> H[CTC Decoding]
    H --> I[Arabic Text Processing]
    I --> J[Recitation Alignment and Feedback]
    J --> B
    E --> K[Quran and Hadith Resources]
    E --> L[User and Study Services]
    L --> M[(SQLite Database)]
    K --> B
```

---

## Live Recitation Workflow

```mermaid
flowchart LR
    A[Select Surah and Ayah] --> B[Start Recitation]
    B --> C[Capture Audio]
    C --> D[Speech Recognition]
    D --> E[Arabic Transcription]
    E --> F[Reference Text Alignment]
    F --> G[Visual Tracking and Feedback]
```

The recitation workflow allows users to select a Quranic passage, begin reciting, receive live transcription, and interact with AI-assisted feedback.

---

## Urdu Voice Command Workflow

```mermaid
flowchart TD
    A[User Speaks Urdu Command] --> B[Speech Recognition]
    B --> C[Command Interpretation]
    C --> D[Navigation Action]
    D --> E[Update Quran Reader]
```

---

## Application Modules

| Module | Description |
|---|---|
| Landing Page | Introduction and access to platform features |
| Quran Reader | Interactive Quran reading and navigation |
| Live Recitation | Real-time Arabic transcription and tracking |
| Recitation Feedback | AI-assisted recitation comparison |
| Tajweed | Pronunciation learning and self-assessment |
| Urdu Commands | Voice-controlled Quran navigation |
| Voice Comparison | Reference and user recitation practice |
| Memorization | Structured Quran memorization exercises |
| Practice | Interactive Ayah-based learning |
| Lookup | Quran and Hadith resource retrieval |
| Settings | Application configuration and preferences |

---

## Project Structure

```text
Noor-Al-Mushaf/
│
├── backend/
│   ├── app/
│   │   ├── api/
│   │   │   └── v1/
│   │   ├── db/
│   │   ├── services/
│   │   └── main.py
│   ├── migrations/
│   └── tests/
│
├── frontend/
│   ├── src/
│   │   ├── api/
│   │   ├── live/
│   │   ├── reader/
│   │   ├── recitation/
│   │   ├── settings/
│   │   ├── shell/
│   │   ├── theme/
│   │   └── App.tsx
│   ├── package.json
│   └── prepare-study.mjs
│
├── ml/
│   ├── acoustic/
│   └── tracking/
│
├── scripts/
│   ├── check_recitation.py
│   ├── model_setup.py
│   └── run_local.py
│
├── docs/
├── Start-Noor.cmd
├── pyproject.toml
├── .gitignore
└── README.md
```

### Directory Responsibilities

- `frontend/` — User interface, Quran reader, recitation panels, study tools and application styling.
- `backend/` — REST APIs, application services, database management and recitation session handling.
- `ml/` — Acoustic model loading, speech recognition processing and recitation tracking.
- `scripts/` — Local execution, model setup and diagnostic utilities.
- `docs/` — Project documentation.
- `backend/tests/` — Backend functionality tests.
- `backend/migrations/` — Database schema migration files.

---

## Installation and Setup

### Prerequisites

Ensure that the following software is installed:

- Python
- Node.js and npm
- Git
- A modern web browser
- A working microphone for live recitation and voice commands

An internet connection may be required during initial dependency installation, model setup, and access to external audio or study resources.

### 1. Clone the Repository

```bash
git clone https://github.com/salehazahid05-blip/Noor-Al-Mushaf.git
cd Noor-Al-Mushaf
```

### 2. Create a Python Virtual Environment

```bash
python -m venv venv
```

Activate the virtual environment on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

On Linux or macOS:

```bash
source venv/bin/activate
```

### 3. Install Python Dependencies

The project defines its Python dependencies in `pyproject.toml`.

```bash
python -m pip install --upgrade pip
pip install -e .
```

### 4. Install Frontend Dependencies

```bash
cd frontend
npm install
cd ..
```

### 5. AI Model Setup

The repository includes a model setup utility for preparing the speech recognition model.

```bash
python scripts/model_setup.py
```

Initial model preparation may require additional download time and disk space.

### 6. Run the Application

The repository includes a local application launcher.

```bash
python scripts/run_local.py
```

Windows users can also use the provided launcher:

```powershell
.\Start-Noor.cmd
```

Follow the terminal output for application URLs and service startup information.

Allow microphone access in your browser when using live recitation or voice commands.

---

## Testing and Validation

The project includes automated tests covering frontend and backend functionality.

### Frontend Tests

Frontend tests cover areas including:

- Recitation controller behavior.
- Application navigation.
- Quran study tools.
- User interface logic.

### Backend Tests

Backend tests cover areas including:

- Study-related services.
- Application data handling.
- Local persistence.
- Backend functionality.

### Recitation Diagnostics

A dedicated diagnostic utility is available for checking recitation functionality.

```bash
python scripts/check_recitation.py
```

---

## Data Management

Noor Al Mushaf uses SQLite for local persistence and structured application data management.

The database supports application features such as:

- User-related learning information.
- Study progress.
- Memorization scheduling.
- Practice-related data.

Database models and migration files are maintained separately to support future schema updates.

---

## Design Principles

The platform is developed around the following principles:

- Accessibility
- User-centered design
- Modular architecture
- Interactive learning
- Responsible use of artificial intelligence
- Maintainability and extensibility
- Respectful presentation of Quranic content

---

## Applications

Noor Al Mushaf can support:

- Independent Quran learners.
- Students practicing Quran recitation.
- Individuals learning Arabic pronunciation.
- Users interested in Quran memorization.
- Quran teachers using supplementary digital learning tools.
- Urdu-speaking users seeking accessible Quran navigation.

---

## Current Limitations

- Speech recognition accuracy may vary depending on microphone quality, background noise, pronunciation and recitation style.
- AI-generated recitation feedback may not identify every pronunciation or Tajweed error.
- Some audio and study resources may require internet connectivity.
- Model inference performance depends on available hardware.
- AI-assisted feedback should not be treated as a substitute for qualified Quran instruction.

---

## Future Enhancements

- More advanced phoneme-level pronunciation assessment.
- Expanded automatic Tajweed error detection.
- Improved recognition across different recitation styles.
- Additional multilingual voice commands.
- More detailed learning analytics.
- Adaptive memorization recommendations.
- Mobile application development.
- Improved offline learning capabilities.
- Expanded accessibility features.

---

## Contribution Workflow

Contributions should be developed in separate feature branches and submitted through pull requests.

```bash
git checkout -b feature/your-feature
git add .
git commit -m "Describe your changes"
git push -u origin feature/your-feature
```

Contributors without direct repository access should fork the repository and submit a pull request from their fork.

Changes should be reviewed before being merged into the primary branch.

---

## Academic Purpose

Noor Al Mushaf is developed as an academic artificial intelligence and software engineering project exploring the application of modern speech recognition, natural language processing, and interactive web technologies to Quran learning.

The project demonstrates the integration of machine learning models, backend services, frontend development, database management, and human-computer interaction within a unified application.

---

## Acknowledgements

This project acknowledges the contributions of:

- The open-source artificial intelligence and machine learning community.
- Quranic text and recitation resource providers.
- Developers and maintainers of the frameworks and libraries used.
- Researchers working in Arabic speech recognition and digital Quran learning.

---

## Disclaimer

Noor Al Mushaf is an AI-assisted educational platform intended to support Quran learning and recitation practice.

AI-generated feedback may contain inaccuracies. Users are encouraged to verify Quranic pronunciation, Tajweed rules, interpretations, and religious guidance with qualified scholars and Quran teachers.

---

<div align="center">

### نور المصحف

**Bringing Artificial Intelligence and Quran Learning Together**

</div>
