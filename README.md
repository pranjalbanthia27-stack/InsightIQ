# InsightIQ
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit)](https://insightiq-studio.streamlit.app)
![Python](https://img.shields.io/badge/Python-3.11-blue?style=for-the-badge&logo=python)
![Tests](https://img.shields.io/badge/Tests-188%20Passed-success?style=for-the-badge)

## Live Application

Explore InsightIQ Studio:

https://insightiq-studio.streamlit.app


### Intelligent Data Cleaning, Analytics, Machine Learning & Hybrid AI Platform

InsightIQ is an end-to-end data intelligence platform that transforms raw datasets into actionable insights through automated data cleaning, statistical profiling, interactive analytics, machine learning and natural language querying.

The platform combines traditional data science techniques with Retrieval-Augmented Generation (RAG), Text-to-SQL and optional LLM integration within a unified interactive workspace.

## Key Features

### 1. Dataset Management
- CSV and Excel dataset support
- Dataset preview and column information
- Missing value and duplicate detection
- Original dataset preservation

### 2. Intelligent Data Cleaning
- Automatic and custom cleaning modes
- Missing value imputation
- Duplicate removal
- Outlier detection and treatment
- Column management and data transformation
- Undo, redo and cleaning history
- Before-and-after cleaning reports
- Cleaned dataset export

### 3. Data Profiling
- Statistical summaries
- Data quality assessment
- Distribution analysis
- Visual profiling
- Data quality comparison
- Automated recommendations

### 4. Interactive Data Analytics
- Exploratory data analysis
- Interactive visualizations
- Correlation analysis
- Trend identification
- Automated analytical insights

### 5. Machine Learning Studio
- Regression and classification workflows
- Automated data preprocessing
- Model training and comparison
- Model performance evaluation
- Single and batch predictions
- Trained model export

### 6. SQL Workspace
- In-memory SQLite database
- Read-only SQL execution
- SQL query validation
- Interactive query results
- Query result export

### 7. Hybrid AI Assistant
- Natural language dataset querying
- Retrieval-Augmented Generation
- TF-IDF-based context retrieval
- Text-to-SQL conversion
- Optional Groq LLM integration
- API-free query processing
- Automatic fallback mechanism
- Conversational memory
- Generated SQL transparency
- Query result downloads

## System Architecture

```mermaid
flowchart TD
    A[CSV or Excel Dataset] --> B[Data Loading]
    B --> C[Data Cleaning and Transformation]
    C --> D[Processed Dataset]
    D --> E[Statistical Profiling]
    D --> F[Interactive Analytics]
    D --> G[Machine Learning Studio]
    D --> H[SQL Workspace]
    D --> I[Hybrid AI Assistant]
    I --> J[Conversation Memory]
    J --> K[Context Retrieval]
    K --> L[API-Free Text-to-SQL]
    K --> M[Optional LLM]
    L --> N[SQL Validation]
    M --> N
    N --> O[Read-Only SQLite Execution]
    O --> P[Answer and Query Results]
    G --> Q[Predictions and Model Export]
```

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| User Interface | Streamlit, CSS |
| Data Processing | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| Visualization | Plotly |
| Statistical Computing | SciPy |
| Database | SQLite |
| Information Retrieval | TF-IDF |
| Generative AI | Groq API |
| Model Serialization | Joblib |
| Excel Processing | OpenPyXL |
| Automated Testing | Pytest |
| Version Control | Git, GitHub |

## Project Structure

```text
InsightIQ/
├── app.py
├── src/
│   ├── data_loader.py
│   ├── data_cleaner.py
│   ├── advanced_cleaner.py
│   ├── cleaning_dashboard.py
│   ├── cleaning_history.py
│   ├── profiling_dashboard.py
│   ├── analytics_dashboard.py
│   ├── ml_engine.py
│   ├── ml_dashboard.py
│   ├── ml_evaluator.py
│   ├── prediction_engine.py
│   ├── sql_engine.py
│   ├── sql_validator.py
│   ├── text_to_sql.py
│   ├── llm_text_to_sql.py
│   ├── llm_provider.py
│   ├── context_engine.py
│   ├── rag_engine.py
│   ├── conversation_memory.py
│   ├── agent_engine.py
│   ├── ai_assistant.py
│   ├── landing_page.py
│   └── ui_theme.py
├── tests/
├── data/
├── .streamlit/
├── .env.example
├── .gitignore
├── requirements.txt
├── requirements-dev.txt
└── README.md
```

## Installation and Setup

### Prerequisites

- Python 3.11
- Git
- Optional Groq API credentials

### Create a Virtual Environment

```bash
python -m venv .venv
```

Activate on Windows:

```bash
.venv\Scripts\activate
```

Activate on Linux or macOS:

```bash
source .venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Optional LLM Configuration

Create a local `.env` file using `.env.example` as a template and configure your Groq API credentials.

Never commit API keys or private datasets to GitHub.

The API-free assistant can operate without LLM credentials.

### Run the Application

```bash
streamlit run app.py
```

Open:

```text
http://localhost:8501
```

## Example AI Queries

- What is the average monthly salary?
- Which department has the highest average salary?
- Count employees with experience greater than five years.
- Show employees earning above 50,000.
- What about the maximum?

Follow-up queries require sufficient conversational context.

## Testing and Quality Assurance

InsightIQ includes 188 automated tests covering:

- Data cleaning and transformations
- Statistical and visual profiling
- Analytics and trend analysis
- Machine learning workflows
- Prediction and evaluation
- SQL execution and database security
- Hybrid AI integration
- Conversation memory

Run the test suite:

```bash
pip install -r requirements-dev.txt
python -m pytest tests -q
```

Latest local development result:

```text
188 passed
```

## Security and Privacy

- Read-only database operations
- SQL query validation
- Query execution safeguards
- Environment-based credential management
- Private configuration excluded from version control
- API-free processing option

Optional LLM processing communicates with an external AI provider. Users should avoid submitting confidential information without appropriate authorization.

## Use Cases

- Exploratory data analysis
- Business intelligence
- Academic research
- Dataset preparation
- Predictive analytics
- Natural language database exploration
- Machine learning experimentation

## Future Enhancements

- Advanced semantic retrieval
- Multi-dataset analysis
- Automated report generation
- Explainable AI integration
- Additional machine learning algorithms
- Model monitoring and MLOps integration

## Project Status

Core development and local testing completed. Public deployment is pending.

---
---

## Application Screenshots

### 1. InsightIQ Home Page
![Home Page](screenshots/01_home.png)

### 2. Dataset Overview
![Dataset Overview](screenshots/02_overview.png)

### 3. Smart Data Cleaning
![Data Cleaning](screenshots/03_cleaning.png)

### 4. Data Profiling
![Data Profiling](screenshots/04_profiling.png)

### 5. Interactive Data Analytics
![Data Analytics](screenshots/05_analytics.png)

### 6. Machine Learning Studio
![Machine Learning Studio](screenshots/06_ml_studio.png)

### 7. Hybrid AI Assistant — LLM Mode

![AI Assistant](screenshots/08_ai_assistant.png)

### 8. SQL Workspace

![SQL Workspace](screenshots/07_sql_workspace.png)

---

**InsightIQ — Transform Data Into Intelligence.**