# ScholarCompass
🧭 ScholarCompass

Team: FourSight AI
Competition: PhD Bootcamp "AI for Good" — RAG & Agentic AI for Social Impact
Impact Axis: Education (Scientific Research & Doctoral Support)

📌 Overview

ScholarCompass is a Retrieval-Augmented Generation (RAG) and Multi-Agent AI system designed to streamline and secure the scientific research lifecycle. From a research topic or paper abstract, four specialized agents collaborate to retrieve, verify, and connect academic literature, datasets, source code, AI workflows, and target publication venues.

Key Features

1. Literature & Resource Agent: Connects papers (ArXiv, Semantic Scholar) with open-source repositories (GitHub) and datasets (Hugging Face).
2. AI Workflow Advisor (RAG): Uses a local vector store (ChromaDB/FAISS) indexed with AI tool guides (Claude, NotebookLM, etc.) to suggest workflows and generate ready-to-use prompts.
3. Publication Advisor: Recommends target journals and conferences based on domain and abstract, displaying Scimago (Q1–Q4) and CORE (A–C)* rankings, APC fees, and submission deadlines.
4. "Devil's Advocate" Critic Agent: Audits every resource before display—flagging unreviewed preprints, inactive GitHub repos, restrictive dataset licenses, or predatory journals—and assigns an objective Reliability Score (1–10).
5. Open-Access & Low-Resource Mode: Prioritizes free tools, open-access papers, and lightweight datasets to democratize research.

🏗️ Repository Structure

Afficher le code
Télécharger le diagramme au format SVG

⚙️ Installation & Execution


1. Clone the repository

bash
git clone https://github.com/<your-username>/ScholarCompass.git
cd ScholarCompass
Utilisez le code avec précaution.

2. Set up a virtual environment & install dependencies

bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
Utilisez le code avec précaution.

3. Configure environment variables

Copy .env.example to .env and add your API keys:
bash
cp .env.example .env
Utilisez le code avec précaution.

4. Build the RAG index & launch the app

bash
python rag/ingest.py
streamlit run ui/app.py
Utilisez le code avec précaution.

🛡️ Ethics, Data Privacy & AI Transparency

• Models Used: [List your LLM(s) here, e.g., Llama-3-70B via Groq API / Gemini / OpenAI + all-MiniLM-L6-v2 embeddings]
• Data Compliance: Only public metadata and open-access documentation are indexed. No personal or sensitive user data is stored.
• AI Coding Assistants Declaration: In compliance with Bootcamp regulations, the team declares the use of [e.g., GitHub Copilot / Claude / Cursor] as coding assistants during development. All architectural logic, agent orchestration, and evaluation scripts were designed, verified, and understood by all four team members.

👥 Team — FourSight AI

• Member 1 (Team Leader): Coordination, Evaluation Design & Pitch
• Member 2: RAG Pipeline & Knowledge Base Engineering
• Member 3: Multi-Agent Orchestration & API Integrations
• Member 4: Streamlit UI/UX & Reliability Benchmarking
