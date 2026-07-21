# RAG Evaluation using AWS Bedrock & Ragas

This project generates a synthetic test set from a PDF using Ragas, queries a live RAG application, and evaluates the responses using Ragas metrics.

---

## Prerequisites

- Python 3.10+
- AWS Account with Amazon Bedrock access
- Bedrock Model Access enabled for:
  - Claude 3 Haiku , Nova pro etc. 
  - Amazon Titan Text Embeddings V2
- AWS CLI configured
- Git

---

## Step 1: Clone the Repository

```bash
git clone https://github.com/musaddiq-vd/RAGAS.git
cd <repository-name>
```

---

## Step 2: Create a Virtual Environment

### Windows

```bash
python -m venv venv
venv\Scripts\activate
```

### Linux / macOS

```bash
python3 -m venv venv
source venv/bin/activate
```

---

## Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Step 4: Configure AWS Credentials

Configure AWS CLI.

```bash
aws configure
```

Provide:

- AWS Access Key ID
- AWS Secret Access Key
- Region: `us-east-1`
- Output Format: `json`

Or export credentials manually.

Windows

```cmd
set AWS_ACCESS_KEY_ID=YOUR_ACCESS_KEY
set AWS_SECRET_ACCESS_KEY=YOUR_SECRET_KEY
set AWS_DEFAULT_REGION=us-east-1
```

Linux/macOS

```bash
export AWS_ACCESS_KEY_ID=YOUR_ACCESS_KEY
export AWS_SECRET_ACCESS_KEY=YOUR_SECRET_KEY
export AWS_DEFAULT_REGION=us-east-1
```

---

## Step 5: Enable Bedrock Models

Ensure your AWS account has access to:

- Anthropic Claude 3 Haiku, nova pro etc.
- Amazon Titan Embed Text V2

---

## Step 6: Add Your PDF

Place your PDF inside the project folder.

Example:

```
project/
│
├── new_sop.pdf
├── ragas_evaluation.py
├── requirements.txt
└── README.md
```

If your file has a different name, update:

```python
PDF_PATH = "new_sop.pdf"
```

---

## Step 7: Connect Your RAG Application , i have given Naive RAG code for testing: if you want run it 

Replace or initialize the following object with your own RAG pipeline.

```python
response = rag_chain.invoke(question)
```

Make sure `rag_chain` is initialized before running the evaluation.

---

## Step 8: Run the Project

```bash
python ragas_evaluation.py
```

---

## Output Files

After successful execution, the following files will be generated.

| File | Description |
|------|-------------|
| golden_dataset.csv | Synthetic evaluation dataset |
| ragas_evaluation_results.csv | Ragas metric scores |

---

## Evaluation Metrics

The project evaluates:

- Faithfulness
- Answer Relevancy
- Context Precision
- Context Recall

---

## Project Workflow

```
PDF
   │
   ▼
Document Loader
   │
   ▼
Chunking
   │
   ▼
Synthetic Testset Generation
   │
   ▼
Golden Dataset
   │
   ▼
RAG Application
   │
   ▼
Generated Answers
   │
   ▼
Ragas Evaluation
   │
   ▼
CSV Results
```

---

## Notes

- Bedrock model access must be enabled.
- AWS region should match the enabled Bedrock region.
- `rag_chain` is not included in this repository and must be integrated separately.
- Large PDFs may increase execution time and Bedrock API usage.