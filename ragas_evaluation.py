import os
import ast
import pandas as pd
from botocore.config import Config
from datasets import Dataset

# LangChain & AWS Bedrock Integrations
from langchain_aws import ChatBedrock, BedrockEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Ragas Framework Imports
from ragas.testset import TestsetGenerator
from ragas import evaluate
from ragas.run_config import RunConfig
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall,
)

# ==========================================
# 1. AWS BEDROCK & MODEL INITIALIZATION
# ==========================================
# Set AWS Region if not configured in environment
os.environ["AWS_DEFAULT_REGION"] = "us-east-1"

# Boto3 Client Config with adaptive retries to handle AWS throttling
bedrock_config = Config(
    connect_timeout=120,
    read_timeout=120,
    retries={"max_attempts": 10, "mode": "adaptive"}
)

# Initialize LLM (Claude 3 Haiku)
llm = ChatBedrock(
    model_id="anthropic.claude-3-haiku-20240307-v1:0",
    model_kwargs={"temperature": 0},
    config=bedrock_config
)

# Initialize Embeddings Model (Titan Text Embeddings v2)
embeddings = BedrockEmbeddings(
    model_id="amazon.titan-embed-text-v2:0",
    config=bedrock_config
)

# ==========================================
# 2. DOCUMENT LOADING & CHUNKING
# ==========================================
# Load raw PDF document
PDF_PATH = "new_sop.pdf"
loader = PyPDFLoader(PDF_PATH)
documents = loader.load()

# Split document into manageable chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000, 
    chunk_overlap=100
)
chunks = text_splitter.split_documents(documents)

# ==========================================
# 3. SYNTHETIC TESTSET GENERATION
# ==========================================
# Initialize Testset Generator with Bedrock models
generator = TestsetGenerator.from_langchain(
    llm=llm, 
    embedding_model=embeddings
)

# Generate synthetic dataset items
testset = generator.generate_with_langchain_docs(
    chunks, 
    testset_size=10
)

# Convert generated testset to Pandas DataFrame
df = testset.to_pandas()

# ==========================================
# 4. RAG APPLICATION INTEGRATION
# ==========================================
# Rename columns to match standard Ragas evaluation format
eval_df = df.rename(
    columns={
        "user_input": "question",
        "reference_contexts": "contexts",
        "reference": "ground_truth",
    }
)[["question", "contexts", "ground_truth"]]

# Ensure 'contexts' column is formatted as a list of strings
eval_df["contexts"] = eval_df["contexts"].apply(
    lambda x: x if isinstance(x, list) else [x]
)

# Execute queries through the live RAG application
# NOTE: Ensure 'rag_chain' is defined and initialized in your pipeline
answers = []
for q in eval_df["question"]:
    # Query your live RAG chain
    response = rag_chain.invoke(q)
    answers.append(response)

# Append live model answers to evaluation dataframe
eval_df["answer"] = answers

# Save the Golden Dataset locally
eval_df.to_csv("golden_dataset.csv", index=False)

# ==========================================
# 5. RAGAS METRIC EVALUATION
# ==========================================
# Convert DataFrame to HuggingFace Dataset format
eval_dataset = Dataset.from_pandas(eval_df)

# Configure RunConfig to control concurrency and avoid TimeoutErrors
run_config = RunConfig(timeout=300, max_workers=1)

# Execute evaluation
results = evaluate(
    dataset=eval_dataset,
    metrics=[
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall,
    ],
    llm=llm,
    embeddings=embeddings,
    run_config=run_config
)

# Print summary results
print("--- Evaluation Results ---")
print(results)

# Export detailed result scores to CSV
results_df = results.to_pandas()
results_df.to_csv("ragas_evaluation_results.csv", index=False)