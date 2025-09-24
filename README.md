# Wikipedia RAG Chatbot with FAISS & Hugging Face
This project is a simple but powerful chatbot that uses a technique called Retrieval-Augmented Generation (RAG). It can answer your questions based on the content of any Wikipedia article you choose.
## Table of Contents
- [What does this code do?](#what-does-this-code-do)
- [Core Technologies Used](#core-technologies-used)
- [How to Install and Run the Application](#how-to-install-and-run-the-application)
  - [Step 1: Clone or Download the Code](#step-1-clone-or-download-the-code)
  - [Step 2: Set up Environment and Install Dependencies with UV](#step-2-set-up-environment-and-install-dependencies-with-uv)
  - [Step 3: Get Your Hugging Face API Token](#step-3-get-your-hugging-face-api-token)
  - [Step 4: Create the Environment File](#step-4-create-the-environment-file)
  - [Step 5: Run the Application](#step-5-run-the-application)
## What does this code do?
Imagine you want to ask questions about a specific topic, like the life of the film director "Hayao Miyazaki". Instead of having a general chatbot that knows a little about everything, this application does the following:
1. **Fetches Data**: It goes to a specific Wikipedia page (e.g., the one for Hayao Miyazaki).
2. **Breaks it Down**: It reads the entire article and splits it into smaller, manageable chunks (like paragraphs).
3. **Understands the Meaning**: It uses a special AI model (a Sentence Transformer) to understand the meaning of each chunk and converts it into a numerical representation called an "embedding."
4. **Creates a Searchable Library**: It stores all these embeddings in a super-fast search index using a library called FAISS. This is like creating a specialized, mini-Google for just that one Wikipedia article.
5. **Answers Your Questions**: When you ask a question, it first converts your question into an embedding. It then uses the FAISS index to find the most relevant chunks from the article that are most likely to contain the answer.
6. **Generates an Answer**: Finally, it takes your question and the relevant chunks it found and gives them to a powerful language model from Hugging Face. The model then uses this information to give you a well-written, context-aware answer.

This RAG approach makes the chatbot's answers more accurate and grounded in the information from the article, reducing the chance of it making things up.
## Core Technologies Used
- **Gradio**: To create the simple web interface for the chatbot.
- **Wikipedia API**: To fetch the content from Wikipedia articles.
- **Sentence-Transformers**: To create the numerical representations (embeddings) of the text.
- **FAISS (Facebook AI Similarity Search)**: For creating the highly efficient, searchable index of the text chunks.
- **Hugging Face Hub**: To access and use a powerful language model for generating the final answers.
## How to Install and Run the Application
Follow these steps to get the chatbot running on your local machine.
### Step 1: Clone or Download the Code
First, you need to have the rag_app.py file on your computer.
### Step 2: Set up Environment and Install Dependencies with UV
This project uses uv, a fast Python package installer and resolver. If you have a pyproject.toml and a lock file (uv.lock or pdm.lock), setting up is straightforward.
#### 1. Create the Virtual Environment:
First, create the virtual environment using uv. This will create a .venv folder in your project directory.
```bash
uv venv
```
#### 2. Activate the Virtual Environment:
- On Windows:
  ```bash
  .\.venv\Scripts\activate
  ```
- On macOS and Linux:
  ```bash
  source .venv/bin/activate
  ```
You'll know it's active because you'll see (.venv) at the beginning of your terminal prompt.
#### 3. Install Dependencies:
Once the environment is active, install all the required packages from your lock file. This ensures you have the exact versions of the dependencies.
```bash
uv sync
```
If you only have a pyproject.toml or requirements.txt file, uv can still install the dependencies:
```bash
# If you have a requirements.txt
uv pip install -r requirements.txt

# If you have a pyproject.toml
uv pip install -e .
```

*Note: The dependencies will include faiss-cpu. If you have a compatible NVIDIA GPU and want better performance, you may need to adjust your dependencies to install faiss-gpu.*

### Step 3: Get Your Hugging Face API Token

The application needs a Hugging Face API token to use the language model.
1. Go to the [Hugging Face website](https://huggingface.co/) and create a free account if you don't have one.
2. Navigate to your profile, then to **Settings -> Access Tokens**.
3. Create a new token. You can give it any name you like. It's best to give it a "read" role.
4. Copy the generated token.
### Step 4: Create the Environment File
1. In the same directory as rag_app.py, create a new file named .env.
2. Open the .env file and add your Hugging Face token like this:

   ```bash
   HUGGINGFACE_API_TOKEN="hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
   ```
   Replace `hf_xxxxxxxxxxxxxxxxxxxxxxxxxxxxxx` with the actual token you copied.
### Step 5: Run the Application
You're all set! Now, run the script from your terminal:
```bash
python rag_app.py
```
After a few moments, you will see output in your terminal that looks something like this:
Running on local URL:  [http://127.0.0.1:7865](http://127.0.0.1:7865)

Open that URL in your web browser, and you'll see the chatbot interface ready to use! The first time you run it for a specific Wikipedia article, it might take a minute to download the models and create the search index. Subsequent runs for the same article will be much faster because it uses a cache.
