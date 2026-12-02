# Running in Google Colab

1. Open `notebooks/01_setup.ipynb` or `notebooks/02_demo.ipynb` in Colab (File > Upload notebook).
2. Runtime > Change runtime type > T4 GPU.
3. Runtime > Run all. When asked, upload `my-kettle-assistant.zip`.

Each notebook runs on its own machine, so the demo notebook prepares itself.

Based on the starter project https://github.com/t-ishii66/mcp-rag-from-scratch.
Added: section chunking with metadata, a retrieval comparison, a grounded RAG
step, a ReAct agent with safeguards and its tests, and Colab support.
