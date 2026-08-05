git add src/api.py src/vapi_component/ vapi_assistant_config.json app.py
git commit -m "feat: implement FastAPI webhook and Vapi Voice AI integration"

git add src/embeddings.py src/vector_store.py
git commit -m "perf: introduce global singleton caching for embeddings and vector store"

git add src/retriever.py test_cohere.py
git commit -m "feat: integrate Cohere V4 Pro for advanced cross-encoder reranking"

git add src/rag_chain.py src/generator.py
git commit -m "refactor: optimize LCEL RAG chain for ultra-low latency generation"

git add README.md PROJECT_DOCUMENTATION.md src/assets/
git commit -m "docs: comprehensively update architecture documentation and README"

git add .
git commit -m "chore: update dependencies, configuration, and test utilities"

git push -u origin main
