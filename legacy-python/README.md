# Legacy Python POC (Arquivado)

Este diretório contém a prova de conceito (POC) original do **Obsidian-RAG** escrita em Python.
Ela foi arquivada como **referência comportamental** durante a reescrita completa em Rust (**AGRAG v2.0**).

> **Não adicione novas funcionalidades aqui.** Todo o desenvolvimento ativo acontece no workspace Rust em `crates/`.

## Mapeamento de Migração (Python → Rust)

| Arquivo Legado | Responsabilidade Original | Destino no Workspace Rust |
| :--- | :--- | :--- |
| `app.py` | Loop CLI interativo e inicialização | `crates/agrag-cli` |
| `config.yaml` | Configuração de modelos, paths e hiperparâmetros | `agrag.example.toml` + `crates/agrag-cli` |
| `src/utils/utils.py` | Carregamento de config, leitura do vault, pickle de docs | `crates/agrag-storage` + `crates/agrag-cli` |
| `src/utils/chat_logger.py` | Log de interações em arquivo texto | `crates/agrag-storage` (AuditLogger JSONL/MD) |
| `src/embedding/bm25.py` | Índice léxico BM25 + persistência | `crates/agrag-storage` + `crates/agrag-core` |
| `src/embedding/ollama_embedding_wrapper.py` | Cliente HTTP de embeddings via Ollama | `crates/agrag-llm` |
| `src/embedding/vector_db.py` e `generate_enbeddings.py` | Chunking e índice vetorial FAISS | `crates/agrag-core` (chunker) + `crates/agrag-storage` (vector store) |
| `src/retrieve_context/retrieve_context.py` | Busca vetorial + BM25 | `crates/agrag-core` + `crates/agrag-storage` |
| `src/retrieve_context/hybrid_retriever.py` | Fusão híbrida + reranking via CrossEncoder | `crates/agrag-core` (RRF + Graph boost) + `crates/agrag-llm` (Reranker) |
| `src/rag_core.py` | Orquestração RAG + chamada `/api/generate` | `crates/agrag-core` (use cases) + `crates/agrag-llm` |

## Critério de Remoção

Este diretório poderá ser removido com segurança após a conclusão da **Fase 7** do `docs/ROADMAP.md` (paridade completa + suíte end-to-end validada).
