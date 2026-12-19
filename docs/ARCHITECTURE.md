# Arquitetura Técnica — AGRAG (Obsidian-RAG v2.0)

Este documento descreve a arquitetura modular em Rust do **AGRAG**, baseada em **Arquitetura Hexagonal (Ports & Adapters)** dentro de um **Cargo Workspace**.

---

## 1. Princípios Arquiteturais

1. **Núcleo de Domínio Puro (`agrag-core`):** Regras de negócio, modelos, parsing Markdown/Obsidian, chunking, grafo de notas e algoritmos de fusão/ranking **não dependem** de banco de dados, HTTP, filesystem direto ou CLI.
2. **Inversão de Dependências via Traits (Ports):** Toda operação de I/O (leitura de vault, persistência, embeddings, LLM, reranking, logs de auditoria) é abstraída por traits definidos em `agrag-core::ports`.
3. **Testabilidade Máxima:** Como toda fronteira externa é uma trait, 100% dos casos de uso podem ser testados de forma determinística, rápida e isolada com fakes/stubs em memória (sem precisar de Ollama ou disco real).
4. **Fronteiras de Erro Claras:**
   - Crates de biblioteca (`agrag-core`, `agrag-storage`, `agrag-llm`) expõem erros tipados via `thiserror`.
   - O binário (`agrag-cli`) converte erros em mensagens acionáveis para o usuário final com contexto rico (`anyhow` / códigos de saída semânticos).
5. **Privacidade por Design (Safe Mode):** A política de rede local-only é verificada no próprio domínio/adaptador de LLM antes de qualquer chamada de saída.
6. **Zero `unwrap()` / `expect()` / `panic!()` em Código de Produção:** Garantido via `[workspace.lints.clippy]` no `Cargo.toml` raiz.

---

## 2. Mapa do Workspace (Dependências entre Crates)

```mermaid
flowchart TD
    CLI["agrag-cli (Binário & Composition Root)"]
    STORAGE["agrag-storage (FS, SQLite, BM25, Vetores, AuditLog)"]
    LLM["agrag-llm (Ollama, Prompts, Guardrails, Safe Mode)"]
    CORE["agrag-core (Domínio, Parser, Chunker, Grafo, Ports, Use Cases)"]

    CLI --> CORE
    CLI --> STORAGE
    CLI --> LLM
    STORAGE --> CORE
    LLM --> CORE
```

### Regras de Dependência (Invariantes)
- `agrag-core` **nunca** depende de `agrag-storage`, `agrag-llm` ou `agrag-cli`.
- `agrag-storage` **nunca** depende de `agrag-llm` ou `agrag-cli`.
- `agrag-llm` **nunca** depende de `agrag-storage` ou `agrag-cli`.
- `agrag-cli` é o **único** composition root que conecta adaptadores concretos às portas do núcleo.

---

## 3. Responsabilidade Detalhada de Cada Crate

### 3.1 `crates/agrag-core`
Núcleo de domínio e casos de uso.

```text
crates/agrag-core/src/
├── lib.rs              # API pública documentada e re-exports curados
├── error.rs            # CoreError / DomainError (thiserror)
├── model/              # Tipos de domínio + newtypes com invariantes
│   ├── mod.rs
│   ├── ids.rs          # NoteId, ChunkId, ContentHash, VaultPath
│   ├── note.rs         # RawNote, Note, NoteMetadata, ContentChunk, NoteMap
│   ├── link.rs         # LinkTarget, LinkKind (WikiLink, Embed, Markdown)
│   └── search.rs       # SearchQuery, SearchHit, ScoreBreakdown, Citation
├── text/               # Pré-processamento multilíngue & parsing Obsidian
│   ├── mod.rs
│   ├── normalize.rs    # Normalização, tokenização, stopwords (EN/PT/Both/None)
│   ├── links.rs        # Extração de [[wikilinks]], ![[embeds]], [md](links)
│   ├── frontmatter.rs  # (Fase 1) Parser YAML frontmatter
│   └── tags.rs         # (Fase 1) Extração de #tags (ignorando code blocks)
├── chunking/           # (Fase 2) Chunking hierárquico Markdown-aware
├── graph/              # (Fase 2) VaultGraph, resolução de links, travessia
├── retrieval/          # (Fase 3-5) RRF, Graph-boost, Temporal decay, pipeline híbrido
├── ports/              # Traits (fronteiras hexagonais)
│   ├── mod.rs
│   ├── vault.rs        # VaultReader
│   ├── index.rs        # LexicalIndex, VectorStore, NoteRepository
│   ├── llm.rs          # EmbeddingProvider, LlmProvider, Reranker
│   └── audit.rs        # AuditLogger
└── service/            # (Fase 5-6) Casos de uso (IndexService, QueryService, ChatService)
```

### 3.2 `crates/agrag-storage`
Adaptadores de persistência, leitura de filesystem e índices locais.

```text
crates/agrag-storage/src/
├── lib.rs
├── error.rs            # StorageError (thiserror)
├── fs_vault.rs         # FsVaultReader (walkdir, filtros .obsidian/.git/.trash, timestamps reais, SHA-256)
├── ngrams.rs           # Índice léxico n-gramas / frases refatorado (sem clonar vault)
├── sqlite/             # (Fase 3-4) Schema, migrações, NoteRepository, VectorStore
├── bm25/               # (Fase 3) Índice Okapi BM25 persistente
└── audit_log.rs        # (Fase 6) AuditLogger em JSONL estruturado
```

### 3.3 `crates/agrag-llm`
Adaptadores de modelos locais/externos, templates de prompt e guardrails.

```text
crates/agrag-llm/src/
├── lib.rs
├── error.rs            # LlmError (inclui PrivacyViolation, Timeout, InvalidResponse)
├── privacy.rs          # Política Safe Mode (loopback-only por padrão + allowlist explícita)
├── prompt.rs           # (Fase 6) Carregamento e renderização de prompts/query_prompt.json
├── guardrails.rs       # (Fase 6) Blacklist, recusa espúria, verificação de contexto vazio
├── ollama.rs           # (Fase 4/6) OllamaEmbeddingProvider e OllamaLlmProvider
└── reranker.rs         # (Fase 5) Adaptador plugável de reranking
```

### 3.4 `crates/agrag-cli`
Interface de linha de comando, configuração tipada e injeção de dependências.

```text
crates/agrag-cli/src/
├── main.rs             # Entrypoint enxuto (delega para lib.rs)
├── lib.rs              # Parsing CLI, execução de comandos, testável sem spawn
├── config.rs           # AgragConfig (TOML + env + validação estrita)
└── commands/           # (Fase 3-7) init, index, search, ask, chat, graph, doctor
```

---

## 4. Fluxo de Dados Principais

### 4.1 Pipeline de Indexação Incremental
```mermaid
flowchart LR
    FS["FsVaultReader"] -->|"RawNote + SHA-256"| DIFF["Diff Incremental"]
    DIFF -->|"Nova ou Alterada"| PARSE["Parser Obsidian (Frontmatter, Links, Tags)"]
    PARSE --> CHUNK["Chunker Markdown-Aware"]
    CHUNK --> LEX["Índice BM25 / Frases"]
    CHUNK --> EMB["Ollama EmbeddingProvider"]
    EMB --> VEC["SQLite VectorStore"]
    PARSE --> GRAPH["VaultGraph (Links + Backlinks)"]
    DIFF -->|"Removida"| PRUNE["Purga Atômica"]
```

### 4.2 Pipeline de Consulta (Graph-Augmented Hybrid RAG)
```mermaid
flowchart LR
    Q["Query do Usuário"] --> PRE["Normalização & Expansão Opcional"]
    PRE --> BM25["Busca Léxica (BM25 + Frases)"]
    PRE --> VEC["Busca Vetorial (Cosseno)"]
    BM25 --> RRF["Fusão RRF"]
    VEC --> RRF
    RRF --> GRAPH["Expansão por Grafo (1-2 hops + Backlinks + Tags)"]
    GRAPH --> TEMP["Sinal Temporal (Opcional)"]
    TEMP --> RERANK["Reranker (Opcional)"]
    RERANK --> GUARD["Guardrail de Confiança"]
    GUARD -->|"Contexto Suficiente"| LLM["LlmProvider + Prompt Template"]
    GUARD -->|"Contexto Insuficiente"| NOANS["Resposta Transparente Sem Alucinação"]
    LLM --> POST["Guardrail de Saída + Citações"]
    POST --> AUDIT["AuditLogger (JSONL)"]
```

---

## 5. Decisões Técnicas Chave (ADRs Iniciais)

| ADR | Decisão | Justificativa |
| :--- | :--- | :--- |
| **ADR-001** | Cargo Workspace com 4 crates (`core`, `storage`, `llm`, `cli`) | Impõe fronteiras arquiteturais em tempo de compilação e acelera compilação incremental |
| **ADR-002** | SQLite embarcado (WAL) para metadados, chunks, grafo e vetores locais | Zero infraestrutura externa, transacional, portável no Windows/Linux/macOS e ideal para privacidade local |
| **ADR-003** | Configuração canônica em TOML (`agrag.toml`) | Ecossistema nativo Rust, sintaxe limpa, menos ambiguidades de tipagem que YAML |
| **ADR-004** | Caminhos relativos normalizados com `/` via newtype `VaultPath` | Evita bugs Windows (`\`) vs POSIX (`/`) na resolução de wikilinks e chaves de banco |
| **ADR-005** | `cargo-llvm-cov` para medição de cobertura >= 90% | Funciona nativamente no Windows MSVC, Linux e macOS usando instrumentação LLVM oficial do `rustc` |
| **ADR-006** | Stopwords estáticas multilíngues (EN + PT) no `agrag-core` | Elimina alocações por chamada e atende vaults reais em inglês e português sem dependência externa pesada |

---

## 6. Pirâmide de Testes e Qualidade

- **Testes Unitários (70%):** Dentro de cada módulo (`#[cfg(test)] mod tests`) testando invariantes, bordas, Unicode, erros e casos extremos.
- **Testes de Integração por Crate (20%):** Em `crates/*/tests/` validando integração entre módulos, filesystem temporário, SQLite em memória/disco e servidor HTTP mockado.
- **Testes End-to-End & Doctests (10%):** Em `crates/agrag-cli/tests/` rodando fluxos completos em um vault fixture multilíngue (PT/EN) + doctests em toda API pública.
- **Meta de Cobertura:** >= **90%** de linhas no workspace inteiro, medida continuamente via `scripts/check.ps1` e GitHub Actions.
