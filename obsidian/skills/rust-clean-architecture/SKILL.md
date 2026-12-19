---
name: rust-clean-architecture
description: >-
  Use this skill when designing modules, traits, domain models, error types, or
  crate dependencies in AGRAG. Enforces Hexagonal Architecture (Ports &
  Adapters), Rust clean design patterns, newtype invariants, and panic-free
  error handling across the workspace.
---

# Rust Clean Architecture & Design Patterns (AGRAG)

Aplique estas diretrizes ao estruturar novos módulos ou refatorar código existente.

## 1. Fronteiras do Workspace (Ports & Adapters)

```text
agrag-cli (Composition Root & CLI)
   ├── agrag-core     (Domínio puro, algoritmos, ports/traits, use cases)
   ├── agrag-storage  (FS, SQLite, BM25, VectorStore, AuditLogger)
   └── agrag-llm      (Ollama, Prompts, Guardrails, SafeMode)
```

**Regras estritas:**
1. `agrag-core` **nunca** importa `std::fs`, `reqwest`, `rusqlite` ou `clap`. Qualquer acesso externo entra via trait em `agrag_core::ports`.
2. `agrag-storage` e `agrag-llm` implementam traits de `agrag-core::ports` e nunca dependem um do outro.
3. Toda lógica de negócio (ranking, RRF, expansão de grafo, chunking, parsing Markdown, regras de validação) vive em `agrag-core` para ser testável sem I/O.

## 2. Padrões de Projeto Limpos em Rust

- **Newtype para invariantes:** encapsule identificadores e valores validados (`NoteId`, `ChunkId`, `ContentHash`, `VaultPath`) para que o compilador impeça trocas acidentais de parâmetros.
- **Construct Valid-by-Default:** valide invariantes no construtor (`TryFrom` / `new(...) -> Result<Self, CoreError>`), evitando objetos em estado parcialmente inválido.
- **Builder leve para configurações complexas:** use structs de opções com `Default` + métodos encadeáveis (`with_max_hops`, `with_language`) em vez de funções com 6+ argumentos posicionais.
- **Strategy via Traits:** algoritmos intercambiáveis (`Chunker`, `LexicalIndex`, `VectorStore`, `Reranker`, `LlmProvider`) são modelados como traits pequenos e coesos.
- **Separação Command / Query:** mantenha tipos de escrita/indexação distintos de tipos de consulta/projeção (`SearchQuery` / `SearchHit`).

## 3. Tratamento de Erros Sem Panics

- **Proibido em código não-teste:** `.unwrap()`, `.expect()`, `panic!()`, `todo!()`, `unimplemented!()`, `unreachable!()` sem prova local clara (use `Result` sempre).
- **Bibliotecas (`core`, `storage`, `llm`):** defina enums de erro granulares com `thiserror::Error`, preservando a causa original (`#[source]`) e contexto (`path`, `endpoint`, `expected`, `actual`).
- **Fronteira CLI (`agrag-cli`):** converta erros de biblioteca em mensagens legíveis para o usuário com `anyhow::Context`, sugerindo ação corretiva quando aplicável.

## 4. Performance e Higiene de Memória

- Compile `Regex` e coleções constantes uma única vez usando `std::sync::LazyLock`.
- Receba `&str`, `&Path` e `&[T]` em vez de `&String`, `&PathBuf` e `&Vec<T>`.
- Evite clonar estruturas grandes (`NoteMap`, conteúdo bruto de notas); trabalhe com referências (`&Note`) ou índices por `NoteId`.
- Em travessias e buscas, garanta ordenação determinística em empates (`then_with` por chave estável).

## 5. Documentação (`rustdoc`)

Todo item público (`pub`) deve conter:
- Resumo objetivo na primeira linha.
- Seção `# Errors` em funções que retornam `Result`.
- Seção `# Examples` com doctest compilável em tipos e funções centrais.

Veja também: [[skills/rust-tdd-workflow/SKILL|Rust TDD Workflow]] e [Arquitetura Técnica](../../../docs/ARCHITECTURE.md).
