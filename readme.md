# AGRAG (*Alice's Graph Retrieval-Augmented Generation*)

**Transforme seu vault do Obsidian em uma base de conhecimento conversacional, privada e consciente de conexões.**

[![Rust](https://img.shields.io/badge/Rust-Edition_2024-orange)](https://www.rust-lang.org/)
[![License](https://img.shields.io/badge/License-AGPL_v3-green.svg)](LICENSE)
[![Methodology](https://img.shields.io/badge/Workflow-TDD_%7C_Coverage_%E2%89%A590%25-blue)](docs/ROADMAP.md)
[![Architecture](https://img.shields.io/badge/Architecture-Hexagonal_Workspace-purple)](docs/ARCHITECTURE.md)

---

## Visão Geral

O **AGRAG** (*Alice's Graph Retrieval-Augmented Generation*) é a reescrita completa em **Rust** do projeto Obsidian-RAG. Ele combina:

- **Privacidade 100% Local (Safe Mode):** suas notas nunca saem da máquina por padrão (validação estrita de endpoints loopback).
- **Busca Híbrida + Grafo:** recuperação léxica (BM25/n-gramas), semântica (embeddings locais via Ollama) e travessia do grafo Obsidian (`[[wikilinks]]`, backlinks, aliases e `#tags`).
- **Engenharia de Alta Confiabilidade:** desenvolvido estritamente com **TDD**, arquitetura modular (**Ports & Adapters**), linting rigoroso (`clippy::pedantic` + `nursery`, zero `unwrap`/`expect` em produção) e meta mínima de **90% de cobertura de testes**.

---

## Estrutura do Repositório

```text
obsidian-rag/
├── Cargo.toml                  # Cargo Workspace + lints estritos globais
├── AGENTS.md                   # Regras obrigatórias de engenharia e TDD
├── agrag.example.toml          # Template de configuração fortemente tipada
├── .agents/skills.json         # Descoberta automática das skills em obsidian/skills/
├── obsidian/                   # Hub Obsidian (MOC) + skills especializadas do projeto
│   ├── README.md
│   └── skills/
├── docs/
│   ├── PRD.md                  # Especificação completa de refatoração e continuação (v2.0)
│   ├── ARCHITECTURE.md         # Arquitetura Hexagonal, dependências e ADRs
│   └── ROADMAP.md              # Passo a passo completo em TDD (Fases 0 a 8)
├── crates/
│   ├── agrag-core/             # Domínio puro, parser Obsidian, grafo, chunking, ports
│   ├── agrag-storage/          # Leitor de vault, persistência local, índices léxico/vetorial
│   ├── agrag-llm/              # Safe Mode, Ollama, prompts, guardrails
│   └── agrag-cli/              # Binário `agrag`, config TOML e composition root
├── prompts/                    # Templates de prompt e blacklist
├── scripts/check.ps1           # Verificação única de fmt, clippy, test, doc e coverage
└── legacy-python/              # POC original em Python (arquivada como referência)
```

---

## Documentação e Governança

- **[PRD v2.0 — Refatoração e Continuação](docs/PRD.md)**
- **[Arquitetura Técnica](docs/ARCHITECTURE.md)**
- **[Roadmap Passo a Passo (TDD)](docs/ROADMAP.md)**
- **[Regras de Engenharia (`AGENTS.md`)](AGENTS.md)**
- **[Obsidian Skills Hub](obsidian/README.md)**

---

## Como Rodar e Validar Localmente

### Pré-requisitos
- Rust stable (`edition = "2024"`, `rustfmt` e `clippy`)
- Para o gate de cobertura >= 90%:
  ```powershell
  rustup component add llvm-tools-preview
  cargo install cargo-llvm-cov --locked
  ```

### Executar Todos os Quality Gates

```powershell
.\scripts\check.ps1
```

Ou comando a comando:

```powershell
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
$env:RUSTDOCFLAGS = "-D warnings"; cargo doc --workspace --no-deps
cargo llvm-cov --workspace --fail-under-lines 90
```

### Executar o Binário CLI

```powershell
cp agrag.example.toml agrag.toml
cargo run -p agrag-cli -- --help
```

---

## Próximo Passo

A **Fase 0 (Fundação)** está concluída. Para iniciar o desenvolvimento contínuo, siga o **Passo 1.1** em [docs/ROADMAP.md](docs/ROADMAP.md).
