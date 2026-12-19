---
description: Engineering rules, TDD workflow, Rust clean architecture, and quality gates for AGRAG (Obsidian-RAG).
---

# AGENTS.md — AGRAG (Obsidian-RAG) Engineering Standards

Este arquivo define as regras obrigatórias para qualquer agente ou desenvolvedor trabalhando neste repositório.

## 1. Contexto do Projeto

- **Projeto:** AGRAG (*Alice's Graph Retrieval-Augmented Generation*) — assistente de IA local, privado e consciente de grafo para vaults do Obsidian, escrito em **Rust (Edition 2024)**.
- **Fontes de verdade:**
  - Especificação de produto: `docs/PRD.md`
  - Arquitetura e fronteiras: `docs/ARCHITECTURE.md`
  - Plano de execução passo a passo: `docs/ROADMAP.md`
  - Código legado (apenas referência, **não editar**): `legacy-python/`
- **Skills do projeto:** registradas em `.agents/skills.json` apontando para `obsidian/skills/`. Sempre carregue a skill relevante antes de executar tarefas especializadas:
  - `rust-tdd-workflow` — ciclo TDD, nomenclatura e matriz de cenários de teste.
  - `rust-clean-architecture` — fronteiras hexagonais, design patterns e tratamento de erros.
  - `obsidian-vault-parsing` — semântica de Markdown, frontmatter, wikilinks, tags e code blocks.
  - `quality-gates-and-coverage` — linting, formatação, rustdoc e cobertura >= 90%.
  - `roadmap-step-execution` — execução disciplinada passo a passo do `docs/ROADMAP.md`.

---

## 2. Arquitetura Modular (Invariantes Inegociáveis)

O workspace segue **Arquitetura Hexagonal (Ports & Adapters)**:

| Crate | Responsabilidade | Regra de Dependência |
| :--- | :--- | :--- |
| `crates/agrag-core` | Domínio puro, modelos, parsing de texto/Markdown, chunking, grafo, RRF, traits (`ports`) e serviços (`service`) | **NUNCA** depende de `agrag-storage`, `agrag-llm`, `agrag-cli`, SQLite, HTTP ou filesystem direto |
| `crates/agrag-storage` | Adaptadores de filesystem, SQLite, índices léxicos/vetoriais e `AuditLogger` | Depende apenas de `agrag-core` |
| `crates/agrag-llm` | Adaptadores Ollama/LLM/Embeddings, templates de prompt, guardrails e política `SafeMode` | Depende apenas de `agrag-core` |
| `crates/agrag-cli` | Binário CLI, parsing de `agrag.toml` e composition root (injeção de dependências) | Único crate que conecta `core`, `storage` e `llm` |

---

## 3. Regras de Desenvolvimento TDD (Obrigatório)

1. **Red → Green → Refactor sempre:**
   - **Red:** escreva primeiro testes descritivos cobrindo o comportamento esperado e confirme que falham pelo motivo certo.
   - **Green:** implemente o código mínimo limpo para todos os testes passarem.
   - **Refactor:** melhore legibilidade, elimine duplicação e otimize mantendo 100% dos testes verdes.
2. **Nomenclatura descritiva de testes:** use o padrão `<unidade>_<cenario>_<resultado_esperado>` (ex.: `extract_links_ignores_wikilinks_inside_fenced_code_block`).
3. **Estrutura Arrange-Act-Assert:** deixe claro o setup, a ação sob teste e as asserções com mensagens úteis em casos complexos.
4. **Matriz mínima de cenários em toda feature:**
   - Caminho feliz (caso nominal).
   - Limites e entradas vazias (string vazia, coleção vazia, `top_k == 0`, texto maior que o limite).
   - Entradas malformadas ou corrompidas (links quebrados, YAML inválido, JSON incompleto, UTF-8 inválido).
   - Multilíngue & Unicode (Português com acentos, Inglês, emojis, caracteres multibyte em fronteiras de slice).
   - Portabilidade de caminhos (Windows `\`, POSIX `/`, espaços e URL-encoding).
   - Propagação de erros (falhas de I/O, timeout, HTTP 5xx, política de privacidade) **sem panics**.
5. **Testes em arquivos separados e extensivos:**
   - Coloque as suítes de teste em arquivos dedicados dentro de `crates/<crate>/tests/<modulo>_test.rs` (mantendo os arquivos de produção em `src/` limpos e focados). Caso um helper interno privado exija teste white-box, use `#[cfg(test)] #[path = "..."]`.
   - **Proibido escrever testes rasos:** cada arquivo de teste deve cobrir extensivamente variações reais, casos de borda, entradas malformadas, Unicode/multilíngue, caminhos Windows/POSIX, round-trip de serialização, determinismo e erros sem panic.
6. **Isolamento:** use fakes/stubs em memória para as traits de `agrag-core::ports` em testes unitários; testes de I/O devem usar diretórios temporários isolados e nunca caminhos absolutos pessoais.

---

## 4. Padrões de Código Limpo em Rust

- **Zero panics em produção:** `unwrap()`, `expect()`, `panic!()`, `todo!()`, `unimplemented!()` e `dbg!()` são **proibidos** fora de `#[cfg(test)]` (impostos pelos lints do workspace).
- **Erros tipados:** use `thiserror` nos crates de biblioteca (`agrag-core`, `agrag-storage`, `agrag-llm`) com variantes semânticas e contexto útil; use `anyhow` apenas na camada `agrag-cli`.
- **Newtypes para invariantes de domínio:** prefira `NoteId`, `ChunkId`, `VaultPath`, `ContentHash` em vez de `String`/`Uuid`/`PathBuf` soltos quando representam conceitos de domínio.
- **Imutabilidade e zero alocações desnecessárias:** compile `Regex` e tabelas estáticas (como stopwords) uma única vez com `std::sync::LazyLock`; evite `.clone()` de coleções inteiras; prefira `&str` e `&[T]` em assinaturas.
- **Funções pequenas e legíveis:** cada função deve ter uma única responsabilidade clara; extraia helpers nomeados em vez de aninhar múltiplos níveis de `if`/`match`/loops.
- **Documentação completa (`rustdoc`):** toda `pub struct`, `pub enum`, `pub trait`, `pub fn`, `pub mod` e erro público **deve** ter doc comments (`///` e `//!`) descrevendo contrato, erros possíveis (`# Errors`) e exemplos executáveis (`# Examples`) quando aplicável.

---

## 5. Segurança e Privacidade (Safe Mode)

- O AGRAG é **100% local por padrão**. Nenhum adaptador pode enviar conteúdo de notas para endpoints fora de `localhost` / `127.0.0.1` / `[::1]` sem opt-in explícito (`allow_external_providers = true` + `allowed_hosts`).
- O vault do Obsidian é tratado como **somente leitura** em todas as operações de indexação e busca.
- Nunca faça commit de caminhos locais pessoais, notas privadas, tokens ou segredos.

---

## 6. Gates de Qualidade (Obrigatórios Antes de Concluir Qualquer Tarefa)

Execute `.\scripts\check.ps1` (ou os comandos individuais abaixo) e garanta **100% verde**:

```powershell
cargo fmt --all --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
$env:RUSTDOCFLAGS = "-D warnings"; cargo doc --workspace --no-deps
cargo llvm-cov --workspace --fail-under-lines 90
```

- **Meta mínima de cobertura:** **90%** de linhas no workspace.
- Nunca reduza lints, ignore testes falhando ou adicione `#[allow(...)]` sem justificativa técnica documentada no comentário adjacente.
- Ao concluir um passo do `docs/ROADMAP.md`, atualize o checklist correspondente no roadmap.
