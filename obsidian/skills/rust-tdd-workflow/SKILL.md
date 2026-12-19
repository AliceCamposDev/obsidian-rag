---
name: rust-tdd-workflow
description: >-
  Use this skill whenever implementing a new feature, refactoring existing Rust
  code, or fixing a bug in AGRAG. Enforces strict Red-Green-Refactor TDD,
  descriptive scenario-based test naming, exhaustive edge-case matrices, and
  deterministic fakes for hexagonal ports.
---

# Rust TDD Workflow (AGRAG)

Siga este fluxo em **todas** as alterações de código no workspace Rust.

## 1. Ciclo Obrigatório: Red → Green → Refactor

1. **Red (Teste Primeiro):**
   - Antes de escrever a implementação, defina a assinatura pública e escreva testes que especificam todos os cenários esperados.
   - Rode `cargo test -p <crate> <filtro>` e verifique que os testes novos falham pelo motivo esperado (nunca por erro de sintaxe acidental).
2. **Green (Implementação Limpa):**
   - Implemente o código mínimo, claro e idiomático necessário para todos os testes passarem.
   - Rode `cargo test --workspace`.
3. **Refactor (Limpeza e Design):**
   - Remova duplicação, melhore nomes, elimine alocações supérfluas, complete docstrings (`///`) e doctests.
   - Re-execute `cargo test --workspace` e `cargo clippy --workspace --all-targets -- -D warnings`.

## 2. Convenção de Nomes e Estrutura de Testes

- **Nome do teste:** `<unidade>_<cenario>_<resultado_esperado>`
  - Bom: `vault_path_from_windows_separators_normalizes_to_forward_slashes`
  - Bom: `extract_links_inside_fenced_code_block_are_ignored`
  - Ruim: `test_links_2`, `works`, `it_parses`
- **Estrutura interna:** separe visualmente `// Arrange`, `// Act`, `// Assert` em testes com mais de 5 linhas.
- **Um comportamento por teste:** evite agrupar 10 cenários não relacionados em um único `#[test]` para que qualquer regressão aponte exatamente o contrato violado.

## 3. Matriz Obrigatória de Cenários

Ao criar testes para qualquer componente, cubra sistematicamente as categorias aplicáveis:

| Categoria | Exemplos Concretos no AGRAG |
| :--- | :--- |
| **Caminho Feliz** | Nota válida com links, tags, frontmatter e conteúdo PT/EN |
| **Vazio & Limites** | String `""`, vault vazio, `top_k = 0`, `top_k > total`, chunk exatamente no limite |
| **Entradas Malformadas** | `[[Unclosed`, `[[]]`, YAML quebrado, URL `%ZZ`, JSON truncado, UTF-8 inválido |
| **Multilíngue & Unicode** | Acentos (`café`, `ação`, `coração`), `Æsop`, emojis, cortes em fronteiras UTF-8 |
| **Paths Cross-Platform** | Separadores `\` vs `/`, espaços, `./relativo`, `.MD` maiúsculo, pastas `.obsidian/` |
| **Determinismo & Empates** | Scores idênticos retornam ordem reproduzível; ordem de leitura do FS não altera resultado |
| **Erros & Resiliência** | Diretório inexistente, permissão negada, timeout HTTP, 503 transitório, `PrivacyViolation` |
| **Idempotência** | Reindexar o mesmo vault duas vezes produz `0 added / 0 updated`; migração SQLite repetida |

## 4. Onde Colocar Cada Tipo de Teste

- **Unitários (`#[cfg(test)] mod tests` no mesmo arquivo):** lógica pura, invariantes de tipos, parsing, algoritmos de grafo/score e comportamento interno.
- **Integração (`crates/<crate>/tests/<area>_test.rs`):** contratos públicos entre módulos, leitura de vault temporário (`std::env::temp_dir()` com diretório único ou `tempfile`), SQLite e HTTP mockado.
- **Doctests (em comentários `///`):** exemplos curtos e compiláveis de uso das APIs públicas em `agrag-core`, `agrag-storage` e `agrag-llm`.

## 5. Regras para Test Doubles (Ports)

- Prefira **fakes em memória simples e legíveis** (ex.: `InMemoryNoteRepository`, `FakeEmbeddingProvider`, `StubLlmProvider`) implementando traits de `agrag-core::ports`.
- Todo fake deve permitir simular tanto sucesso quanto falhas controladas (ex.: `fail_next_call_with(...)`) para garantir cobertura dos ramos `Err(...)`.

## 6. Validação

Após cada ciclo completo:

```powershell
cargo test --workspace
cargo test --workspace --doc
```

Veja também: [[skills/quality-gates-and-coverage/SKILL|Quality Gates & Coverage]] e [[skills/rust-clean-architecture/SKILL|Rust Clean Architecture]].
