---
name: quality-gates-and-coverage
description: >-
  Use this skill before finishing any task, PR, or roadmap step in AGRAG, or
  when diagnosing clippy warnings, formatting issues, rustdoc warnings, or test
  coverage below the 90% requirement.
---

# Quality Gates & 90% Coverage Runbook

Nenhum passo do projeto é considerado concluído sem passar integralmente em todos os gates abaixo.

## 1. Script Único de Verificação (Recomendado)

No Windows PowerShell, na raiz do repositório:

```powershell
.\scripts\check.ps1
```

Para executar sem a etapa de cobertura (apenas durante ciclos rápidos de Red-Green):

```powershell
.\scripts\check.ps1 -SkipCoverage
```

## 2. Pipeline Completo de Gates (Ordem Exata)

1. **Formatação (`rustfmt`):**
   ```powershell
   cargo fmt --all --check
   ```
   Se falhar, formate com `cargo fmt --all`.

2. **Linting Estrito (`clippy`):**
   ```powershell
   cargo clippy --workspace --all-targets -- -D warnings
   ```
   - Os lints globais estão configurados em `[workspace.lints]` no `Cargo.toml` raiz (`pedantic`, `nursery`, `unwrap_used`, `expect_used`, `panic`, `todo`, `unimplemented`, `dbg_macro`, `missing_docs`).
   - Em módulos de teste (`#[cfg(test)]`), prefira assertions claras e helpers; se um lint de produção precisar ser relaxado estritamente dentro de testes, mantenha escopo local ao módulo de teste.

3. **Testes Unitários, de Integração e Doctests:**
   ```powershell
   cargo test --workspace
   ```

4. **Documentação (`rustdoc`):**
   ```powershell
   $env:RUSTDOCFLAGS = "-D warnings"
   cargo doc --workspace --no-deps
   ```
   Garante zero links quebrados em docstrings e 100% das APIs públicas documentadas.

5. **Cobertura >= 90% (`cargo-llvm-cov`):**
   ```powershell
   cargo llvm-cov --workspace --fail-under-lines 90
   ```

## 3. Instalação do `cargo-llvm-cov` (Setup Único na Máquina)

Se `cargo llvm-cov` ainda não estiver instalado:

```powershell
rustup component add llvm-tools-preview
cargo install cargo-llvm-cov --locked
```

## 4. Como Diagnosticar Cobertura Abaixo de 90%

1. Gere o relatório detalhado linha a linha ou HTML:
   ```powershell
   cargo llvm-cov --workspace --show-missing-lines
   # ou relatório visual em target/llvm-cov/html/index.html:
   cargo llvm-cov --workspace --html
   ```
2. Identifique ramos não cobertos (tipicamente branches `Err(...)`, condições de borda ou fallbacks).
3. **Nunca** exclua código de produção da cobertura para mascarar lacunas. Em vez disso:
   - Escreva testes para os cenários faltantes (ex.: injetando erros com fakes).
   - Remova código morto/inalcançável.
   - Mantenha `crates/agrag-cli/src/main.rs` mínimo (delegando toda a lógica para `crates/agrag-cli/src/lib.rs`, que é 100% testável).

Veja também: [[skills/rust-tdd-workflow/SKILL|Rust TDD Workflow]] e [[skills/roadmap-step-execution/SKILL|Roadmap Step Execution]].
