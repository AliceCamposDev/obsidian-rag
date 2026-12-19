---
name: roadmap-step-execution
description: >-
  Use this skill when starting or continuing work on the next step of
  docs/ROADMAP.md in AGRAG. Provides the exact step-by-step execution protocol
  from planning through TDD implementation, quality gates, and roadmap updates.
---

# Roadmap Step Execution Protocol

Use este protocolo sempre que for executar o próximo passo de [docs/ROADMAP.md](../../../docs/ROADMAP.md).

## 1. Preparação (Antes de Escrever Código)

1. Leia o passo alvo em `docs/ROADMAP.md` (Crate, Objetivo, Cenários de Teste TDD, Critério de Aceite).
2. Leia as seções correspondentes em `docs/PRD.md` e `docs/ARCHITECTURE.md` para confirmar contratos e fronteiras de crates.
3. Carregue as skills relevantes:
   - Sempre: `rust-tdd-workflow` e `rust-clean-architecture`.
   - Se envolver Markdown/links/tags/vault: `obsidian-vault-parsing`.
4. Verifique se existem referências comportamentais úteis em `legacy-python/` (apenas leitura; jamais copie bugs ou padrões legados).

## 2. Execução Disciplinada (TDD)

1. Defina/estenda traits em `agrag-core::ports` ou tipos em `agrag-core::model` primeiro, se necessário.
2. Escreva **todos** os cenários de teste listados no passo do roadmap (mais quaisquer bordas descobertas) **antes** da implementação.
3. Confirme a fase **Red** rodando `cargo test -p <crate>`.
4. Implemente de forma limpa e idiomática até atingir **Green** em `cargo test --workspace`.
5. Faça **Refactor** garantindo:
   - Zero `unwrap()`/`expect()`/`panic!()` em produção.
   - Funções pequenas, nomes claros, zero clones redundantes.
   - Documentação `rustdoc` completa (`///` + `# Errors` + `# Examples`) em toda API pública adicionada ou alterada.

## 3. Verificação Obrigatória (Definition of Done)

Execute a skill [[skills/quality-gates-and-coverage/SKILL|quality-gates-and-coverage]]:

```powershell
.\scripts\check.ps1
```

Todos os 5 gates devem passar:
- `cargo fmt --all --check`
- `cargo clippy --workspace --all-targets -- -D warnings`
- `cargo test --workspace`
- `cargo doc --workspace --no-deps` (com `RUSTDOCFLAGS="-D warnings"`)
- `cargo llvm-cov --workspace --fail-under-lines 90`

## 4. Encerramento do Passo

1. Marque o passo concluído em `docs/ROADMAP.md` (e atualize o resumo da tabela de fases se a fase terminou).
2. Se uma decisão arquitetural relevante foi tomada, registre uma nova linha na tabela de ADRs em `docs/ARCHITECTURE.md`.
3. Apresente ao usuário um resumo objetivo: o que foi implementado, quantos testes foram adicionados, percentual de cobertura alcançado e qual é o próximo passo do roadmap.
