---
name: obsidian-vault-parsing
description: >-
  Use this skill when implementing or testing Markdown parsing, wikilink
  extraction, YAML frontmatter, tags, chunking, or Obsidian link resolution in
  AGRAG. Documents exact Obsidian syntax rules, edge cases, and multilingual
  (PT/EN) text normalization invariants.
---

# Obsidian Vault Parsing & Knowledge Graph Rules

Referência de domínio para implementar parsing fiel ao comportamento real do **Obsidian** sem falsos positivos.

## 1. Descoberta de Arquivos no Vault

- Inclua apenas arquivos com extensão `.md` (case-insensitive: `.md`, `.MD`, `.Md`).
- Ignore por padrão os diretórios:
  - `.obsidian/` (configurações e plugins do Obsidian)
  - `.trash/` (lixeira local do Obsidian)
  - `.git/` (metadados Git)
- Normalize todo caminho relativo com `VaultPath`:
  - Sempre relativo à raiz do vault (nunca armazenar caminho absoluto do sistema).
  - Separador canônico `/` mesmo no Windows.
  - Remova prefixos redundantes `./`.

## 2. Regra de Ouro: Exclusão de Blocos de Código

Antes de extrair `[[wikilinks]]`, `![[embeds]]`, `[links](md)` ou `#tags`, identifique os spans de código:
- Blocos cercados com ```` ``` ```` (3+ crases) ou `~~~` (3+ tils) até a cerca de fechamento correspondente (ou EOF se não fechada).
- Código inline delimitado por N crases (`` `...` `` ou ```` ``...`` ````).
- **Nunca** emita links ou tags encontrados dentro desses spans.

## 3. Sintaxe de Links Suportada

| Sintaxe | Tipo (`LinkKind`) | Alvo (`target`) | Metadados Extras |
| :--- | :--- | :--- | :--- |
| `[[Nota]]` | `WikiLink` | `Nota` | — |
| `[[Nota#Seção]]` | `WikiLink` | `Nota` | `heading = Some("Seção")` |
| `[[Nota#^blk123]]` | `WikiLink` | `Nota` | `block_ref = Some("blk123")` |
| `[[Nota\|Apelido]]` | `WikiLink` | `Nota` | `alias = Some("Apelido")` |
| `[[Pasta/Nota.md#Sec\|Alias]]` | `WikiLink` | `Pasta/Nota` | `heading`, `alias` |
| `[[Minha%20Nota]]` | `WikiLink` | `Minha Nota` | URL-decoded (se `%ZZ` inválido, mantém literal) |
| `![[Nota]]` / `![[Nota#Sec]]` | `Embed` | `Nota` | Diferenciado de `WikiLink` |
| `[texto](./sub/Nota.md#sec)` | `Markdown` | `./sub/Nota` | Ignora se conter `://` ou `mailto:` |

**Casos de borda obrigatórios:**
- Links internos na própria nota `[[#Seção]]` não devem gerar destino vazio inválido.
- Links vazios `[[]]` ou `[txt]()` são ignorados com segurança.
- Strip de `.md` deve ser case-insensitive (`.md` e `.MD`).

## 4. Resolução de Links no `VaultGraph`

Ao resolver um `target` de link a partir da nota de origem, aplique esta ordem determinística:
1. Caminho relativo exato a partir da raiz do vault (case-insensitive, com ou sem `.md`).
2. Caminho relativo resolvido a partir da pasta da nota de origem (`./` ou `../`).
3. Correspondência pelo nome do arquivo sem extensão (`file_stem`, case-insensitive). Em empate entre subpastas, desempate deterministicamente pelo menor caminho lexicográfico.
4. Correspondência por `alias` declarado no frontmatter YAML (case-insensitive).
5. Se nenhum candidato existir, registre em `unresolved_links` (nunca lance erro fatal).

## 5. Frontmatter YAML e `#tags`

- Frontmatter só existe se o documento iniciar na linha 1 com `---` (permitindo BOM UTF-8 opcional) e fechar com `---` ou `...`.
- Frontmatter inválido não pode abortar a indexação da nota: emita um aviso estruturado (`ParseWarning`) e prossiga com o corpo do texto.
- Tags válidas: `#rust`, `#rpg/dnd-5e`, `#notas_2026`. Ignore `# Cabeçalho` (espaço após `#`), fragmentos de URL (`https://ex.com#top`) e código.

## 6. Pré-processamento Multilíngue (PT + EN)

- Vaults reais do projeto misturam **Português** e **Inglês** (ex.: campanhas de RPG em PT e notas técnicas em EN).
- Mantenha perfis configuráveis: `StopwordProfile::{English, Portuguese, EnglishAndPortuguese, None}`.
- Preservação segura de UTF-8: jamais faça slicing por índice de byte arbitrário em strings com acentos ou emojis (`str::is_char_boundary` ou iteradores `char_indices`).

Veja também: [[skills/rust-tdd-workflow/SKILL|Rust TDD Workflow]].
