# Roadmap de Desenvolvimento — AGRAG (Obsidian-RAG v2.0)

Este roadmap organiza toda a refatoração e continuação do projeto em **passos pequenos, ordenados e verificáveis**, sempre seguindo **TDD estrito (Red → Green → Refactor)**, cobertura mínima de **90%** e linting rigoroso.

> **Como executar qualquer passo:** consulte a skill `roadmap-step-execution` em [obsidian/skills/roadmap-step-execution/SKILL.md](../obsidian/skills/roadmap-step-execution/SKILL.md) e as regras em [AGENTS.md](../AGENTS.md).

---

## Resumo das Fases

| Fase | Foco | Status |
| :--- | :--- | :---: |
| **Fase 0** | Fundação, Workspace Modular, Linting, CI, Docs, Skills e Migração Base | ✅ Concluída |
| **Fase 1** | Parser Obsidian Completo (Frontmatter, Tags, Embeds, Code-Block Awareness, Multilíngue) | 🔄 Em andamento |
| **Fase 2** | Grafo de Conhecimento (`VaultGraph`) & Chunking Hierárquico Markdown-Aware | ⬜ Pendente |
| **Fase 3** | Persistência SQLite, Indexação Incremental (`SHA-256`) & Busca Léxica BM25 | ⬜ Pendente |
| **Fase 4** | Cliente Ollama Embeddings (Safe Mode) & Armazenamento Vetorial Local | ⬜ Pendente |
| **Fase 5** | Motor de Recuperação Híbrida (RRF + Graph Traversal + Temporal + Reranker) | ⬜ Pendente |
| **Fase 6** | Orquestração LLM, Prompts, Guardrails, Auditoria & Memória de Sessão | ⬜ Pendente |
| **Fase 7** | CLI Completo (`init`, `index`, `search`, `ask`, `chat`, `graph`, `doctor`) & E2E | ⬜ Pendente |
| **Fase 8** | Evolução AGRAG (Auto-Resumo, Sugestões de Grafo, Benchmarks & Remoção do Legado) | ⬜ Pendente |

---

## Gate Obrigatório ao Final de CADA Passo (Definition of Done)

Nenhum passo pode ser marcado como concluído (`[x]`) sem cumprir **todos** os itens abaixo:
1. Testes escritos **antes** da implementação (ciclo Red → Green → Refactor).
2. Cenários cobertos: caminho feliz, bordas, entradas inválidas/malformadas, Unicode (PT-BR/EN) e erros propagados sem `panic!`.
3. `cargo fmt --all --check` passa sem diffs.
4. `cargo clippy --workspace --all-targets -- -D warnings` passa com 0 warnings.
5. `cargo test --workspace` passa (unitários, integração e doctests).
6. `cargo doc --workspace --no-deps` (com `RUSTDOCFLAGS="-D warnings"`) passa sem warnings.
7. Cobertura >= **90%** (`cargo llvm-cov --workspace --fail-under-lines 90`).

---

## Fase 0 — Fundação e Prontidão (Setup Inicial)

- [x] **0.1 Arquivar POC Python em `legacy-python/`** com tabela de mapeamento de migração.
- [x] **0.2 Criar documentação base** (`docs/PRD.md`, `docs/ARCHITECTURE.md`, `docs/ROADMAP.md`).
- [x] **0.3 Criar governança para agentes** (`AGENTS.md`, `obsidian/skills/*`, `.agents/skills.json`).
- [x] **0.4 Estruturar Cargo Workspace** (`agrag-core`, `agrag-storage`, `agrag-llm`, `agrag-cli`) com `[workspace.lints]` estritos, `rustfmt.toml`, `clippy.toml`, `.editorconfig`, CI (`.github/workflows/ci.yml`) e scripts de verificação (`scripts/check.ps1`).
- [x] **0.5 Migrar e refatorar código Rust existente** (`text_preprocess`, `note_structure`, `load_vault`, `ngrams_search`) para a nova arquitetura hexagonal, eliminando `.unwrap()`/`expect()`, leitura dupla de arquivo, regexes recompiladas e clonagem completa do `NoteMap`, com cobertura >= 90%.

---

## Fase 1 — Parser Obsidian Completo & Pré-processamento Multilíngue

### [x] Passo 1.1 — Pré-processamento Multilíngue (EN / PT / Preservação Técnica)
- **Crate:** `agrag-core` (`text/normalize.rs`)
- **Objetivo:** Suportar remoção de acentos opcional (diacritics folding), perfis de idioma (`English`, `Portuguese`, `EnglishAndPortuguese`, `None`), preservação configurável de identificadores técnicos (`snake_case`, `kebab-case`, números de versão `v2.0`, `c++`).
- **Cenários de Teste TDD:**
  - Texto em português com acentuação (`"ação"`, `"coração"`, `"não"`, `"está"`).
  - Stopwords PT vs EN vs combinadas vs desativadas.
  - Termos técnicos preservados (`my_var`, `http-2`, `rust_1.98`, `C#`, `f32`).
  - Strings vazias, somente pontuação, somente espaços, emojis e caracteres CJK/Unicode.
- **Critério de Aceite:** `TextAnalyzer` configurável sem alocação repetida de `HashSet`; cobertura >= 95% no módulo.

### Passo 1.2 — Parser de Blocos de Código e Exclusão de Falsos Positivos
- **Crate:** `agrag-core` (`text/markdown.rs`)
- **Objetivo:** Identificar intervalos (byte spans) de blocos cercados (`` ``` `` e `~~~`, com ou sem linguagem, incluindo indentação e fechamento ausente até EOF) e código inline (`` `...` `` e ```` ``...`` ````) para que extratores de links e tags nunca capturem texto dentro de código.
- **Cenários de Teste TDD:**
  - `[[FakeLink]]` e `#fake_tag` dentro de bloco ```rust ... ``` são ignorados.
  - Código inline `` `[[NotALink]]` `` e `` `#not-a-tag` `` são ignorados.
  - Blocos cercados com `~~~` e cercas aninhadas (4 crases contendo 3 crases).
  - Bloco não fechado até EOF tratado graciosamente sem panic.
  - Links e tags imediatamente antes e depois de blocos de código são capturados corretamente.

### Passo 1.3 — Extração Completa de Links Obsidian (`WikiLink`, `Embed`, `Markdown`)
- **Crate:** `agrag-core` (`text/links.rs`, `model/link.rs`)
- **Objetivo:** Evoluir `extract_links` para retornar `Vec<ExtractedLink>` estruturado (`kind`, `target`, `heading`, `block_ref`, `alias`, `span`) suportando `![[Embed]]`, `[[Nota#^block-id|Alias]]`, `[txt](sub/nota.md#sec)`, ignorando externos (`http://`, `https://`, `mailto:`, `ftp:`) e blocos de código.
- **Cenários de Teste TDD:**
  - Todos os 26 cenários herdados + embeds `![[Imagem.png]]` e `![[Nota#Seção]]`.
  - Referências de bloco Obsidian `[[Nota#^abc123]]`.
  - Links Markdown com âncoras `[Ver](guia.md#instalacao)` e com espaços codificados `[Ver](minha%20nota.md)`.
  - Links dentro de code fences/inline ignorados.
  - Links malformados (`[[]]`, `[]( )`, `[[#only-heading]]`, `[[|only-alias]]`) não causam panic e são tratados de forma previsível.

### Passo 1.4 — Parser de Frontmatter YAML e Extração de `#tags`
- **Crate:** `agrag-core` (`text/frontmatter.rs`, `text/tags.rs`)
- **Objetivo:** Parsear bloco YAML delimitável por `---` no início do documento extraindo `title`, `tags` (lista ou string separada por vírgula/espaço), `aliases`, `created`/`updated` e campos extras; extrair `#tags` inline hierárquicas (`#projeto/rust/tdd`) e unificar/deduplicar com frontmatter.
- **Cenários de Teste TDD:**
  - Frontmatter completo com listas YAML, listas inline `[a, b]`, datas ISO-8601 e aliases.
  - Nota sem frontmatter; nota com `---` no meio do texto (regra horizontal não confundida com frontmatter).
  - Frontmatter com YAML inválido gera `ParseWarning` (sem descartar a nota inteira).
  - Tags inline válidas (`#rust`, `#rpg/dnd-5e`, `#pt_br`), ignorando `# Heading`, URLs `https://a.com#top`, cores hex `#ffffff` (quando isoladas ou em CSS) e blocos de código.
  - Deduplicação case-insensitive preservando normalização canônica.

### Passo 1.5 — Leitura de Vault com Metadados Reais, Filtros e Hash `SHA-256`
- **Crate:** `agrag-storage` (`fs_vault.rs`)
- **Objetivo:** Garantir que `FsVaultReader` leia cada arquivo uma única vez, compute `ContentHash` (`SHA-256`), capture `created_at`/`modified_at` reais do filesystem, normalize `VaultPath` relativo ao root do vault, ignore `.obsidian/`, `.trash/`, `.git/` e suporte padrões extras de exclusão + leitura paralela segura.
- **Cenários de Teste TDD:**
  - Vault aninhado com pastas `.obsidian`, `.trash`, `.git` (ignoradas) e subpastas válidas (incluídas).
  - Arquivos `.MD`, `.md`, `.Md` aceitos; `.txt`, `.png`, `.pdf` ignorados.
  - Arquivo com UTF-8 inválido reportado em relatório de erros sem abortar os demais arquivos.
  - Symlinks quebrados ou diretório inexistente retornam `StorageError` específico.
  - Mesma nota produz o mesmo `ContentHash`; alteração de 1 byte muda o hash.

---

## Fase 2 — Grafo de Conhecimento (`VaultGraph`) & Chunking Hierárquico

### Passo 2.1 — Construção do `VaultGraph` e Resolução de Links Estilo Obsidian
- **Crate:** `agrag-core` (`graph/`)
- **Objetivo:** Construir `VaultGraph` com resolução de links seguindo semântica Obsidian (caminho completo → caminho relativo → basename único/menor caminho → alias de frontmatter), computando automaticamente `outgoing_links`, `backlinks`, `unresolved_links` e índice invertido de `tags`.
- **Cenários de Teste TDD:**
  - Resolução direta por título (`[[Nota B]]`), por caminho (`[[pasta/Nota B]]`) e case-insensitive (`[[nota b]]`).
  - Resolução por `alias` definido no frontmatter.
  - Desambiguação determinística quando duas subpastas possuem notas com mesmo nome.
  - Links para notas inexistentes registrados como `unresolved_links` (sem erro/panic).
  - Self-links (`[[MesmaNota]]`) tratados sem entrar em loop infinito.
  - Backlinks simétricos para toda aresta resolvida.

### Passo 2.2 — Algoritmos de Travessia e Análise de Grafo
- **Crate:** `agrag-core` (`graph/traversal.rs`, `graph/analytics.rs`)
- **Objetivo:** Implementar vizinhança N-hop (`neighbors(note_id, max_hops, direction)` com decaimento de peso por salto), caminho mais curto (`shortest_path`), detecção de órfãos (`orphans`), ranking de hubs (`top_hubs`) e notas conectadas por tags em comum (`shared_tag_neighbors`).
- **Cenários de Teste TDD:**
  - Grafo linear `A -> B -> C -> D`: 1-hop vs 2-hop vs 3-hop, direções `Outgoing`, `Incoming`, `Both`.
  - Grafo com ciclos (`A -> B -> C -> A`): travessia termina sem revisitar nós infinitamente.
  - Componentes desconexos: `shortest_path` retorna `None`.
  - Grafo vazio e grafo de 1 nó.
  - Órfãos e hubs calculados com ordenação determinística em empates.

### Passo 2.3 — Chunker Hierárquico Markdown-Aware
- **Crate:** `agrag-core` (`chunking/`)
- **Objetivo:** Implementar `MarkdownChunker` que divide notas respeitando cabeçalhos `#..######`, mantem `heading_breadcrumb`, preserva blocos de código e tabelas intactos sempre que couberem no limite, aplica overlap configurável e anota metadados (`chunk_index`, `char_range`, `has_code_block`, `code_languages`).
- **Cenários de Teste TDD:**
  - Nota curta (< limite) gera exatamente 1 chunk preservando conteúdo exato.
  - Nota com hierarquia `# A > ## B > ### C` e volta para `## D` gera breadcrumbs exatos (`["A", "B", "C"]` e `["A", "D"]`).
  - Bloco de código grande no meio de uma seção não é partido ao meio quando cabe no limite.
  - Bloco de código maior que `max_chars` sofre split seguro em fronteira de linha/UTF-8 (nunca corta no meio de caractere multibyte!).
  - Overlap entre chunks consecutivos dentro da mesma seção funciona corretamente.
  - Nota vazia ou apenas frontmatter gera lista vazia de chunks (sem panic).

---

## Fase 3 — Persistência SQLite, Indexação Incremental & Busca Léxica BM25

### Passo 3.1 — Repositório SQLite com Migrações Versionadas
- **Crate:** `agrag-storage` (`sqlite/`)
- **Objetivo:** Criar `SqliteStore` (modo WAL, foreign keys ativadas) com tabela de migrações (`schema_version`) e persistência transacional de `notes`, `chunks`, `links`, `tags` e `index_metadata` (incluindo fingerprint do modelo de embedding).
- **Cenários de Teste TDD:**
  - Inicialização em banco em memória (`:memory:`) e em arquivo temporário.
  - Migração idempotente (executar duas vezes não falha nem duplica dados).
  - CRUD completo de notas + cascata de remoção em chunks/links/tags.
  - Round-trip fiel de todos os campos (timestamps UTC, Unicode, breadcrumbs, metadata).
  - Rollback atômico em caso de erro no meio de uma transação.

### Passo 3.2 — Serviço de Indexação Incremental (`IndexService`)
- **Crate:** `agrag-core` (`service/index.rs`) + `agrag-storage`
- **Objetivo:** Orquestrar `FsVaultReader` + Parser + Chunker + `NoteRepository` comparando `(VaultPath, ContentHash)` para processar apenas notas adicionadas, modificadas ou removidas, retornando `IndexReport` detalhado (`added`, `updated`, `unchanged`, `removed`, `warnings`, `duration`).
- **Cenários de Teste TDD:**
  - Primeira indexação: todas as notas marcadas como `added`.
  - Segunda indexação sem mudanças: 100% `unchanged` (zero re-chunking / zero re-embedding).
  - Edição de 1 nota: apenas 1 `updated`, demais `unchanged`.
  - Exclusão de 1 nota: 1 `removed`, chunks e backlinks limpos.
  - Renomeação de arquivo: detectada como remoção + adição com grafo consistente.
  - Flag `--full` força reconstrução completa.

### Passo 3.3 — Motor de Busca Léxica Okapi BM25 Persistível + Boost de Frase
- **Crate:** `agrag-core` (`retrieval/bm25.rs`) + `agrag-storage`
- **Objetivo:** Implementar índice invertido Okapi BM25 (parâmetros configuráveis `k1`, `b`) sobre chunks/notas com persistência no SQLite e boost opcional para correspondência exata de frase/n-gramas (substituindo e evoluindo o protótipo `ngrams_search`).
- **Cenários de Teste TDD:**
  - Documento com maior frequência do termo raro pontua acima de documento com termo comum (IDF).
  - Normalização por comprimento de documento (`b > 0`): documento conciso supera documento diluído.
  - Consulta em português com acentos e stopwords retorna documentos relevantes.
  - Busca por termo técnico exato (`fn parse_note`, `SHA-256`) recebe boost adequado.
  - Query vazia ou somente stopwords retorna lista vazia (sem NaN ou divisão por zero).
  - Atualização/remoção incremental de documento mantém `avgdl` e `df` consistentes.

---

## Fase 4 — Embeddings Locais (Ollama + Safe Mode) & Vector Store

### Passo 4.1 — Política de Privacidade (`SafeModeGuard`)
- **Crate:** `agrag-llm` (`privacy.rs`)
- **Objetivo:** Implementar validação rigorosa de URLs antes de qualquer requisição de rede: modo padrão aceita apenas loopback (`localhost`, `127.0.0.1`, `::1`); hosts externos exigem `allow_external_providers = true` e match explícito em `allowed_hosts`.
- **Cenários de Teste TDD:**
  - `http://localhost:11434`, `http://127.0.0.1:11434`, `http://[::1]:11434` permitidos em Safe Mode.
  - `https://api.openai.com`, `http://192.168.1.50:11434`, `http://evil.localhost.attacker.com` **bloqueados** com `LlmError::PrivacyViolation`.
  - URLs malformadas ou esquemas inválidos (`file://`, `javascript:`) rejeitados.
  - Host externo permitido apenas quando `allow_external_providers = true` E incluído em `allowed_hosts`.

### Passo 4.2 — Adaptador `OllamaEmbeddingProvider` (Async + Retries + Validação de Dimensão)
- **Crate:** `agrag-llm` (`ollama.rs`)
- **Objetivo:** Implementar trait `EmbeddingProvider` falando com Ollama (`/api/embed` / `/api/embeddings`), validando `SafeModeGuard`, dimensão consistente dos vetores, timeouts e retries em falhas transitórias (`502/503/timeout`), testado integralmente com servidor HTTP mock local.
- **Cenários de Teste TDD:**
  - Embedding de query única e de lote de documentos retorna vetores válidos.
  - Resposta sem campo `embedding`, vetor vazio ou com `NaN`/`Infinity` retorna `LlmError::InvalidResponse`.
  - Erro HTTP 404 (modelo não baixado no Ollama) retorna erro claro indicando `ollama pull <model>`.
  - Erro transitório 503 seguido de 200 tem sucesso após retry.
  - Timeout respeitado e reportado como `LlmError::Timeout`.
  - Endpoint externo bloqueado antes mesmo de abrir socket.

### Passo 4.3 — `SqliteVectorStore` com Busca por Similaridade de Cosseno
- **Crate:** `agrag-storage` (`sqlite/vector.rs`)
- **Objetivo:** Persistir vetores `Vec<f32>` (em blob compacto little-endian + norma pré-calculada) associados a `ChunkId`, modelo e dimensão; implementar busca `top_k` por similaridade de cosseno com filtro opcional de `NoteId`s e detecção de incompatibilidade de dimensão/modelo.
- **Cenários de Teste TDD:**
  - Vetor idêntico tem similaridade `~1.0`, ortogonal `~0.0`, oposto `~-1.0`.
  - Vetor nulo (norma 0) não produz `NaN`.
  - Dimensão incompatível (ex.: query 768 vs índice 1024) retorna `StorageError::DimensionMismatch`.
  - Ordenação determinística com `top_k` maior, menor e igual ao número de vetores armazenados.
  - Exclusão de nota remove seus vetores correspondentes.

---

## Fase 5 — Motor de Recuperação Híbrida (Graph-Augmented RAG)

### Passo 5.1 — Fusão RRF (Reciprocal Rank Fusion) e Decomposição de Scores
- **Crate:** `agrag-core` (`retrieval/fusion.rs`)
- **Objetivo:** Combinar rankings de múltiplas fontes (BM25 + Vetorial + Grafo + Temporal) usando RRF ponderado (`weight / (k + rank)`), deduplicando por `ChunkId`/`NoteId` e populando `ScoreBreakdown` completo para explicabilidade.
- **Cenários de Teste TDD:**
  - Documento presente no topo de ambos (BM25 e Vetor) supera documento forte em apenas um.
  - Pesos zero (`vector_weight = 0.0`) reproduzem busca puramente léxica e vice-versa.
  - Uma das listas vazia (ex.: busca sem Ollama disponível) degrada graciosamente sem falhar.
  - Desempate determinístico por `ChunkId`/`VaultPath`.

### Passo 5.2 — Expansão por Grafo & Sinal Temporal no Retrieval
- **Crate:** `agrag-core` (`retrieval/graph_boost.rs`, `retrieval/temporal.rs`)
- **Objetivo:** Expandir resultados semente navegando 1–2 saltos no `VaultGraph` (links diretos, backlinks e tags compartilhadas) com decaimento por salto; aplicar filtro temporal opcional (`after`/`before`) e boost de recência configurável.
- **Cenários de Teste TDD:**
  - Nota conectada diretamente a dois hits semente sobe no ranking graças ao `graph_score`.
  - Nota a 3 saltos fora do `max_hops = 2` não recebe boost indevido.
  - Filtro temporal exclui notas fora da janela; recência favorece notas mais recentes quando ativada.
  - Modo `graph_weight = 0.0` mantém comportamento idêntico ao híbrido clássico.

### Passo 5.3 — Porta `Reranker` e Serviço `HybridRetriever`
- **Crate:** `agrag-core` (`service/retrieve.rs`) + `agrag-llm` (`reranker.rs`)
- **Objetivo:** Orquestrar todo o pipeline de recuperação (coarse pool → fusão RRF → expansão de grafo → temporal → reranking opcional com fallback seguro em caso de erro do reranker), entregando `Vec<SearchHit>` com citações prontas.
- **Cenários de Teste TDD:**
  - Pipeline completo com fakes em memória (BM25 + Vetor + Grafo + Reranker).
  - Falha do `Reranker` registra aviso e retorna o ranking pré-rerank (degradação graciosa — corrigindo a fragilidade da POC).
  - `top_k_pool` vs `top_k` final respeitados.
  - Busca em dois estágios (documento → melhores chunks da nota) validada.

---

## Fase 6 — Orquestração LLM, Prompts, Guardrails, Auditoria e Sessões

### Passo 6.1 — Motor de Templates de Prompt & Montagem de Contexto com Orçamento
- **Crate:** `agrag-llm` (`prompt.rs`) + `agrag-core`
- **Objetivo:** Carregar templates de `prompts/query_prompt.json` (e overrides customizados), montar contexto numerado com citações (`[1] caminho/nota.md > Seção`), truncar com segurança em fronteira de caractere/sentença respeitando `max_context_chars` e validar placeholders `{context}`/`{query}`.
- **Cenários de Teste TDD:**
  - Carregamento de todos os templates reais em `prompts/query_prompt.json` (`mistral-vault-only`, `phi3-vault-only`, `general`, `phi3-rpg-pt`).
  - Template inexistente retorna erro listando os templates disponíveis.
  - Truncagem em texto multibyte (acentos/emojis) nunca gera panic.
  - Montagem de citações preserva ordem dos hits e metadados de origem.

### Passo 6.2 — Guardrails (Confiança Mínima, Blacklist e Anti-Alucinação)
- **Crate:** `agrag-llm` (`guardrails.rs`)
- **Objetivo:** Implementar:
  1. **Pre-generation guardrail:** se nenhum hit atingir `min_score_threshold`, retorna resposta padronizada no idioma configurado (PT/EN) informando que não há evidência no vault, sem gastar chamada ao LLM.
  2. **Post-generation guardrail:** detecta frases de recusa/censura espúria configuradas em `prompts/black_list.json` (suportando formato estruturado e retrocompatibilidade), marca flags de auditoria e aplica fallback configurável.
- **Cenários de Teste TDD:**
  - Contexto vazio ou abaixo do limiar dispara resposta segura sem chamar `LlmProvider`.
  - Resposta contendo item da blacklist é sinalizada e tratada corretamente.
  - Resposta válida passa inalterada com lista de fontes anexada.
  - Arquivo de blacklist vazio ou ausente funciona sem erro.

### Passo 6.3 — Adaptador `OllamaLlmProvider` & Caso de Uso `AskService`
- **Crate:** `agrag-llm` (`ollama.rs`) + `agrag-core` (`service/ask.rs`)
- **Objetivo:** Implementar geração via Ollama (`/api/generate` e `/api/chat`), retornando resposta + métricas (`prompt_tokens`, `response_tokens`, `latency_ms`), respeitando `SafeModeGuard`, temperatura, `top_p`, `top_k`, `repeat_penalty`.
- **Cenários de Teste TDD:**
  - Geração bem-sucedida com mock HTTP captura resposta e contagem de tokens.
  - Parâmetros de geração serializados corretamente no payload.
  - Erro HTTP 500, JSON malformado e timeout retornam `LlmError` apropriado.
  - `AskService` integra `HybridRetriever` + Prompt + Guardrails + `LlmProvider` + `AuditLogger`.

### Passo 6.4 — `AuditLogger` Estruturado (JSONL) e Memória Conversacional de Sessão
- **Crate:** `agrag-storage` (`audit_log.rs`, `sqlite/sessions.rs`) + `agrag-core`
- **Objetivo:** Gravar cada turno em log JSONL append-only auditável (criando diretórios automaticamente, resolvendo bug da POC) e persistir histórico de sessão + notas referenciadas em SQLite para continuidade conversacional.
- **Cenários de Teste TDD:**
  - Criação automática de diretório pai e escrita válida em JSONL (cada linha parseável como JSON).
  - Histórico multi-turno recupera as últimas N interações na ordem correta.
  - Janela de histórico respeita limite de contexto configurado.
  - Campos sensíveis nunca são persistidos em texto claro no log.

---

## Fase 7 — Configuração Tipada, CLI Completo e Testes End-to-End

### Passo 7.1 — Configuração Tipada `AgragConfig` (`agrag.toml` + Env + Validação)
- **Crate:** `agrag-cli` (`config.rs`)
- **Objetivo:** Deserializar `agrag.toml` com valores padrão sensatos, overrides via `AGRAG_*` e validação completa no carregamento (pesos válidos, URL válida, `top_k > 0`, `chunk_overlap < chunk_size`).
- **Cenários de Teste TDD:**
  - Parse de `agrag.example.toml` passa sem erros.
  - Defaults aplicados para campos opcionais omitidos.
  - Overrides de variáveis de ambiente sobrescrevem valores do arquivo.
  - Configurações inválidas (`chunk_overlap >= chunk_size`, `temperature < 0`, `top_k == 0`) falham com mensagem descritiva.

### Passo 7.2 — Subcomandos CLI (`init`, `index`, `search`, `ask`, `chat`, `graph`, `doctor`)
- **Crate:** `agrag-cli` (`commands/`)
- **Objetivo:** Implementar CLI completo com `clap`, saída humana limpa e modo `--json` para automação, REPL interativo com comandos `/sources`, `/graph`, `/stats`, `/exit` e `agrag doctor` para diagnóstico rápido.
- **Cenários de Teste TDD:**
  - Parsing de flags e subcomandos válidos e inválidos.
  - `agrag init` gera config válida e recusa sobrescrever sem `--force`.
  - `agrag index`, `agrag search --json`, `agrag graph stats/orphans/neighbors/path` executados contra vault temporário real.
  - `agrag doctor` reporta claramente quando vault existe/falta e quando Ollama está offline.

### Passo 7.3 — Suíte End-to-End (Vault Fixture Multilíngue PT/EN)
- **Crate:** `crates/agrag-cli/tests/`
- **Objetivo:** Criar fixture realista de vault Obsidian em `tests/fixtures/sample_vault/` (notas em PT e EN, frontmatter, aliases, wikilinks, backlinks, links quebrados, tags hierárquicas, blocos de código) e validar o fluxo completo `index → incremental reindex → search → graph → ask (com mock Ollama) → audit log`.
- **Cenários de Teste TDD:**
  - Fluxo completo sem falhas, com verificação das citações retornadas e do JSONL de auditoria.
  - Busca híbrida encontra nota via sinônimo (vetor), termo exato (BM25) e conexão de grafo (wikilink).

---

## Fase 8 — Evolução AGRAG & Limpeza Final

- [ ] **8.1 Sugestões Inteligentes de Grafo (`agrag graph suggest`)** — recomendar novos links e tags com base em similaridade semântica/léxica entre notas não conectadas.
- [ ] **8.2 Auto-Resumo de Notas Extensas** — resumo automático opt-in para notas acima de limiar configurável (ex.: livros inteiros), armazenado como metadado indexável.
- [ ] **8.3 Expansão de Query via LLM (Opt-in)** — reescrita/decomposição de perguntas complexas antes da busca híbrida.
- [ ] **8.4 Benchmarks de Performance (`criterion`)** — medir ingestão de 1k/10k notas, latência de busca BM25/Vetorial/Grafo e consumo de memória.
- [ ] **8.5 Remoção definitiva de `legacy-python/`** e atualização final do `readme.md` para release **v1.0.0**.
