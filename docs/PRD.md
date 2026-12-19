# Product Requirements Document (PRD) — AGRAG / Obsidian-RAG v2.0

**Projeto:** Obsidian-RAG / **AGRAG** (*Alice's Graph Retrieval-Augmented Generation*)  
**Versão do Documento:** 2.0 (Refatoração Completa & Continuação em Rust)  
**Licença:** GNU AGPL v3.0  
**Status:** Pronto para Execução (Fase 0 Concluída)  
**Documentos Relacionados:**
- [Arquitetura Técnica](ARCHITECTURE.md)
- [Roadmap Passo a Passo (TDD)](ROADMAP.md)
- [PRD v1.0 (Visão Original)](Product%20Requirements%20Document%20PRD.md)
- [Regras de Engenharia (`AGENTS.md`)](../AGENTS.md)

---

## 1. Visão do Produto

Transformar vaults do Obsidian e bases de conhecimento baseadas em grafos em um **assistente de IA local, privado, rápido e consciente de contexto**.

O **AGRAG** combina busca léxica (BM25/n-gramas), busca semântica (vetores densos), **travessia de grafo** (wikilinks, backlinks, tags e hierarquia de cabeçalhos) e **consciência temporal** para responder perguntas com precisão rastreável — sem enviar notas privadas para serviços externos por padrão.

### 1.1 Problema que Resolvemos

1. **Busca manual exaustiva:** Em vaults grandes (centenas ou milhares de notas), encontrar relações implícitas entre notas, tags e referências cruzadas é lento e propenso a omissões.
2. **Perda de contexto em assistentes comuns:** LLMs genéricos não preservam a estrutura relacional do vault nem a evolução cronológica das ideias do usuário.
3. **Privacidade em risco:** Ferramentas em nuvem exigem upload de anotações pessoais, diários, pesquisas proprietárias e campanhas/projetos privados.
4. **Limitações de desempenho e manutenção da POC em Python:** A versão inicial em Python sofre com tempo alto de inicialização (`langchain_community`), consumo elevado de memória em hardware modesto, tipagem fraca e bugs estruturais de persistência.

### 1.2 Proposta de Solução (AGRAG v2.0 em Rust)

- **100% Open Source (AGPL v3) e Local-First (Safe Mode):** Executa integralmente na máquina do usuário com Ollama/modelos locais; qualquer provedor externo exige habilitação explícita e auditável.
- **Graph-Augmented RAG:** Explora links `[[wikilinks]]`, links Markdown relativos, backlinks, tags aninhadas e frontmatter YAML como sinais de primeira classe na recuperação.
- **Engine Nativa em Rust:** Binário único, tipagem estática forte, baixo consumo de RAM/CPU, indexação incremental baseada em hash de conteúdo (`SHA-256`) e persistência local embarcada (SQLite).
- **Engenharia Profissional com TDD:** Arquitetura Hexagonal (Ports & Adapters), cobertura de testes >= 90%, linting rigoroso (`clippy` pedantic + `rustfmt`) e documentação completa (`rustdoc`).

---

## 2. Diagnóstico do Estado Atual (Auditoria As-Is)

Antes de planejar a continuação, todo o repositório foi auditado linha a linha.

### 2.1 POC Legada em Python (`legacy-python/`)

**O que validou bem:**
- Pipeline híbrido conceitual: busca vetorial + BM25 + fusão ponderada + reranking.
- Integração local com Ollama (`/api/embeddings` com `bge-m3:567m` e `/api/generate` com `qwen3.5:9b`, `phi3`, `mistral`, etc.).
- Templates de prompt multilíngues (`prompts/query_prompt.json`), incluindo uso real em português (`phi3-rpg-pt`) e inglês (`mistral-vault-only`, `phi3-vault-only`, `general`).
- Registro de histórico de conversas (`ChatLogger`).

**Bugs e dívidas técnicas mapeadas:**
- **Caminhos absolutos quebrados:** Uso de `Path("/data/bm25/bm25.pkl")`, `Path("/data/docs.pkl")` e `Path("/data/vector_db")` (raiz do disco em vez de relativo ao diretório de dados).
- **Persistência incompleta:** `load_vector_db()` é um stub (`print("aaawwa")`) e `load_bm25_index()` não retorna o índice carregado.
- **Reranking silenciosamente desativado:** `HybridRetriever._load_model()` nunca era chamado em `retrieve()`, mantendo `self._model` como `None`.
- **Chunking quebrado/ausente:** `setup_indexes()` embutia arquivos inteiros sem chunking; `process_file()` tinha `return` dentro do primeiro ciclo do loop `for chunk in chunks`.
- **Recarregamento redundante:** `update_vault()` carregava todos os arquivos do vault três vezes seguidas.
- **Configuração acoplada a ambiente pessoal:** Caminho hardcoded `C:\workspace\rpg-guerrilha-urbana-back\fastapi\book` em `config.yaml`.
- **Blacklist não utilizada:** `prompts/black_list.json` continha typo (`"anaswer"`) e nunca era lido.

### 2.2 Protótipo Inicial em Rust (`v0.2.0`)

**O que já existia:**
- Leitura paralela de `.md` com `walkdir` + `rayon` (`src/load_vault/`).
- Estruturas iniciais `NoteMap`, `RawNote`, `Note`, `ContentChunk` (`src/models/`).
- Pré-processamento de texto (`normalize`, `tokenize`, `remove_stopwords`, `get_wiki_links`) com **26 testes unitários** (`src/utils/text_preprocess.rs`).
- Experimento de busca por n-gramas (`src/ngrams_search/`).

**Dívidas técnicas identificadas para refatoração imediata:**
- **Leitura duplicada de arquivos:** `load_vault_fn` lia o arquivo inteiro só para descartar o conteúdo e chamar `parse_note()`, que lia o arquivo novamente com `.expect()`.
- **Panics em produção:** Uso de `.unwrap()` e `.expect()` em parsing, regex e mutex.
- **Metadados imprecisos:** `rel_path` armazenava o caminho absoluto completo; `created_at`/`modified_at` usavam `Utc::now()` em vez dos timestamps do sistema de arquivos; `tags` preenchido com `vec!["none"]`.
- **Gargalos de performance:** Compilação de dois `Regex` em toda chamada de `get_wiki_links()`, reconstrução do `HashSet` de stopwords em toda chamada de `remove_stopwords()`, alocação morta de `ContentChunk` em `parse_note()`, reconstrução integral do índice invertido + `.clone()` de todo `NoteMap` a cada busca em `nlp_search_fn()`.
- **Suporte apenas a inglês nas stopwords:** Mesmo com vaults reais em português (`phi3-rpg-pt`).
- **Acoplamento no `main.rs`:** Caminho de vault (`C:\workspace\nlp_search\Bible Study Kit (v1)`) e query hardcoded; resultados impressos via `println!` sem retorno estruturado; apenas 1 resultado exibido.
- **Ausência de governança de qualidade:** Sem `lib.rs` / crates modulares, sem lints configurados, sem CI, sem medição de coverage, dependências declaradas e não usadas (`bm25`, `console`, `rand`).

---

## 3. Personas e Casos de Uso Principais

| Persona | Perfil do Vault | Necessidades Críticas |
| :--- | :--- | :--- |
| **Gestor de Conhecimento Pessoal (PKM)** | 500 a 10.000+ notas com muitos `[[wikilinks]]`, MOCs, diários datados e `#tags` | Respostas fundamentadas, navegação por conexões/backlinks, privacidade absoluta, índice incremental rápido |
| **Criador de Mundos / Mestre de RPG** | Vault em Português/Inglês com lore, personagens, sessões cronológicas e fichas | Suporte multilíngue (PT/EN), consciência temporal, prompt customizável, zero alucinação fora do cânone |
| **Desenvolvedor / Pesquisador Técnico** | Notas técnicas, cheat sheets, blocos de código, resumos de livros extensos | Preservação intacta de blocos de código, busca exata de termos técnicos, auto-resumo de notas grandes, citações por seção |

---

## 4. Requisitos Funcionais (FR)

### FR-01: Ingestão de Vault e Parser Obsidian Markdown
- **FR-01.1:** Descoberta recursiva de arquivos `.md` ignorando por padrão `.obsidian/`, `.trash/`, `.git/` e padrões configuráveis (globs).
- **FR-01.2:** Extração de metadados reais do sistema de arquivos (`created_at`, `modified_at`, `size_bytes`) e cálculo de `ContentHash` (`SHA-256`) para detecção incremental de alterações.
- **FR-01.3:** Normalização de caminhos relativos canônicos (separador `/` independente de OS, Windows/Linux/macOS).
- **FR-01.4:** Parsing completo de frontmatter YAML (`title`, `tags`, `aliases`, `created`, `updated` e propriedades arbitrárias), com tolerância a frontmatter ausente ou malformado (retornando aviso estruturado sem quebrar a ingestão).
- **FR-01.5:** Extração precisa de links Obsidian e Markdown:
  - `[[Nota]]`, `[[Nota#Seção]]`, `[[Nota|Alias]]`, `[[Nota#Seção|Alias]]`, `[[Pasta/Nota.md]]`, URL-encoded (`[[Nota%20Com%20Espaco]]`).
  - Embeds `![[Nota]]` e `![[Nota#Seção]]` diferenciados de links comuns.
  - Links Markdown relativos `[texto](./sub/nota.md#ancora)` (excluindo links externos `http://`, `https://`, `mailto:` etc.).
  - **Obrigatório:** Ignorar falsos positivos dentro de blocos de código cercados (`` ``` ``, `~~~`) e código inline (`` `...` ``).
- **FR-01.6:** Extração de `#tags` inline (incluindo tags hierárquicas `#rpg/npc/vilao`), mescladas e deduplicadas com tags do frontmatter, ignorando cabeçalhos Markdown (`# Titulo`), URLs (`#ancora`) e blocos de código.
- **FR-01.7:** Pré-processamento multilíngue (Inglês, Português e perfil Combinado/Nenhum), com normalização Unicode, remoção de pontuação configurável, preservação opcional de termos técnicos (`snake_case`, `kebab-case`, `C++`, `v2.0`) e stopwords compiladas uma única vez (`LazyLock`).

### FR-02: Grafo de Conhecimento (`VaultGraph`)
- **FR-02.1:** Construção de grafo direcionado contendo notas, links resolvidos, **backlinks** automáticos, **links pendentes/órfãos** (destinos inexistentes) e índice de `#tags` e `aliases`.
- **FR-02.2:** Resolução de destinos compatível com Obsidian: caminho exato → caminho relativo → match por nome de arquivo (case-insensitive) → match por `alias` de frontmatter, com desempate determinístico por caminho mais curto.
- **FR-02.3:** Travessia de grafo:
  - Vizinhança em N saltos (`1..=3`) seguindo links diretos, backlinks ou bidirecionalmente com fator de decaimento por distância.
  - Caminho mais curto entre duas notas.
  - Detecção de notas órfãs (sem links de entrada nem saída), hubs (maior grau) e componentes desconexos.
  - Detecção de referências cruzadas e sugestões de novas conexões/tags baseadas em similaridade léxica/semântica e co-ocorrência.
- **FR-02.4:** Consciência temporal: filtros por janela de data (`after`, `before`) e sinal opcional de recência (`temporal_decay`).

### FR-03: Chunking Consciente de Markdown e Hierarquia
- **FR-03.1:** Divisão hierárquica guiada por cabeçalhos Markdown (`#` até `######`), preservando o `heading_breadcrumb` (ex.: `["Campanha", "Facções", "Guerrilha"]`) em cada chunk.
- **FR-03.2:** Preservação atômica de blocos de código cercados e tabelas (não quebrar no meio de um bloco de código salvo quando exceder o limite rígido, marcando `has_code_block` e `code_languages`).
- **FR-03.3:** Suporte a janela deslizante com `max_chars`/`max_tokens` e `overlap` configuráveis.
- **FR-03.4:** Estratégia em dois níveis (coarse-to-fine): resumo/documento completo + chunks granulares para busca em segunda passagem em notas longas (livros, transcrições).

### FR-04: Motor de Recuperação Híbrida Multi-Sinal
- **FR-04.1 (Léxico — BM25 + Frases):** Índice invertido Okapi BM25 persistível (substituindo o índice efêmero de `ngrams_search`), com suporte a boost de correspondência exata de frase/n-gramas e termos técnicos.
- **FR-04.2 (Semântico — Vetorial):** Geração de embeddings em lote via `EmbeddingProvider` (Ollama por padrão) e busca por similaridade de cosseno (exata para vaults até ~50k chunks com SIMD/otimização limpa; preparável para índice aproximado HNSW via trait `VectorStore`).
- **FR-04.3 (Expansão por Grafo):** A partir dos documentos semente recuperados por BM25 + Vetor, expandir notas fortemente conectadas via wikilinks/backlinks/tags compartilhadas com pontuação ponderada por distância.
- **FR-04.4 (Fusão e Reranking):** Reciprocal Rank Fusion (RRF) determinístico combinando sinais (léxico, vetorial, grafo, temporal) com pesos configuráveis, seguido de porta opcional `Reranker`.
- **FR-04.5 (Explicabilidade e Citações):** Cada `SearchHit` expõe: `note_id`, caminho relativo, título, `heading_breadcrumb`, trecho do chunk, pontuação final e decomposição por sinal (`lexical`, `semantic`, `graph`, `temporal`, `rerank`).

### FR-05: Persistência Local e Indexação Incremental
- **FR-05.1:** Armazenamento embarcado em SQLite (`rusqlite`, modo WAL) dentro do diretório configurável de dados (padrão `./.agrag/` ou configurado em `agrag.toml`) — sem exigir servidor externo.
- **FR-05.2:** Versionamento explícito de schema (`schema_migrations`) e rastreamento do `embedding_model` e `embedding_dim` usados no índice (detectando divergência e orientando reindexação segura).
- **FR-05.3:** Indexação incremental: compara `(rel_path, modified_at, size, content_hash)`:
  - Notas inalteradas são puladas.
  - Notas modificadas atualizam apenas seus chunks, embeddings, entradas léxicas e arestas do grafo.
  - Notas removidas do disco são purgadas atomicamente (incluindo limpeza de backlinks).

### FR-06: Orquestração de LLM, Prompts, Guardrails e Memória
- **FR-06.1:** Porta `LlmProvider` com implementação local via Ollama (`/api/generate` e `/api/chat`, suporte a streaming e modo não-streaming, timeouts, retries com backoff exponencial para erros transitórios).
- **FR-06.2:** Motor de templates de prompt compatível com `prompts/query_prompt.json` (e suporte a TOML/JSON customizado), com injeção estruturada de citações (`[1] caminho/nota.md > Seção`), contexto formatado dentro do orçamento de tokens e instruções explícitas anti-alucinação.
- **FR-06.3:** Guardrails de entrada e saída:
  - Detecção de censura/recusa espúria e padrões de blacklist configuráveis (evoluindo e corrigindo `prompts/black_list.json`).
  - Verificação de contexto vazio/baixa confiança: se nenhum documento atingir o `min_score_threshold`, responder de forma transparente que a informação não foi encontrada no vault sem inventar resposta.
  - Citação obrigatória das notas usadas na resposta.
- **FR-06.4:** Orquestração avançada (pós-paridade): expansão de query opcional, auto-resumo de notas muito extensas durante indexação ou sob demanda, e memória conversacional persistente vinculada ao grafo (preferências e histórico de sessão).

### FR-07: Privacidade, Segurança e Auditoria
- **FR-07.1 (Safe Mode por padrão):** O cliente HTTP valida o endpoint antes de qualquer requisição; por padrão, permite **apenas** `localhost` / `127.0.0.1` / `[::1]`. Endpoints externos são bloqueados com erro explícito `PrivacyViolation` salvo se `privacy.allow_external_providers = true` e o host estiver na `allowed_hosts`.
- **FR-07.2 (Auditoria Transparente):** `AuditLogger` grava cada interação em JSONL estruturado (`timestamp`, `session_id`, `query`, `retrieved_sources`, `model`, `prompt_name`, `prompt_tokens`, `response_tokens`, `latency_ms`, `guardrail_flags`), sem jamais gravar segredos ou chaves de API.
- **FR-07.3 (Permissões de Escrita no Vault):** O AGRAG opera em modo **somente leitura** sobre o vault do Obsidian; futuras ações de recomendação/edição (sugerir tags/links) exigem confirmação explícita e log auditável.

### FR-08: Configuração Forte e Interface CLI
- **FR-08.1:** Configuração tipada em `agrag.toml` (validada no carregamento com mensagens de erro claras para caminhos inexistentes, pesos negativos, URLs inválidas etc.) + overrides via variáveis de ambiente (`AGRAG_*`) e flags CLI.
- **FR-08.2:** Comandos CLI (`agrag`):
  - `agrag init` — gera `agrag.toml` válido e verifica estrutura inicial.
  - `agrag index [--full]` — executa indexação incremental (ou completa) com resumo de notas adicionadas/atualizadas/removidas.
  - `agrag search "<query>" [--mode hybrid|lexical|semantic|graph] [--top-k N] [--json]` — busca sem acionar LLM, mostrando citações e scores detalhados.
  - `agrag ask "<query>" [--prompt NAME] [--no-stream]` — pergunta única com resposta fundamentada + lista de fontes utilizadas.
  - `agrag chat [--session ID]` — REPL conversacional interativo com histórico, comandos `/sources`, `/graph`, `/stats`, `/exit`.
  - `agrag graph <stats|orphans|neighbors|path|suggest>` — inspeção e exploração do grafo do vault.
  - `agrag doctor` — diagnóstico completo do ambiente (vault acessível, saúde do SQLite, conectividade com Ollama, disponibilidade dos modelos configurados).

---

## 5. Requisitos Não Funcionais (NFR) e Padrões de Engenharia

| Categoria | Requisito Obrigatório | Métrica / Gate de Verificação |
| :--- | :--- | :--- |
| **Metodologia** | TDD estrito (*Red → Green → Refactor*) em toda feature e correção de bug | Todo módulo novo começa por testes descritivos cobrindo múltiplos cenários |
| **Cobertura de Testes** | Cobertura mínima de **90%** (linhas e regiões) no workspace | `cargo llvm-cov --workspace --fail-under-lines 90` |
| **Linting & Formatação** | Zero warnings; Clippy `pedantic` + `nursery`; proibição de `unwrap`/`expect`/`panic`/`todo` em código de produção | `cargo fmt --all --check` e `cargo clippy --workspace --all-targets -- -D warnings` |
| **Documentação** | Documentação `rustdoc` completa em todas as APIs públicas (`#![deny(missing_docs)]`), com exemplos executáveis (doctests) | `cargo doc --workspace --no-deps` com `RUSTDOCFLAGS="-D warnings"` |
| **Arquitetura** | Workspace modular com Arquitetura Hexagonal (Ports & Adapters), domínio puro em `agrag-core` | `agrag-core` sem dependências de HTTP, SQLite, CLI ou FS direto |
| **Performance** | Otimizado para hardware modesto; zero clonagens desnecessárias de vault; regexes e stopwords estáticas | Indexação léxica + grafo de 1.000 notas em < 1s; cold start CLI < 100ms |
| **Portabilidade** | Windows (alvo primário), Linux e macOS; caminhos relativos normalizados com `/` | Testes automatizados com caminhos contendo espaços, acentos, Unicode e separadores Windows/POSIX |
| **Confiabilidade** | Erros tipados (`thiserror`) no núcleo/adaptadores e contexto rico (`anyhow`) na fronteira CLI; zero panics não controlados | Testes explícitos para IO errors, UTF-8 inválido, HTTP 5xx/timeouts, JSON corrompido |

---

## 6. Critérios de Aceitação de Release (v1.0 Rust)

O projeto atinge paridade e prontidão para substituir definitivamente a POC em Python quando:
1. Todos os passos das **Fases 0 a 7** do [Roadmap](ROADMAP.md) estiverem concluídos.
2. Cobertura medida no workspace >= **90%** com `cargo-llvm-cov`.
3. Pipeline CI (`fmt`, `clippy`, `test`, `doc`, `llvm-cov`) verde em 100% dos checks.
4. Suíte end-to-end com vault fixture realista (notas em PT e EN, wikilinks, aliases, tags, blocos de código, links quebrados) executa `index → search → graph → ask` (com mock Ollama) sem falhas.
5. `legacy-python/` pode ser removido sem perda de nenhuma funcionalidade existente na POC original.

---

## 7. Riscos e Mitigações

| Risco | Impacto | Mitigação |
| :--- | :--- | :--- |
| Escopo amplo (grafo + vetor + LLM + memória) atrasar entrega inicial | Alto | Entrega incremental vertical definida no [Roadmap](ROADMAP.md): busca léxica + grafo funcionando já na Fase 3, busca híbrida na Fase 5, chat completo na Fase 6 |
| Hardware local lento para embeddings/LLM | Médio | Indexação incremental por SHA-256, lote configurável, persistência em SQLite, busca léxica+grafo 100% utilizável mesmo sem Ollama ligado |
| Divergência de parsing de links do Obsidian | Médio | Fixture de testes cobrindo sintaxe oficial do Obsidian (aliases, headings, embeds, URL encoding, code fences, case-insensitivity) |
| Queda gradual de cobertura de testes | Médio | Gate obrigatório de 90% no CI e no script local `scripts/check.ps1`; TDD reforçado em `AGENTS.md` e skills |
| Vazamento de notas para rede externa | Crítico | Safe Mode habilitado por padrão com validação estrita de host no `agrag-llm` + testes unitários dedicados de bloqueio |
