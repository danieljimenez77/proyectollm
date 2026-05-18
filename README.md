> **LIACD – Trabalho Prático #1** | Ano Letivo 2025/2026
> Reconstrução de trajetórias a partir de eventos anónimos de visão computacional + geração automática de inteligência operacional com LLM.

---

## Índice

- [Descrição do Projeto](#descrição-do-projeto)
- [Arquitetura do Pipeline](#arquitetura-do-pipeline)
- [Estrutura do Repositório](#estrutura-do-repositório)
- [Requisitos](#requisitos)
- [Instalação](#instalação)
- [Configuração da API](#configuração-da-api)
- [Execução Completa](#execução-completa)
- [Módulos em Detalhe](#módulos-em-detalhe)
- [Avaliação](#avaliação)
- [Formato de Dados](#formato-de-dados)
- [Decisões de Design](#decisões-de-design)

---

## Descrição do Projeto

Uma loja de retalho gera continuamente eventos de deteção através de visão computacional. Cada evento regista que **alguém** entrou, permaneceu ou abandonou uma zona — mas sem identidade: o sistema não sabe se a pessoa nos frescos às 14h32 é a mesma que esteve na limpeza às 14h28.

Este pipeline resolve esse problema em quatro fases:

1. **Reconstrução de trajetórias** (`stitcher.py`) — associa eventos anónimos a pessoas sintéticas mediante heurísticas de tracking multi-objeto
2. **Análise quantitativa** (`analytics.py`) — calcula métricas de tráfego, zonas, funil e anomalias
3. **Geração de insights** (`insights.py`) — utiliza um LLM para produzir insights acionáveis em linguagem natural
4. **Relatório semanal** (`report.py`) — gera um briefing executivo em Markdown pronto para o gestor de loja

---

## Arquitetura do Pipeline

```
events.csv
    |
    v
+-------------+
| stitcher.py |  Reconstrução heurística de trajetórias
|             |  (Multi-Object Tracking simplificado)
+------+------+
       | journeys.csv
       v
+--------------+
| analytics.py |  Pipeline analítico Python puro
|              |  (tráfego, zonas, funil, anomalias)
+------+-------+
       | metrics.json
       v
+-------------+
| insights.py |  Motor LLM — Groq (llama-3.3-70b-versatile)
|             |  Estratégias A (zero-shot) e B (few-shot)
+------+------+
       | insights.json
       v
+-----------+
| report.py |  Gerador de relatório semanal em Markdown
+------+----+
       | weekly_report.md
       v
  Briefing pronto para o gestor
```

**Princípio fundamental:** o LLM nunca acede aos dados em bruto nem executa cálculos. Recebe apenas métricas pré-calculadas em JSON e é responsável exclusivamente pela síntese em linguagem natural.

---

## Estrutura do Repositório

```
tp1/
+-- README.md                   <- Este ficheiro
+-- requirements.txt            <- Dependências com versões exatas
|
+-- data/
|   +-- events.csv              <- Dataset de entrada (250k eventos)
|
+-- src/
|   +-- stitcher.py             <- Módulo 1: Reconstrução de trajetórias
|   +-- analytics.py            <- Módulo 2: Pipeline analítico
|   +-- insights.py             <- Módulo 3: Motor de insights LLM
|   +-- report.py               <- Módulo 4: Gerador de relatório
|
+-- prompts/
|   +-- zero_shot_A.txt         <- Prompt estratégia A (zero-shot)
|   +-- few_shot_B.txt          <- Prompt estratégia B (few-shot)
|
+-- output/
|   +-- journeys.csv            <- Trajetórias reconstruídas
|   +-- metrics.json            <- Métricas calculadas
|   +-- insights.json           <- Insights do LLM
|   +-- weekly_report.md        <- Relatório semanal
|
+-- evaluate.py                 <- Harness de avaliação
```

---

## Requisitos

- **Python** 3.10 ou superior
- **Sistema operativo:** Windows, macOS ou Linux
- **Conta no Groq Cloud** (gratuita, sem cartão de crédito): [console.groq.com](https://console.groq.com)
- **RAM mínima recomendada:** 4 GB (o dataset completo carrega ~500 MB em memória)

> AVISO: **Não é necessária GPU.** O pipeline de stitching e analytics corre integralmente em CPU. O LLM utiliza a API do Groq na nuvem.

---

## Instalação

### 1. Clonar ou descomprimir o repositório

```bash
cd "Projeto LLM"
```

### 2. Instalar dependências

```bash
pip install -r requirements.txt
```

`requirements.txt`:
```
pandas>=2.0.0
numpy>=1.24.0
groq>=0.9.0
requests>=2.31.0
```

### 3. Verificar instalação

```bash
python -c "import pandas, numpy, groq; print('OK')"
```

---

## Configuração da API

O pipeline utiliza o **Groq Cloud** como backend LLM. É gratuito e não requer cartão de crédito.

### Obter a API Key

1. Regista-te em [console.groq.com](https://console.groq.com)
2. Acede a **API Keys -> Create API Key**
3. Copia a key (começa por `gsk_...`)

### Configurar a key

**Opção A — Variável de ambiente (recomendado):**

```bash
# Windows
set GROQ_API_KEY=gsk_a_tua_key_aqui

# macOS / Linux
export GROQ_API_KEY=gsk_a_tua_key_aqui
```

**Opção B — Argumento em cada comando:**

```bash
python insights.py --api-key gsk_a_tua_key_aqui
python report.py   --api-key gsk_a_tua_key_aqui
```

> AVISO: **Nunca coloques a tua API key no código nem no chat.** Usa sempre a variável de ambiente ou o argumento `--api-key`.

### Modelo utilizado

```
llama-3.3-70b-versatile  (Groq, plano gratuito)
```

Tempo de resposta aproximado: **3–8 segundos** por chamada.

---

## Execução Completa

Posiciona-te sempre na pasta raiz do projeto antes de executar:

```bash
cd "C:\Users\o_teu_utilizador\Projeto LLM"
```

### Pipeline completo (por ordem)

```bash
# Módulo 1 — Reconstrução de trajetórias
python stitcher.py --input data/events.csv --output output/journeys.csv

# Módulo 2 — Pipeline analítico
python analytics.py --input output/journeys.csv --output output/metrics.json

# Módulo 3 — Insights com LLM (estratégia B por defeito)
python insights.py --input output/metrics.json --output output/insights.json --api-key gsk_...

# Módulo 4 — Relatório semanal
python report.py --input output/insights.json --output output/weekly_report.md --api-key gsk_...
```

### Opções adicionais

```bash
# Comparar estratégias A (zero-shot) vs B (few-shot)
python insights.py --comparar --api-key gsk_...

# Mudar modelo LLM
python insights.py --modelo llama-4-scout-17b-16e-instruct --api-key gsk_...

# Ativar logging detalhado em qualquer módulo
python stitcher.py --input data/events.csv --output output/journeys.csv --debug

# Gerar relatório em português (alterar IDIOMA em report.py)
# Editar a linha: IDIOMA = "pt"
```

---

## Módulos em Detalhe

### `stitcher.py` — Reconstrução de Trajetórias

Implementa um algoritmo inspirado em **Multi-Object Tracking (MOT)** com associação heurística de dados.

**Algoritmo:**
1. Ordena todos os eventos cronologicamente
2. Para cada evento, procura tracks ativas compatíveis (janela de `MAX_ACTIVE_WINDOW=300`)
3. Calcula um score de compatibilidade ponderado:
   - **Temporal (55%)** — intervalo desde o último evento da track
   - **Espacial (25%)** — plausibilidade da transição entre zonas
   - **Demográfico (20%)** — consistência de género e idade (sinal suave, com ruído)
4. Atribui ao melhor candidato se superar `MIN_MATCH_SCORE=0.25`, ou cria uma nova track
5. Fecha tracks por timeout (`GAP_CLOSE=180s`) ou chegada a zona terminal

**Limiares temporais:**

| Intervalo | Interpretação |
|-----------|--------------|
| 0–20 s    | Normal |
| 20–60 s   | Plausível |
| 60–180 s  | Suspeito |
| > 180 s   | Fecha a track |

**Métricas de saída:**
- Total de tracks criadas
- Cobertura (% eventos atribuídos)
- Comprimento médio das trajetórias
- Distribuição de intervalos

---

### `analytics.py` — Pipeline Analítico

Calcula todas as métricas que o LLM irá receber. Nunca invoca o LLM.

**Métricas calculadas:**

| Módulo | Conteúdo |
|--------|----------|
| Tráfego | Visitantes únicos por dia/hora, hora de pico, duração média da visita |
| Zonas | Tráfego, dwell time, taxa de paragem, top-10 sequências |
| Funil | Conversão entrada->caixa, drop-off por zona, perfil sem compra |
| Demográficos | Distribuição género/idade por hora, dwell por segmento |
| Anomalias | Desvios >2o vs. baseline de 6 dias em tráfego e dwell |
| Qualidade | Consistência, completude e plausibilidade do stitching |

---

### `insights.py` — Motor de Insights LLM

Implementa e compara duas estratégias de prompting:

**Estratégia A — Zero-shot:**
- Instrução direta com schema de output e dados
- Mais rápida, menos guiada

**Estratégia B — Few-shot (por defeito):**
- 4 exemplos de insights bons e maus antes do pedido
- Produz insights mais específicos e acionáveis

**Comparação quantitativa** com `--comparar`:

| Critério | Descrição |
|----------|-----------|
| Campos completos | Todos os campos obrigatórios presentes |
| Tem números | A observação contém dados concretos |
| Recomendação detalhada | >= 10 palavras na recomendação |
| Confiança definida | Campo `confiança` > 0 |

**Resultados obtidos no dataset de treino:**

| Estratégia | Score qualidade | % com números |
|------------|----------------|---------------|
| A (zero-shot) | 0.750 | 80% |
| B (few-shot)  | 0.950 | 80% |

---

### `report.py` — Relatório Semanal

Gera `weekly_report.md` com 6 secções através de **6 chamadas LLM independentes**:

1. Resumo executivo (máx. 150 palavras)
2. Performance de tráfego
3. Análise de zonas
4. Funil de clientes
5. Anomalias da semana
6. Recomendações para a semana seguinte

Cada secção tem o seu próprio prompt focalizado para maximizar a qualidade.
O cabeçalho e o rodapé são gerados em Python puro (sem LLM) para garantir precisão dos metadados.

---

## Avaliação

O harness de avaliação executa-se com um único comando:

```bash
python evaluate.py --data events_validation.csv --output evaluation_report.json --api-key gsk_...
```

O dataset `events_validation.csv` é fornecido pelo professor no momento da entrega.

### Métricas avaliadas automaticamente

| Métrica | Descrição | Limiar |
|---------|-----------|--------|
| **Consistência** | % trajetórias sem sobreposição temporal | 100% |
| **Cobertura** | % eventos atribuídos a alguma trajetória | >= 80% |
| **Completude** | % trajetórias com entrada Z_E e saída Z_E/Z_CK | >= 30% |
| **Plausibilidade temporal** | Mediana dos intervalos entre zonas | <= 60 s |
| **Deteção de anomalias** | % anomalias de metrics.json mencionadas nos insights | >= 50% |
| **Precisão numérica** | % números nos insights verificáveis nas métricas | >= 50% |

### Exemplo de output do harness

```
============================================================
  EVALUATION REPORT — RETAIL INTELLIGENCE PIPELINE
============================================================

EXECUCAO DO PIPELINE
------------------------------------------------------------
  stitcher        OK    (47.3 s)
  analytics       OK    (12.1 s)
  insights        OK    (8.4 s)

METRICAS DE STITCHING
------------------------------------------------------------
  Consistencia temporal           100.0%
  Cobertura de eventos             94.2%
  Completude trajetorias           38.7%
  Plausibilidade (mediana gap)     14.3s

METRICAS DE LLM
------------------------------------------------------------
  Detecao de anomalias             75.0%
  Precisao numerica                62.0%
  Zonas sem alucinacao            100.0%
============================================================
```

---

## Formato de Dados

### Entrada — `events.csv`

| Campo | Tipo | Descrição |
|-------|------|-----------|
| `event_id` | string | Identificador único do evento |
| `timestamp` | datetime | `YYYY-MM-DD HH:MM:SS` |
| `zone_id` | string | Zona onde ocorreu o evento |
| `event_type` | string | `entry`, `exit` ou `linger` |
| `duration_s` | float | Duração em segundos (apenas para `linger`) |
| `gender` | string | `M` ou `F` (~8% de erro) |
| `age_range` | string | `child`, `teenager`, `young_adult`, `adult`, `middle_aged`, `senior` (~12% de erro) |

### Zonas da loja

| Prefixo | Zonas | Tipo |
|---------|-------|------|
| `Z_E` | Z_E1, Z_E2 | Entradas / Saídas |
| `Z_C` | Z_C1, Z_C2, Z_C3 | Caixas registadoras |
| `Z_CK` | Z_CK | Checkout geral |
| `Z_N` | Z_N1 … Z_N10 | Corredores / Navegação |
| `Z_S` | Z_S1 … Z_S7 | Secções de produto |

### Saída — `journeys.csv`

| Campo | Descrição |
|-------|-----------|
| `person_id` | Identificador sintético (`P_000001`) |
| `journey_order` | Ordem de visita dentro da trajetória |
| `zone_id` | Zona visitada |
| `entry_time` | Timestamp de entrada na zona |
| `exit_time` | Timestamp de saída da zona |
| `dwell_s` | Tempo de permanência em segundos |
| `gender` | Género dominante votado por todos os eventos |
| `age_range` | Idade dominante votada por todos os eventos |
| `visit_date` | Data da visita |
| `hour_of_day` | Hora de entrada (0–23) |
| `source_events` | IDs de eventos originais separados por `;` |

---

## Decisões de Design

### Porque separar Python do LLM?

O LLM não é fiável para fazer aritmética nem para consultar dados estruturados. Toda a computação é realizada em Python com garantias de exatidão. O LLM recebe apenas o resultado final em JSON e converte-o em linguagem natural. Isto garante:
- **Precisão numérica** — os números do relatório vêm do pandas, não do LLM
- **Reprodutibilidade** — `temperature=0` em todas as chamadas
- **Rastreabilidade** — cada afirmação do relatório é verificável em `metrics.json`

### Porque Groq em vez de Ollama local?

O hardware sem GPU faz com que os modelos de 7–8B em CPU demorem mais de 5 minutos por chamada, ultrapassando qualquer timeout razoável. O Groq utiliza hardware especializado (LPUs) e responde em 3–8 segundos com modelos de 70B parâmetros, de forma gratuita.

### Porque 6 chamadas LLM em `report.py` em vez de uma?

Uma única chamada com todo o contexto produz respostas longas onde o modelo perde coerência nas últimas secções. Seis chamadas independentes e focalizadas produzem melhor qualidade em cada secção e permitem detetar qual a secção que falha em caso de erro.

### Porque few-shot ganha a zero-shot?

Os exemplos few-shot ancoram o comportamento do modelo no espaço correto de respostas — não dizem apenas que formato usar, mas que *nível de especificidade* é esperado. Sem exemplos, o modelo tende a generalizar. Com exemplos de insights maus (vagos) e bons (com números), o modelo aprende a evitar o padrão incorreto.

O seguinte README foi traduzido para português de Portugal através de IA, uma vez que o criador não possui a fluência suficiente para o traduzir para linguagem técnica.( ; _ ; )
