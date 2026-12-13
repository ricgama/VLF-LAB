---
type: Reference
title: Sistema de Navegação Russo Alpha RSDN-20 VLF
description: "Especificação técnica do sistema russo de navegação hiperbólica VLF Alpha (RSDN-20): frequências, sequências de transmissão, localizações dos transmissores, estrutura do sinal e análise de recepção"
okf_version: "0.3"
generated:
  by: human:vlf-lab-team
  at: "2026-12-13T18:00:00Z"
verified:
  - by: human:vlf-lab-team
    at: "2026-12-13T18:00:00Z"
status: draft
tags: [alpha, rsdn-20, navegação, vlf, hiperbólica, rússia, medição-fase]
sources:
  - id: vlf-it-alpha
    resource: http://www.vlf.it/alphatrond/alpha.htm
    title: The Russian VLF Navaid System, Alpha, RSDN-20
    author: Trond Jacobsen, ALFLAB
    last_modified: "2000-07-07"
    classification: source:community
  - id: wikipedia-alpha
    resource: https://en.wikipedia.org/wiki/Alpha_(navigation)
    title: Alpha (navigation system)
    author: Wikipedia contributors
    last_modified: "2024-11-15"
    classification: source:community
  - id: russian-alpha-ieee
    resource: https://doi.org/10.1109/LAWP.2019.2920000
    title: Russian Alpha Navigation System
    author: Various
    last_modified: "2019-06-01"
    classification: source:official-publication
x-translation-of: 03-alpha-rsdn20
x-source-hash: "e9b5ae817cfe"
---

# Sistema de Navegação Russo Alpha RSDN-20 VLF

**Alpha** (Russo: **RSDN-20** — *Радиосистема Дальней Навигации-20*) é um sistema de **radionavegação hiperbólica VLF** operado pela Rússia. É o equivalente russo do sistema **Omega** ocidental (desativado em 1997). O sistema transmite uma sequência repetitiva de 3.6 segundos a partir de múltiplas estações sincronizadas, permitindo fixação de posição via medições de diferença de fase.

## Visão Geral do Sistema

| Parâmetro | Valor |
|-----------|-------|
| **Nome do Sistema** | Alpha / RSDN-20 |
| **Tipo** | Navegação hiperbólica VLF |
| **Duração da Época** | 3.6 segundos (6 pulsos × 400 ms + 5 intervalos × 200 ms) |
| **Período Fase Global** | 25.2 segundos (7 × 3.6 s épocas) |
| **Duração Pulso** | 400 ms |
| **Intervalo Inter-pulso** | 200 ms |
| **Modulação** | Nenhuma (pulsos de portadora pura) |
| **Estado** | Parcialmente operacional (em 2000) |

*Fonte: [^vlf-it-alpha]*

## Rede de Transmissores

### Estações Ativas (dados 2000)

| Estação | Localização | Coordenadas | ID | Notas |
|---------|-------------|-------------|-----|-------|
| **Novosibirsk** | Novosibirsk, Rússia | 55°45'22.0"N 84°26'52.4"E | Mestre | Estação mestre |
| **Krasnodar** | Krasnodar, Rússia | 45°24'17.9"N 38°09'29.0"E | — | Costa Mar Negro |
| **Khabarovsk** | El'ban (perto Khabarovsk), Rússia | 50°04'23.9"N 136°36'24.1"E | — | Extremo Oriente |
| **Revda** | Revda (Península Kola), Rússia | 68°02'07.8"N 34°41'00.0"E | — | Adicionada ~1991 |
| **Seyda** | Seyda (perto Chardzhou), Turquemenistão | 39°28'16.0"N 62°43'07.3"E | — | Adicionada ~1991, provavelmente inativa |

*Nota: Khabarovsk fica na aldeia El'ban, NÃO em Komsomolsk-na-Amur. Fonte: [^vlf-it-alpha]*

### Configuração Histórica 3 Estações (pré-1991)
- Novosibirsk (Mestre)
- Krasnodar
- Komsomolsk-na-Amur (substituída depois por Khabarovsk)

*Com apenas 3 estações, a disponibilidade do sistema era muito limitada — perda de uma estação tornava a navegação quase impossível. Fonte: [^vlf-it-alpha]*

## Estrutura de Frequências

### Frequências Primárias (matematicamente relacionadas a F0 = 744 1/21 Hz = 1 MHz / 1344)

| Designação | Frequência | Fórmula | Uso |
|------------|------------|---------|-----|
| **F0** | 744.0476... Hz | 1 MHz / 1344 | Harmónica base |
| **F1** | **11.904.76190 Hz** | 16 × F0 | Navegação |
| **F2** | **12.648.80952 Hz** | 17 × F0 | Navegação |
| **F3** | **14.880.95238 Hz** | 20 × F0 | Navegação |
| **F3p** | **14.881.09127 Hz** | F3 + 5/36 Hz | Mestre (Novosibirsk) única |
| **F4** | **12.090.77381 Hz** | (260/16) × F0 | Revda exclusiva |
| **F5** | **12.044.27083 Hz** | (259/16) × F0 | Seyda exclusiva |

*Todas as frequências primárias são múltiplos não-inteiros de 1/3.6 s = 0.2777... Hz. Fonte: [^vlf-it-alpha]*

### Frequências Secundárias (raramente usadas, múltiplos de 781.25 Hz)

| Designação | Frequência | Fórmula |
|------------|------------|---------|
| **F6** | 12.500.000 Hz | 16 × 781.25 Hz |
| **F7** | 13.281.250 Hz | 17 × 781.25 Hz |
| **F8** | 15.625.000 Hz | 20 × 781.25 Hz |
| **Fx** | 12.700.000 Hz | Não listada, observada em Revda |

*Fonte: [^vlf-it-alpha]*

## Sequências de Transmissão

### Sequência Antiga (Configuração 3 Estações)

| Segmento | 1 | 2 | 3 | 4 | 5 | 6 |
|----------|---|---|---|---|---|---|
| **F3 (14.881 kHz)** | Novosibirsk | Novosibirsk | Krasnodar | Komsomolsk | | |
| **F2 (12.649 kHz)** | | Komsomolsk | Krasnodar | Novosibirsk | | |
| **F1 (11.905 kHz)** | Krasnodar | Komsomolsk | Novosibirsk | Novosibirsk | Novosibirsk | |

*Fonte: [^vlf-it-alpha]*

### Nova Sequência (Configuração 5 Estações, pós-1991)

#### Por Frequência

| Segmento | 1 | 2 | 3 | 4 | 5 | 6 |
|----------|---|---|---|---|---|---|
| **F3p (14.881091 kHz)** | Novosibirsk | Revda, Seyda | | | | |
| **F3 (14.880952 kHz)** | Krasnodar | Khabarovsk | Novosibirsk | Seyda | Revda | |
| **F2 (12.648809 kHz)** | Revda | Novosibirsk | Khabarovsk | Krasnodar | Seyda | |
| **F4 (12.090773 kHz)** | Revda | | | | | |
| **F5 (12.044270 kHz)** | | Seyda | | | | |
| **F1 (11.904761 kHz)** | Novosibirsk | Seyda | Krasnodar | Khabarovsk | Revda | |

#### Por Local Transmissor

| Estação | 1 | 2 | 3 | 4 | 5 | 6 |
|---------|---|---|---|---|---|---|
| **Novosibirsk** | F1 | F2 | F3 | F3p | | |
| **Krasnodar** | F3 | F1 | F2 | | | |
| **Khabarovsk** | F3 | F2 | F1 | | | |
| **Revda** | F2 | F4 | F3p | F1 | F3 | |
| **Seyda** | F1 | F5 | F3p | F3 | F2 | |

*Fonte: [^vlf-it-alpha]*

## Estrutura do Sinal

### Temporização da Época (3.6 segundos)

```
Segmento 1: pulso 400 ms → intervalo 200 ms
Segmento 2: pulso 400 ms → intervalo 200 ms
Segmento 3: pulso 400 ms → intervalo 200 ms
Segmento 4: pulso 400 ms → intervalo 200 ms
Segmento 5: pulso 400 ms → intervalo 200 ms
Segmento 6: pulso 400 ms → (fim da época)
```

Transmissão ativa total: 6 × 400 ms = 2.4 s por época 3.6 s (ciclo de trabalho 67%)

### Comportamento de Fase

- Fase da portadora **não** reinicia a cada época 3.6 s
- Fase global repete a cada **25.2 segundos** (7 épocas)
- Saltos de fase súbitos diários às **2100 UTC** (0000 hora Moscovo):
  - F2: 360°/7 = 51.4°
  - F3: 2×360°/7 = 102.9°
  - F1: 3×360°/7 = 154.3°
- Objetivo: Reiniciar fase a zero no início de cada dia (ciclos não-inteiros por 24h)

*Fonte: [^vlf-it-alpha]*

## Princípio de Navegação

### Fixação de Posição Hiperbólica

1. **Estação mestre** (Novosibirsk) transmite fase de referência
2. **Estações escravas** transmitem fases sincronizadas
3. Receptor mede **diferença de fase** entre mestre e escrava na frequência comum
4. Diferença de fase → **linha de posição hiperbólica** (LOP)
5. Duas estações escravas → interseção de duas hipérboles → posição 2D

### Grandezas Medidas

| Medição | Descrição |
|---------|-----------|
| **Fase frequência comum** | Fase de mestre/escrava na mesma frequência (ex: ambas em F1) |
| **Fase frequência diferença** | Fase mestre em F1 menos escrava em F2 (ou similar) |
| **Identificação faixa** | Resolver ambiguidade 2π usando múltiplas frequências |

*Fonte: [^vlf-it-alpha] — Receptor soviético inicial PIRS-1R usava comutadores mecânicos e discriminadores de fase*

## Receção na Europa

| Estação | Distância de Portugal | Qualidade Receção | Melhores Frequências |
|---------|----------------------|-------------------|---------------------|
| Novosibirsk (Mestre) | ~6.500 km | Fraca | F1, F2, F3 |
| Krasnodar | ~4.200 km | Moderada | F1, F2, F3 |
| Revda (Kola) | ~3.800 km | Boa | F1, F2, F3, F3p, F4 |
| Khabarovsk | ~9.000 km | Muito fraca/nenhuma | — |
| Seyda | ~5.500 km | Fraca/nenhuma | F1, F3, F5 |

*Distâncias do observatório Avelinha (40.88°N, 8.11°W). Fonte: [^vlf-it-alpha], cálculos próprios*

## Assinaturas em Espectrograma

Características visuais chave em exibições waterfall:

1. **Padrão 6 pulsos** — Seis pulsos 400 ms com intervalos 200 ms, repetindo a cada 3.6 s
2. **Salto de frequência** — Cada segmento em frequência diferente (F1/F2/F3/F3p/F4/F5)
3. **Multiplexação estações** — Múltiplas estações na mesma frequência em segmentos diferentes
4. **Continuidade fase** — Fase evolui ao longo do ciclo 7 épocas (25.2 s)
5. **Saltos fase diários** — Descontinuidades às 2100 UTC visíveis

*Espectrogramas referência: [^vlf-it-alpha] Figuras 1, 2, 5*

## Análise Gravação Local

Arquivo VLF-LAB contém gravação adequada para análise Alpha:

| Gravação | Data | Duração | Taxa Amostragem | Cobertura Alpha |
|----------|------|---------|-----------------|-----------------|
| `g6.wav` | 2011-02-02 | ~3.4 min | 192 kHz | 10–16 kHz (banda Alpha completa) |

**Ficheiro**: `/media/gama/0634510C4A8ECCC0/VLF/Observações_new/g6/g6.wav` (78 MB)

Produtos análise legados (scripts originais):
- `g6.png` — Espectrograma completo 10–30 kHz
- `g6nomes.png` — Anotado com etiquetas estações
- `esp1.pdf` / `espmed1.pdf` — Espectro + waterfall (LaTeX/TikZ)

## Atividades Análise

### 1. Geração Espectrogramas
Gerar waterfall plots visando banda 11.9–15.6 kHz a partir de `g6.wav`.

### 2. Deteção Padrão Pulsos
Identificar estrutura época 3.6 s, pulsos 400 ms, intervalos 200 ms.

### 3. Identificação Estações
Corresponder frequências/segmentos observados às tabelas sequência transmissão.

### 4. Medição Fase
Extrair fase portadora por segmento para cálculo LOP hiperbólico.

### 5. Deteção Salto Fase Diário
Monitorar descontinuidades fase às 2100 UTC.

## Conceitos Relacionados

- [02-vlf-physics/omega-navigation.md](../02-vlf-physics/omega-navigation.md) — Sistema Omega ocidental (desativado 1997)
- [03-telecommunications/03-beta-time-signals.md](../03-telecommunications/03-beta-time-signals.md) — Sinais horários Beta russos (sistema diferente)
- [01-fundamentals/phase-measurement.md](../01-fundamentals/phase-measurement.md) — Princípios medição diferença fase
- [04-signal-processing/coherent-integration.md](../04-signal-processing/coherent-integration.md) — Integração coerente sinais fracos

## Navegação

- **Pai**: [../index.md](../index.md)
- **Log**: [../log.md](../log.md)