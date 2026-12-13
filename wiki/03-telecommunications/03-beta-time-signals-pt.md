---
type: Reference
title: Sistema Russo Beta de Sinais Horários VLF
description: "Especificação técnica das estações de sinal horário VLF Beta (RJH) russas: frequências, sequências de transmissão, formato do código de tempo, localizações das estações e análise de recepção"
okf_version: "0.3"
generated:
  by: human:vlf-lab-team
  at: "2026-12-12T23:00:00Z"
verified:
  - by: human:vlf-lab-team
    at: "2026-12-12T23:00:00Z"
status: draft
tags: [beta, rjh, sinais-horarios, vlf, russia, morse, fsk, modulacao-40hz]
sources:
  - id: vlf-it-beta
    resource: http://www.vlf.it/russianvlf/russianvlf.htm
    title: The Russian VLF time-signal stations, "Beta"
    author: Trond Jacobsen, ALFLAB
    last_modified: "2001-12-29"
    classification: source:community
  - id: wikipedia-beta
    resource: https://en.wikipedia.org/wiki/Beta_(time_signal)
    title: Beta (time signal)
    author: Wikipedia contributors
    last_modified: "2024-11-15"
    classification: source:community
  - id: air-radiorama-beta
    resource: https://air-radiorama.blogspot.com/2017/07/checking-russian-beta-vlf-frequency-and.html
    title: Checking Russian Beta VLF frequency and time signals
    author: air-radiorama.blogspot.com
    last_modified: "2017-07-01"
    classification: source:community
  - id: imvpfri
    resource: https://www.vniiiftri.ru/
    title: Institute of Metrology for Time and Space (IMVP), VNIIFTRI
    author: VNIIFTRI
    last_modified: "2026-01-01"
    classification: source:official
  - id: wun-club
    resource: https://www.wunclub.com/
    title: Worldwide Utility News Club
    author: WUN Club
    last_modified: "2026-01-01"
    classification: source:community
x-translation-of: 03-beta-time-signals
x-source-hash: "fde72fe55c91"
---

# Sistema Russo Beta de Sinais Horários VLF

O sistema **Beta** é o serviço russo de sinais horários VLF operado pelo **Instituto de Metrologia para Tempo e Espaço (IMVP / VNIIFTRI)** em Mendeleevo, região de Moscovo. Compreende seis transmissores distribuídos pela Rússia, Bielorrússia e Quirguistão, transmitindo em cinco frequências VLF com um horário sazonal complexo.

## Rede de Estações

| Estação | ID Anterior | Localização | Coordenadas | Estado |
|---------|-------------|-------------|-------------|--------|
| **RJH63** | — | Krasnodar, Rússia | 44°36'N 39°34'E | Ativa |
| **RJH66** | USB2 | Bishkek, Quirguistão | 43°04'N 73°39'E | Ativa |
| **RJH69** | UNW3 | Molodechno, Bielorrússia | 54°26'N 26°48'E | Ativa |
| **RJH77** | UPD8 | Arkhangelsk, Rússia | 64°24'N 41°32'E | Ativa |
| **RJH99** | UTR3 | Nizhny Novgorod, Rússia | 56°11'N 43°58'E | Ativa |
| **RAB99** | UQC3 | Khabarovsk, Rússia | 48°30'N 134°52'E | Ativa (fraca na UE) |

*Fonte: [^vlf-it-beta]*

## Frequências

O Beta opera em **5 frequências VLF** (kHz):
- **25.00** — Frequência principal, modulação 40 Hz + código de tempo
- **25.10** — Secundária, 5 min de portadora pura após ajuste de fase
- **25.50** — Terciária, 5 min de portadora pura após ajuste de fase
- **23.00** — Segmento curto de portadora
- **20.50** — Frequência mais baixa, inclui segmento FSK (apenas RJH63)

*Apenas 20.50 kHz é tipicamente rececionável com receptores de placa de som [^vlf-it-beta].*

## Sequências de Transmissão

### Sequência A: RJH66, RJH69, RJH77, RJH99, RAB99 (47 minutos)

| Tempo (min) | Frequência | Emissão | Observações |
|-------------|------------|---------|-------------|
| XX:53–55 | — | Ajuste | Ajuste de fase |
| 00–01 | 25.00 | Ajuste | Ajuste de fase |
| 01–06 | 25.00 | A0 | Portadora apenas |
| 06–07 | 25.00 | A1 | **Indicativo de chamada em Morse** |
| 07–10 | 25.00 | A0 | Portadora apenas |
| 10–13 | 25.00 | A9 | **Modulação 40 Hz, DSB-FC** |
| 13–22 | 25.00 | A9 | **Código de tempo 10 pps** (marcadores 0.1s, 1s, 10s, 60s) |
| 22–25 | 25.00 | A9 | Modulação 40 Hz, DSB-FC |
| 25–26 | 25.10 | Ajuste | Ajuste de fase |
| 26–30 | 25.10 | A0 | Portadora apenas |
| 30–31 | 25.50 | Ajuste | Ajuste de fase |
| 31–35 | 25.50 | A0 | Portadora apenas |
| 35–36 | 23.00 | Ajuste | Ajuste de fase |
| 36–41 | 23.00 | A0 | Portadora apenas |
| 41–42 | 20.50 | Ajuste | Ajuste de fase |
| 42–47 | 20.50 | A0 | Portadora apenas |

*XX = hora de início da transmissão. Fonte: [^vlf-it-beta]*

### Sequência B: RJH63 Krasnodar (40 minutos, final FSK único)

| Tempo (min) | Frequência | Emissão | Observações |
|-------------|------------|---------|-------------|
| 11:00 | 25.00 | Ajuste | Ajuste de fase |
| 01–06 | 25.00 | A0 | Portadora apenas |
| 06–07 | 25.00 | A1 | **Indicativo de chamada em Morse** |
| 07–09 | 25.00 | A0 | Portadora apenas |
| 09–11 | 25.00 | A9 | **Modulação 40 Hz, DSB-FC** |
| 11–20 | 25.00 | A9 | **Código de tempo 10 pps** |
| 20–22 | 25.10 | Ajuste | Ajuste de fase |
| 22–23 | 25.10 | A0 | Portadora apenas |
| 23–24 | 25.50 | Ajuste | Ajuste de fase |
| 24–26 | 25.50 | A0 | Portadora apenas |
| 26–27 | 23.00 | Ajuste | Ajuste de fase |
| 27–31 | 23.00 | A0 | Portadora apenas |
| 31–32 | 20.50 | Ajuste | Ajuste de fase |
| 32–36 | 20.50 | A0 | Portadora apenas |
| **36–40** | **20.50** | **F1B** | **FSK desvio 300 Hz (único na RJH63)** |

*Fonte: [^vlf-it-beta]*

## Formato do Código de Tempo (10 pps)

O código de tempo é transmitido durante a emissão A9 a 25.00 kHz:

| Marcador | Duração | Intervalo | Descrição |
|----------|---------|-----------|-----------|
| **0.1 s** | 0.1 s | A cada 0.1 s | Sequência rápida de pulsos |
| **1 s** | 0.1 s | A cada 1 s | Pulso mais longo |
| **10 s** | 1 s | A cada 10 s | Pulso de 1 segundo |
| **60 s (minuto)** | 10 s | A cada minuto | Pulso longo |

Os marcadores de 0.1 s criam harmónicas visíveis em espectrogramas [^vlf-it-beta].

*Referência de imagem: [^vlf-it-beta] mostra exposição longa dos pulsos da RJH77 e detalhe dos marcadores de 0.1s preenchendo intervalos.*

## Transmissão do Indicativo em Morse

- **Quando**: 6–7 minutos após a hora (minuto 06–07 da sequência)
- **Velocidade**: Lenta o suficiente para recepção auricular
- **Padrão**: Repetido continuamente durante o intervalo de 1 minuto
- **Exemplo**: `RJH69`, `RJH77`, etc.

Anomalia notável: RJH77 transmitiu uma vez com o programa fora de sincronia — o ID começou com o último traço do `J` (`-xxH77`) [^vlf-it-beta].

## Receção na Europa

| Estação | Distância de Portugal | Melhor Receção | Notas |
|---------|----------------------|----------------|-------|
| RJH69 (Molodechno) | ~3.000 km | Mais forte na OE | Mais consistente |
| RJH77 (Arkhangelsk) | ~3.500 km | Boa | Trajeto de alta latitude |
| RJH99 (Nizhny Novgorod) | ~4.000 km | Moderada | |
| RJH63 (Krasnodar) | ~4.200 km | Fraca | Apenas 20.5 kHz rececionável |
| RJH66 (Bishkek) | ~6.500 km | Muito fraca | Raramente ouvida na UE |
| RAB99 (Khabarovsk) | ~9.000 km | Não rececionável UE | Horário tentativo |

*Distâncias calculadas a partir do observatório da Arada (40.88°N, -8.11°W) usando modelo esférico da Terra. Fonte: [^vlf-it-beta], cálculos próprios.*

## Assinaturas em Espectrograma

Características visuais chave em exibições waterfall:

1. **Modulação 40 Hz** — Duas bandas laterais em ±40 Hz da portadora, portadora completa presente (DSB-FC)
2. **ID Morse** — Chaveamento on/off distinto a 25.00 kHz, ~6–7 min após a hora
3. **Código de tempo 10 pps** — Sequência vertical de pulsos, marcadores de 0.1s criam pente harmónico
4. **Saltos de frequência** — 25.00 → 25.10 → 25.50 → 23.00 → 20.50 kHz
5. **FSK RJH63** — Desvio 300 Hz a 20.50 kHz, últimos 4 minutos (único)

*Espectrogramas de referência: [^vlf-it-beta] Figuras 2, 3, 4, 5, 6, 7*

## Análise de Gravações Locais

Gravação de 28 de agosto de 2017, feita em Portugal (53 minutos). As frequências
sucedem-se como na sequência A acima.

![53 minutos de transmissões Beta](../assets/time-signals/beta_20170828_schedule_pt.png)

![Identificação RJH69 em Morse a 25 kHz](../assets/time-signals/beta_20170828_morse_pt.png)

![Impulsos de tempo a 25 kHz](../assets/time-signals/beta_20170828_time_pt.png)

## Horário Sazonal (Inverno 2000/2001 — atual em 2001)

| Estação | 00 | 01 | 02 | 03 | 04 | 05 | 06 | 07 | 08 | 09 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 | 19 | 20 | 21 | 22 | 23 |
|---------|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|----|
| RJH63 | X | | | | | | | | | | | X | | | | | | | | | | | | | |
| RJH66 | ? | X | ? | | | | | | | | | | | | | | | | | | | | | | |
| RJH69 | X | | ? | | | | | | | | | | | | | | | | | | | | | | |
| RJH77 | ? | | | X | | | | | | | | | | | | | | | | | | | | | |
| RJH99 | X | | ? | | | | | | | | | | | | | | | | | | | | | | |
| RAB99 | ? | ? | ? | | | | | | | ? | | | | | | | | | | | | | | | |

X = verificado por Klaus Betke, Trond Jacobsen et al. [^vlf-it-beta]

## Atividades de Análise

### 1. Geração de Espectrogramas
Gerar waterfall plots visando frequências Beta (20.5, 23.0, 25.0, 25.1, 25.5 kHz) a partir de gravações locais.

### 2. Deteção de ID Morse
Deteção automatizada do indicativo Morse durante o minuto 06–07 de cada sequência.

### 3. Decodificação do Código de Tempo
Extrair sequência de pulsos 10 pps e decodificar marcadores de minuto/segundo.

### 4. Análise FSK (RJH63)
Desmodular FSK 300 Hz a 20.50 kHz durante os últimos 4 minutos da sequência RJH63.

### 5. Estudo de Propagação
Comparar intensidade do sinal vs. hora do dia, estação, atividade solar usando gravações multi-ano.

## Conceitos Relacionados

- [03-time-signal-decoding-exercises.md](03-time-signal-decoding-exercises.md) — Exercícios práticos com gravações reais
- [03-time-signal-observations.md](03-time-signal-observations.md) — Catálogo de gravações VLF com metadados
- [03-msf-time-code.md](03-msf-time-code.md) — Código de tempo MSF 60 kHz
- [03-dcf77-time-code.md](03-dcf77-time-code.md) — Código de tempo DCF77 77.5 kHz

## Navegação

- **Pai**: [index.md](index.md)
- **Log**: [../log.md](../log.md)