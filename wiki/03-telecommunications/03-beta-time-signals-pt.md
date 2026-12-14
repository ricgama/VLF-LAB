---
type: Reference
title: Sinais Horários Russos Beta em VLF
description: Estações, horários e formato dos impulsos do serviço horário russo Beta, com uma gravação local
okf_version: "0.3"
generated:
  by: agent:claude-opus-5-5
  at: "2026-12-13T23:30:00Z"
status: draft
tags: [beta, rjh, time-signals, vlf, morse]
sources:
  - id: bipm-2025
    resource: https://webtai.bipm.org/ftp/pub/tai/annual-reports/bipm-annual-report/TIMESIGNALS/timesignals_2025.pdf
    title: BIPM Annual Report on Time Activities, Time signals (2025)
    author: Bureau International des Poids et Mesures
    last_modified: "2026-03-31"
    classification: source:official
  - id: bipm-2017
    resource: https://webtai.bipm.org/ftp/pub/tai/annual-reports/bipm-annual-report/TIMESIGNALS/timesignals_2017.pdf
    title: BIPM Annual Report on Time Activities, Time signals (2017)
    author: Bureau International des Poids et Mesures
    last_modified: "2018-03-31"
    classification: source:official
  - id: jacobsen-beta
    resource: http://www.vlf.it/russianvlf/russianvlf.htm
    title: The Russian VLF time-signal stations, Beta
    author: Trond Jacobsen
    last_modified: "2001-12-29"
    classification: source:community
x-translation-of: 03-beta-time-signals
x-source-hash: "cc827c8585ef"
---

# Sinais Horários Russos Beta em VLF

**Beta** é o serviço russo de sinais horários em VLF. Os seus emissores enviam portadoras
e impulsos que um recetor usa para acertar o relógio e verificar a frequência. O serviço é
gerido pelo VNIIFTRI, o instituto russo de medidas físicas e radiotécnicas, em Mendeleevo,
região de Moscovo [^bipm-2025]. As emissões de teste começaram em 1973 [^jacobsen-beta].

## Estações

Posições e horários (UTC) comunicados ao BIPM [^bipm-2025]. A distância é medida a partir
da nossa zona de receção, no norte de Portugal.

| Estação | Local | Posição | Horário (UTC) | Distância |
|---|---|---|---|---:|
| RJH-69 | Molodechno, Bielorrússia | 54° 28′ N, 26° 47′ E | 07:06–07:47 | 2960 km |
| RJH-90 | Nizhni Novgorod, Rússia | 56° 11′ N, 43° 57′ E | 08:06–08:47 | 4060 km |
| RJH-77 | Arkhangelsk, Rússia | 64° 22′ N, 41° 35′ E | 09:06–09:47 | 4070 km |
| RJH-63 | Krasnodar, Rússia | 44° 46′ N, 39° 34′ E | 11:06–11:40 | 3850 km |
| RJH-86 | Bishkek, Quirguistão | 43° 03′ N, 73° 37′ E | 04:06–04:47, 10:06–10:47 | 6470 km |
| RAB-99 | Khabarovsk, Rússia | 48° 30′ N, 134° 50′ E | 02:06–02:36, 06:06–06:36 | 9430 km |

Todas as estações usam as mesmas cinco frequências: 25,0, 25,1, 25,5, 23,0 e 20,5 kHz. A
sua frequência é mantida dentro de 5 partes em 10¹² [^bipm-2025]. Indicativos antigos como
RJH66 (Bishkek) e RJH99 (Nizhny Novgorod) aparecem em descrições de 2001
[^jacobsen-beta]; o BIPM indica agora RJH-86 e RJH-90 nesses locais [^bipm-2025].

## Uma emissão, minuto a minuto

Cada emissão segue uma sequência fixa. Jacobsen mediu-a em 2000–2001 para todas as
estações exceto Krasnodar, que usa uma sequência mais curta terminada com 4 minutos de
modulação por desvio de frequência [^jacobsen-beta]:

| Minuto | kHz | O que é enviado |
|---|---|---|
| 00–01 | 25.00 | ajuste de fase |
| 01–06 | 25.00 | só portadora |
| 06–07 | 25.00 | **indicativo em código Morse** |
| 07–10 | 25.00 | só portadora |
| 10–13 | 25.00 | modulação de 40 Hz |
| 13–22 | 25.00 | **impulsos horários** |
| 22–25 | 25.00 | modulação de 40 Hz |
| 25–30 | 25.10 | ajuste de fase, depois só portadora |
| 30–35 | 25.50 | ajuste de fase, depois só portadora |
| 35–41 | 23.00 | ajuste de fase, depois só portadora |
| 41–47 | 20.50 | ajuste de fase, depois só portadora |

As cinco frequências sucedem-se, e por isso o espetrograma de uma emissão parece uma
escada.

## Impulsos horários

Os impulsos têm durações diferentes, para que um recetor distinga os segundos, as dezenas
de segundos e os minutos [^bipm-2025]:

| Impulso a cada | Duração | Minutos |
|---|---|---|
| 0,025 s | 12.5 ms | 10–13 |
| 0,1 s | 25 ms | 13–22 |
| 1 s | 0.1 s | 13–22 |
| 10 s | 1 s | 13–22 |
| 1 min | 10 s | 13–22 |

Em Krasnodar e Khabarovsk os mesmos impulsos são enviados entre os minutos 9 e 20
[^bipm-2025].

## A nossa gravação

Uma gravação de 28 de agosto de 2017 feita em Portugal acompanha uma emissão do início ao
fim.

![53 minutos de emissões Beta](../assets/time-signals/beta_20170828_schedule_pt.png)

No minuto 6 aparece o indicativo RJH69 em código Morse, por isso a estação é Molodechno.

![Identificação RJH69 em código Morse a 25 kHz](../assets/time-signals/beta_20170828_morse_pt.png)

Sete minutos depois chegam os impulsos horários.

![Impulsos horários a 25 kHz](../assets/time-signals/beta_20170828_time_pt.png)

O código Morse ouve-se cerca de 600 s depois do início da gravação e os impulsos cerca
de 7 minutos mais tarde, como a sequência prevê (minutos 6 e 13). Em 2017 a RJH-69 emitia das 07:06 às
07:47 UTC [^bipm-2017], por isso a gravação começou provavelmente por volta das 06:56 UTC.

## Conceitos Relacionados

- [Observações de sinais horários](03-time-signal-observations-pt.md)
- [Exercícios de descodificação](03-time-signal-decoding-exercises-pt.md)
- [Sistema de navegação Alpha](03-alpha-rsdn20-pt.md)
- [RDL e Morse por desvio de frequência](03-rdl-fsk-pt.md): mensagens navais enviadas pela mesma rede

[^bipm-2025]: BIPM, Annual Report on Time Activities, "Time signals", information received February–March 2026, https://webtai.bipm.org/ftp/pub/tai/annual-reports/bipm-annual-report/TIMESIGNALS/timesignals_2025.pdf
[^bipm-2017]: BIPM, Annual Report on Time Activities, "Time signals", 2017, https://webtai.bipm.org/ftp/pub/tai/annual-reports/bipm-annual-report/TIMESIGNALS/timesignals_2017.pdf
[^jacobsen-beta]: T. Jacobsen, "The Russian VLF time-signal stations, Beta", 2001, http://www.vlf.it/russianvlf/russianvlf.htm
