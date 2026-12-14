---
type: Reference
title: Observações de Sinais Horários VLF
description: Local de receção e gravações usadas nos exercícios de sinais horários
okf_version: "0.3"
generated:
  by: agent:claude-sonnet-5-5
  at: "2026-12-13T21:00:00Z"
status: draft
tags: [msf, dcf77, beta, time-signal, vlf-lab]
sources:
  - id: npl-msf-spec
    resource: https://www.npl.co.uk/getattachment/2afd4c3b-fc8d-486c-b2b9-fc9a5a66394c/msf-time-date-code-2019.pdf
    title: MSF 60 kHz Time and Date Code
    author: National Physical Laboratory
  - id: ptb-dcf77-code
    resource: https://www.ptb.de/cms/en/ptb/fachabteilungen/abt4/fb-44/ag-442/dissemination-of-legal-time/dcf77/dcf77-time-code/
    title: DCF77 time code
    author: Physikalisch-Technische Bundesanstalt
x-translation-of: 03-time-signal-observations
x-source-hash: "3de157831245"
---

# Observações de Sinais Horários VLF

Gravações usadas nos exercícios, todas feitas em Portugal com uma placa de som a 192 kHz,
mono, 16 bits.

## Locais de receção

| Local | Posição | Gravações |
|------|----------|------------|
| Miradouro de São Cristóvão, Serra do Montemuro, 1130 m | 41,052° N, 7,928° O | 2 de fevereiro de 2011 |
| Avelinha, Portugal | 40,883° N, 8,112° O | 5 de maio de 2017, 28 de agosto de 2017 |

Os dois locais distam 24 km entre si, por isso as distâncias e direções abaixo, medidas a
partir de Avelinha, valem para ambos com um erro de cerca de 2%.

![Mapa do local e dos emissores](../assets/time-signals/station_map.png)

| Emissor | Frequência | Distância | Azimute |
|---------|------------|-----------|---------|
| MSF (Anthorn) | 60 kHz | 1600 km | 11° |
| DCF77 (Mainflingen) | 77,5 kHz | 1671 km | 47° |
| RJH69 (Molodechno) | 25 kHz | 2973 km | 48° |

O formato dos dois códigos de tempo é definido pelo NPL [^npl-msf-spec] e pelo PTB [^ptb-dcf77-code].

## Gravações

Os excertos estão em `labs/media/`; a tabela no `README-pt.md` dessa pasta indica o
ficheiro original e o intervalo de tempo de cada um.

| Excerto | Gravado em | Duração | Conteúdo |
|---------|------------|---------|----------|
| `lab04/timesignals_20110202.wav` | 2 de fevereiro de 2011 | 125 s | MSF e DCF77, de dia, algum desvanecimento |
| `lab04/msf_20170505.wav` | 5 de maio de 2017 | 101 s | MSF e DCF77, de noite, muito limpo |
| `lab04/beta_20170828_morse.wav` | 28 de agosto de 2017 | 7 s | Identificação RJH69 |
| `lab04/beta_20170828_time.wav` | 28 de agosto de 2017 | 5 s | Impulsos de tempo Beta |
| `lab04/rjh69_20170828.wav` | 28 de agosto de 2017 | 60 s | Beta a 25 kHz |
| `lab05/alpha_20110202.wav` | 2 de fevereiro de 2011 | 60 s | Banda de navegação Alpha |

## Figuras

Geradas pelos scripts da pasta `figures/` do repositório.

![Espetro e cascata de 55 a 80 kHz](../assets/time-signals/band_overview_pt.png)

As figuras de um minuto, com as soluções, estão nos
[exercícios](03-time-signal-decoding-exercises-pt.md).

## Conceitos Relacionados

- [Exercícios de descodificação](03-time-signal-decoding-exercises-pt.md)
- [Código de tempo MSF](03-msf-time-code.md)
- [Código de tempo DCF77](03-dcf77-time-code.md)
- [Sinais horários Beta](03-beta-time-signals-pt.md)
- [Sistema de navegação Alpha](03-alpha-rsdn20-pt.md)

[^npl-msf-spec]: https://www.npl.co.uk/getattachment/2afd4c3b-fc8d-486c-b2b9-fc9a5a66394c/msf-time-date-code-2019.pdf
[^ptb-dcf77-code]: https://www.ptb.de/cms/en/ptb/fachabteilungen/abt4/fb-44/ag-442/dissemination-of-legal-time/dcf77/dcf77-time-code/
