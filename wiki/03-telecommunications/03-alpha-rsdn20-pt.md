---
type: Reference
title: Sistema Russo de Navegação Alpha (RSDN-20)
description: Como funcionam os sinais de navegação hiperbólica Alpha e como reconhecê-los numa gravação
okf_version: "0.3"
generated:
  by: agent:claude-opus-5-5
  at: "2026-12-13T23:00:00Z"
status: draft
tags: [alpha, rsdn-20, navigation, vlf, hyperbolic-navigation]
sources:
  - id: jacobsen-alpha
    resource: http://www.vlf.it/alphatrond/alpha.htm
    title: The Russian VLF Navaid System, Alpha, RSDN-20
    author: Trond Jacobsen
    last_modified: "2000-07-07"
    classification: source:community
  - id: gu-2020
    resource: https://doi.org/10.1029/2020GL090165
    title: Alpha Transmitter Signal Reflection and Triggered Emissions
    author: W. Gu, L. Chen, Z. Xia, X. An, R. B. Horne (Geophysical Research Letters, 47, e2020GL090165)
    last_modified: "2020-11-01"
    classification: source:official-publication
x-translation-of: 03-alpha-rsdn20
x-source-hash: "818690370988"
---

# Sistema Russo de Navegação Alpha (RSDN-20)

Num espetrograma de VLF entre 11,9 e 14,9 kHz há traços curtos que se repetem a cada
3,6 segundos. São os sinais do **Alpha**, ou RSDN-20, um sistema russo de radionavegação
em funcionamento desde 1968 [^jacobsen-alpha]. Esta página explica como funciona e como
reconhecê-lo na nossa própria gravação.

## Como funciona a navegação hiperbólica

Os emissores enviam impulsos exatamente sincronizados. Um recetor mede o atraso entre os
impulsos de dois emissores, o que lhe dá a **diferença** entre as distâncias a cada um. Os
pontos com a mesma diferença de distâncias formam uma hipérbole; um segundo par de
emissores dá uma segunda hipérbole, e o recetor está onde elas se cruzam.

O atraso é medido como uma diferença de fase. Um ciclo de fase corresponde a um
comprimento de onda, $\lambda = c/f$: cerca de 25 km em F1. Comparar duas frequências dá
um comprimento de onda muito maior, $c/(F2-F1) \approx 403$ km, que diz ao recetor em que
ciclo está [^jacobsen-alpha].

## Frequências

Todas as frequências derivam de $F_0 = 1\,000\,000/1344 \approx 744{,}05$ Hz
[^jacobsen-alpha]:

| Nome | Valor (Hz) | Regra |
|------|-----------:|------|
| F1 | 11 904.762 | 16 × F0 |
| F2 | 12 648.810 | 17 × F0 |
| F3 | 14 880.952 | 20 × F0 |
| F3p | 14 881.091 | F3 + 5/36 Hz |
| F4 | 12 090.774 | 260/16 × F0 |
| F5 | 12 044.271 | 259/16 × F0 |

## O ciclo de 3,6 segundos

Cada ciclo tem seis segmentos de 0,6 s: um impulso de 0,4 s e 0,2 s de silêncio. Em cada
segmento cada estação envia uma frequência ou nada [^jacobsen-alpha]:

| Estação | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| Novosibirsk | F1 | F2 | F3 | F3p | | |
| Krasnodar | F3 | | F1 | F2 | | |
| Khabarovsk | | F3 | F2 | F1 | | |
| Revda | F2 | F4 | | F3p | F1 | F3 |
| Seyda | | F1 | F5 | F3p | F3 | F2 |

Observações feitas a partir de satélites mostram o mesmo padrão: impulsos de 0,4 s que se
repetem a cada 3,6 s, com F2 enviada 0,6 s depois de F1 por Novosibirsk [^gu-2020].

## Emissores

Posições indicadas por Jacobsen [^jacobsen-alpha], e distância ao nosso local de receção
na Serra do Montemuro, Portugal:

| Estação | Latitude | Longitude | Distância |
|---|---|---|---:|
| Novosibirsk | 55° 45′ 22″ N | 84° 26′ 52″ E | 6484 km |
| Krasnodar | 45° 24′ 18″ N | 38° 09′ 29″ E | 3714 km |
| Khabarovsk (Elban) | 50° 04′ 24″ N | 136° 36′ 24″ E | 9309 km |
| Revda | 68° 02′ 08″ N | 34° 41′ 00″ E | 3919 km |
| Seyda | 39° 28′ 16″ N | 62° 43′ 07″ E | 5825 km |

Em 2000 Jacobsen, na Noruega, recebia Krasnodar, Revda e Novosibirsk, e considerava que
Seyda provavelmente não estava ativa [^jacobsen-alpha]. Um estudo de 2020 descreve o
sistema com três estações: Krasnodar, Novosibirsk e Khabarovsk [^gu-2020].

## O que mostra a nossa gravação

Gravação de 2 de fevereiro de 2011, Miradouro de São Cristóvão, Serra do Montemuro, com a
antena de quadro na direção este–oeste (`labs/media/lab05/alpha_20110202.wav`).

**As três frequências.** F1, F2 e F3 destacam-se claramente do ruído; F4 e F5, as
frequências de Revda e de Seyda, não. As linhas exatamente em 12,0 e 15,0 kHz não são do
Alpha.

![Espetro médio de 11,6 a 15,2 kHz](../assets/alpha/alpha_band_pt.png)

**Os impulsos.** Dois ciclos da gravação, ao estilo da primeira figura de Jacobsen. As
linhas verticais são descargas atmosféricas.

![Dois ciclos de impulsos Alpha](../assets/alpha/alpha_pulses_pt.png)

**O ciclo médio.** A média dos ciclos de 3,6 s reduz o ruído e torna os impulsos mais
nítidos. Os segmentos 1 a 4 têm impulsos, os segmentos 5 e 6 estão em silêncio.

![Média dos ciclos de 3,6 s](../assets/alpha/alpha_epoch_pt.png)

Comparando com a tabela: o segmento 1 tem F1 e F3, o segmento 2 F2, o segmento 3 F1 e F3,
o segmento 4 F2 e F3. É exatamente Novosibirsk (F1, F2, F3, F3p) mais Krasnodar (F3, –,
F1, F2). Não há nenhum impulso de Khabarovsk, Revda ou Seyda. O Lab 5 faz esta comparação
passo a passo.

## Onde estamos?

Novosibirsk está 2770 km mais longe do nosso recetor do que Krasnodar. A linha vermelha une
todos os locais onde essa diferença é a mesma: a nossa linha de posição. Ouvir uma terceira
estação daria uma segunda linha, e o recetor está onde as duas se cruzam. Vistas de Portugal,
as linhas cruzam-se com um ângulo pequeno, porque todas as estações ficam para leste, e por
isso um pequeno erro numa linha desloca muito o ponto de cruzamento.

![Linhas de posição das estações Alpha](../assets/alpha/alpha_lines_pt.png)

## Saltos de fase diários

Todos os dias às 2100 UTC todas as estações mudam de fase no mesmo instante: 51,4° em F2,
102,9° em F3 e 154,3° em F1. Um dia não tem um número inteiro de ciclos da portadora, e a
mudança repõe a fase no mesmo valor de partida [^jacobsen-alpha].

## Conceitos Relacionados

- [Observações de sinais horários](03-time-signal-observations-pt.md)
- [Sinais horários Beta](03-beta-time-signals-pt.md)

[^jacobsen-alpha]: T. Jacobsen, "The Russian VLF Navaid System, Alpha, RSDN-20", 2000, http://www.vlf.it/alphatrond/alpha.htm
[^gu-2020]: W. Gu et al., "Alpha Transmitter Signal Reflection and Triggered Emissions", Geophysical Research Letters 47 (2020), https://doi.org/10.1029/2020GL090165
