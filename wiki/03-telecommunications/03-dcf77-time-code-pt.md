---
type: Reference
title: Especificação do Sinal Horário DCF77 de 77,5 kHz
description: Especificação técnica do código de hora e data DCF77 emitido de Mainflingen, Alemanha
okf_version: "0.3"
generated:
  by: agent:claude-opus-5-5
  at: "2026-12-13T23:50:00Z"
status: draft
tags: [dcf77, time-signal, 77.5khz, ptb, germany, bcd, amplitude-modulation, cet, cest]
sources:
  - id: ptb-dcf77-code
    resource: https://www.ptb.de/cms/en/ptb/fachabteilungen/abt4/fb-44/ag-442/dissemination-of-legal-time/dcf77/dcf77-time-code/
    title: DCF77 time code
    author: Physikalisch-Technische Bundesanstalt
    last_modified: "2026-12-01"
    classification: source:official
  - id: ptb-dcf77-am
    resource: https://www.ptb.de/cms/en/ptb/fachabteilungen/abt4/fb-44/ag-442/dissemination-of-legal-time/dcf77/dcf77-amplitude-modulation.html
    title: DCF77 amplitude modulation
    author: Physikalisch-Technische Bundesanstalt
    last_modified: "2026-12-01"
    classification: source:official
  - id: ptb-dcf77-ptti
    resource: https://www.ptb.de/cms/fileadmin/internet/fachabteilungen/abteilung_4/4.4_zeit_und_frequenz/pdf/2012_Piester_ProcPTTI2011.pdf
    title: Time and Frequency Broadcast with DCF77 (PTTI 2011)
    author: Piester, D., Bauch, A., Becker, J., Hoppmann, A.
    last_modified: "2012-01-01"
    classification: source:official-publication
  - id: bipm-2025
    resource: https://webtai.bipm.org/ftp/pub/tai/annual-reports/bipm-annual-report/TIMESIGNALS/timesignals_2025.pdf
    title: BIPM Annual Report on Time Activities, Time signals (2025)
    author: Bureau International des Poids et Mesures
    last_modified: "2026-03-31"
    classification: source:official
x-translation-of: 03-dcf77-time-code
x-source-hash: "ae67f5ee0cc1"
---

# Especificação do Sinal Horário DCF77 de 77,5 kHz

O DCF77 é o sinal alemão de frequência padrão e hora, emitido de Mainflingen (50°01'N, 9°00'E). Os sinais são gerados pelo Physikalisch-Technische Bundesanstalt (PTB), o instituto nacional de metrologia da Alemanha, e seguem a hora legal alemã [^bipm-2025]. O emissor é operado por contrato pela Media Broadcast GmbH [^ptb-dcf77-ptti].

## Características do Sinal

| Parâmetro | Valor | Fonte |
|-----------|-------|--------|
| Frequência | 77,5 kHz | [^bipm-2025] |
| Incerteza da frequência da portadora | 2×10⁻¹² (relativa, média de um dia) | [^ptb-dcf77-ptti] |
| Modulação | AM, portadora reduzida a ~15%; também modulação de fase (PRPSK) | [^ptb-dcf77-am] [^ptb-dcf77-ptti] |
| Referência de tempo | UTC(PTB) + 1 h (CET) ou + 2 h (CEST) | [^bipm-2025] |
| Disponibilidade | contínua, pelo menos 99,7% por ano | [^ptb-dcf77-ptti] |

## Esquema de Modulação

**Modulação de amplitude** com marcas de segundo [^ptb-dcf77-am]:

- No início de cada segundo (exceto o segundo 59): amplitude da portadora reduzida, em sincronia de fase, para ~15% durante:
  - **0,1 s** → **0** lógico
  - **0,2 s** → **1** lógico
- A portadora residual de 15% permite ter uma referência de frequência contínua
- O flanco descendente define o início do segundo (fase mantida em relação a UTC(PTB) com incerteza <0,01 µs) [^ptb-dcf77-ptti]
- **Segundo 59**: sem redução de amplitude (marca de sincronismo, identifica o início do minuto)

## Atribuição dos Bits (59 bits + sincronismo, 1 bit por segundo)

### Preâmbulo e Bits de Controlo

| Segundo | Bit | Nome | Significado |
|--------|-----|------|---------|
| 0 | M | Início do minuto | Sempre 0 (redução de 0,1 s) [^ptb-dcf77-code] |
| 1-14 | — | Dados de terceiros | Alertas à população e dados meteorológicos (Meteo Time) [^ptb-dcf77-code] |
| 15 | R | Bit de chamada | Assinala irregularidades nas instalações de controlo [^ptb-dcf77-code] |
| 16 | A1 | Aviso de mudança de hora | 1 durante a hora antes da mudança CET↔CEST |
| 17 | Z1 | Bit de fuso 1 | CET: 0, CEST: 1 |
| 18 | Z2 | Bit de fuso 2 | CET: 1, CEST: 0 |
| 19 | A2 | Aviso de segundo intercalar | 1 durante a hora antes do segundo intercalar |
| 20 | S | Início da informação horária | Sempre 1 (como se vê nas nossas gravações) |

**Descodificação do fuso**: CET (UTC+1) é `Z1=0, Z2=1`; CEST (UTC+2) é `Z1=1, Z2=0` [^ptb-dcf77-code]

### Informação Horária (BCD)

| Segundos | Campo | Pesos | Intervalo | Notas |
|---------|-------|---------|-------|-------|
| 21-27 | Minutos | 1,2,4,8,10,20,40 | 00-59 | 7 bits |
| 28 | P1 | Paridade | Par | Sobre os bits 21-27 |
| 29-34 | Horas | 1,2,4,8,10,20 | 00-23 | 6 bits |
| 35 | P2 | Paridade | Par | Sobre os bits 29-34 |
| 36-41 | Dia | 1,2,4,8,10,20 | 01-31 | 6 bits |
| 42-44 | Dia da semana | 1,2,4 | 1-7 | seg=1, dom=7 (ISO 8601) |
| 45-49 | Mês | 1,2,4,8,10 | 01-12 | 5 bits |
| 50-57 | Ano | 1,2,4,8,10,20,40,80 | 00-99 | 8 bits (2 últimos dígitos) |
| 58 | P3 | Paridade | Par | Sobre os bits 36-57 |

### Sincronismo e Segundo Intercalar

| Segundo | Bit | Significado |
|--------|-----|---------|
| 59 | Sinc. | Sem impulso (passagem de minuto) |
| 59* | L | Segundo intercalar inserido (impulso de 0,1 s) |
| 60* | Sinc. | Sincronismo depois do segundo intercalar |

*Só em minutos com segundo intercalar [^ptb-dcf77-code]. O código de um minuto descreve o minuto seguinte [^ptb-dcf77-code] [^bipm-2025].

## Esquema de Paridade (Paridade Par)

| Bit de paridade | Abrange | Finalidade |
|------------|--------|---------|
| P1 (bit 28) | Bits 21-27 | Minutos |
| P2 (bit 35) | Bits 29-34 | Horas |
| P3 (bit 58) | Bits 36-57 | Data + Dia da semana + Mês + Ano |

Paridade par: soma dos bits abrangidos + bit de paridade = par (7 bits para o minuto, 6 para a hora, 22 para a data) [^ptb-dcf77-code].

## Segundos Intercalares

Segundo a especificação do PTB [^ptb-dcf77-code]:
1. 59.ª marca de segundo (antes de 01:00:00 CET / 02:00:00 CEST): duração 0,1 s (0 binário)
2. 60.ª marca de segundo inserida: **sem redução da portadora** (portadora completa)
3. Segundo intercalar negativo (omissão): tecnicamente possível mas com probabilidade desprezável

## Algoritmo de Descodificação (Pseudocódigo)

```python
def decode_dcf77_bitstream(bits):
    """
    bits: list of 60 bits (second 0-59), where bits[59] = None (no pulse)
    Returns: dict with time, date, zone, parity_ok, announcements
    """
    # Verify minute start
    assert bits[0] == 0  # M bit always 0

    # Control bits
    reserve_antenna = bits[15]
    dst_announce = bits[16]  # A1
    z1 = bits[17]  # Z1
    z2 = bits[18]  # Z2
    leap_announce = bits[19]  # A2
    assert bits[20] == 1  # S bit always 1

    # Time zone
    utc_offset = 2 if z1 else 1  # CET: Z1=0 Z2=1; CEST: Z1=1 Z2=0

    # BCD decode helper
    def bcd(bits, weights):
        return sum(b * w for b, w in zip(bits, weights))

    # Minutes (21-27)
    minute = bcd(bits[21:28], [1, 2, 4, 8, 10, 20, 40])
    p1_ok = (sum(bits[21:28]) + bits[28]) % 2 == 0

    # Hours (29-34)
    hour = bcd(bits[29:35], [1, 2, 4, 8, 10, 20])
    p2_ok = (sum(bits[29:35]) + bits[35]) % 2 == 0

    # Date (36-41)
    day = bcd(bits[36:42], [1, 2, 4, 8, 10, 20])

    # Weekday (42-44) - ISO 8601: Mon=1, Sun=7
    weekday = bcd(bits[42:45], [1, 2, 4])

    # Month (45-49)
    month = bcd(bits[45:50], [1, 2, 4, 8, 10])

    # Year (50-57) - last 2 digits
    year = bcd(bits[50:58], [1, 2, 4, 8, 10, 20, 40, 80])

    # Parity P3 (bit 58) over bits 36-57
    p3_ok = (sum(bits[36:58]) + bits[58]) % 2 == 0

    return {
        "datetime": (2000 + year, month, day, hour, minute),
        "weekday": weekday,  # 1=Mon..7=Sun
        "utc_offset_hours": utc_offset,
        "dst_announce": bool(dst_announce),
        "leap_announce": bool(leap_announce),
        "reserve_antenna": bool(reserve_antenna),
        "parity": {"P1": p1_ok, "P2": p2_ok, "P3": p3_ok},
        "sync_received": bits[59] is None,
    }
```

## Notas de Receção

- A portadora residual de 15% permite usar o DCF77 como frequência padrão mesmo durante as marcas
  de segundo [^ptb-dcf77-am].
- Uma modulação de fase pseudoaleatória (PRPSK) volta a transmitir o código horário para uma
  sincronização mais precisa [^ptb-dcf77-ptti].
- Desde novembro de 2006 são enviados dados meteorológicos da Meteo Time nos bits 1–14; o uso destes
  bits para alertas à população foi estudado com o serviço alemão de proteção civil (BBK)
  [^ptb-dcf77-ptti].
- Há um emissor de reserva e uma antena de reserva, por isso o DCF77 não tem paragens regulares de
  manutenção, apenas comutações curtas [^ptb-dcf77-ptti].
- Em Portugal o DCF77 é recebido juntamente com o MSF; ver os
  [exercícios de descodificação](03-time-signal-decoding-exercises-pt.md).

[^ptb-dcf77-code]: PTB, "DCF77 time code", https://www.ptb.de/cms/en/ptb/fachabteilungen/abt4/fb-44/ag-442/dissemination-of-legal-time/dcf77/dcf77-time-code/
[^ptb-dcf77-am]: PTB, "DCF77 amplitude modulation", https://www.ptb.de/cms/en/ptb/fachabteilungen/abt4/fb-44/ag-442/dissemination-of-legal-time/dcf77/dcf77-amplitude-modulation.html
[^ptb-dcf77-ptti]: D. Piester, A. Bauch, J. Becker, A. Hoppmann, "Time and Frequency Broadcast with DCF77", Proc. 43rd PTTI Meeting, 2011, pp. 185–196, https://www.ptb.de/cms/fileadmin/internet/fachabteilungen/abteilung_4/4.4_zeit_und_frequenz/pdf/2012_Piester_ProcPTTI2011.pdf
[^bipm-2025]: BIPM, Annual Report on Time Activities, "Time signals", 2025, https://webtai.bipm.org/ftp/pub/tai/annual-reports/bipm-annual-report/TIMESIGNALS/timesignals_2025.pdf
