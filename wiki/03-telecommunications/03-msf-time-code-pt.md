---
type: Reference
title: Especificação do Sinal Horário MSF de 60 kHz
description: Especificação técnica do código de hora e data MSF emitido de Anthorn, Reino Unido
okf_version: "0.3"
generated:
  by: agent:claude-opus-5-5
  at: "2026-12-13T23:45:00Z"
status: draft
tags: [msf, time-signal, 60khz, npl, uk, bcd, dut1, amplitude-modulation]
sources:
  - id: npl-msf-spec
    resource: https://www.npl.co.uk/getattachment/2afd4c3b-fc8d-486c-b2b9-fc9a5a66394c/msf-time-date-code-2019.pdf
    title: MSF 60 kHz Time and Date Code (NPL CTM001)
    author: National Physical Laboratory
    last_modified: "2019-03-01"
    classification: source:official
  - id: bipm-2025
    resource: https://webtai.bipm.org/ftp/pub/tai/annual-reports/bipm-annual-report/TIMESIGNALS/timesignals_2025.pdf
    title: BIPM Annual Report on Time Activities, Time signals (2025)
    author: Bureau International des Poids et Mesures
    last_modified: "2026-03-31"
    classification: source:official
x-translation-of: 03-msf-time-code
x-source-hash: "2c50f6fb4eec"
---

# Especificação do Sinal Horário MSF de 60 kHz

O MSF é o sinal de frequência padrão e hora do Reino Unido. É emitido de Anthorn (54°55'N, 3°15'W) e difunde os padrões nacionais de tempo e frequência mantidos pelo National Physical Laboratory (NPL) [^npl-msf-spec].

## Características do Sinal

| Parâmetro | Valor | Fonte |
|-----------|-------|--------|
| Frequência | 60 kHz | [^npl-msf-spec] |
| Exatidão da frequência | ±2×10⁻¹² | [^npl-msf-spec] |
| Potência radiada | 15 kW (monopolo efetivo) | [^npl-msf-spec] |
| Intensidade de campo | >10 mV/m a 100 km; >100 µV/m a 1000 km | [^npl-msf-spec] |
| Modulação | AM 100% (liga-desliga) | [^npl-msf-spec] |
| Utilização | Muito usado no norte e oeste da Europa | [^npl-msf-spec] |
| Referência de tempo | UTC(NPL) | [^bipm-2025] |
| Exatidão da marca de segundo | melhor que 1 ms | [^npl-msf-spec] |

## Esquema de Modulação

**Bits de polaridade negativa** (portadora DESLIGADA = 1 lógico, portadora LIGADA = 0 lógico) [^npl-msf-spec]:

- **Marca de segundo**: pelo menos 500 ms de portadora LIGADA, seguidos de 100 ms DESLIGADA
- **Marca de minuto (segundo 00)**: 500 ms de portadora DESLIGADA (identificador único)
- **Segundos de dados (01-59)**: 100 ms DESLIGADA + bit A (100 ms) + bit B (100 ms) + ≥700 ms de portadora LIGADA
- **Tempos dos bits**: bit A entre 100 e 200 ms, bit B entre 200 e 300 ms depois do início do segundo

Se cada segundo = dez intervalos de 100 ms:
- Marca de minuto: `1111100000`
- Segundos de dados: `1AB0000000` (com A,B ∈ {0,1}) [^npl-msf-spec]

## Atribuição dos Bits (bits A e B dos segundos 01–59)

### Identificador de Minuto (bits 52A-59A)
```
Bit:  52A 53A 54A 55A 56A 57A 58A 59A
Val:   0   1   1   1   1   1   1   0
```
A sequência `01111110` identifica de forma única a passagem de minuto [^npl-msf-spec].

### Código DUT1 (bits 01B-16B) — diferença UT1 - UTC
Codificado em unário (código termómetro) [^npl-msf-spec]:

| DUT1 (ms) | Bits a 1 |
|-----------|---------------|
| 0 | nenhum |
| +100 a +800 | 01B-08B (consecutivos a partir de 01B) |
| -100 a -800 | 09B-16B (consecutivos a partir de 09B) |

Exemplo: DUT1 = +0,5 s → bits 01B-05B = 1 [^npl-msf-spec].

### Código de Hora e Data (BCD, bits 17A-51A) — hora legal do Reino Unido (UTC ou UTC+1)

| Bits | Peso | Campo | Intervalo |
|------|--------|-------|-------|
| 17A-24A | 80,40,20,10,8,4,2,1 | Ano | 00-99 |
| 25A-29A | 10,8,4,2,1 | Mês | 01-12 |
| 30A-35A | 20,10,8,4,2,1 | Dia do mês | 01-31 |
| 36A-38A | 4,2,1 | Dia da semana | 0=dom..6=sáb |
| 39A-44A | 20,10,8,4,2,1 | Hora | 00-23 |
| 45A-51A | 40,20,10,8,4,2,1 | Minuto | 00-59 |

**Nota**: o código descreve o minuto *seguinte* àquele em que é emitido, na hora legal do Reino Unido (UTC no inverno, UTC+1 h no verão) [^npl-msf-spec].

### Bits de Paridade (paridade ímpar)
| Bit | Abrange |
|-----|--------|
| 54B | 17A-24A (Ano) |
| 55B | 25A-35A (Mês + Dia) |
| 56B | 36A-38A (Dia da semana) |
| 57B | 39A-51A (Hora + Minuto) |

### Bits da Hora de Verão
| Bit | Significado |
|-----|---------|
| 53B | Aviso de mudança de hora (ativo nos 61 min antes da mudança) |
| 58B | Hora de verão em vigor (1 = BST, 0 = UTC) |

## Segundos Intercalares
Excecionalmente, um minuto UTC pode ter 61 segundos (segundo intercalar positivo) ou 59 segundos
(segundo intercalar negativo). Nesse minuto o código de hora e data fica deslocado um segundo em
relação ao início do minuto [^npl-msf-spec].

## Algoritmo de Descodificação (Pseudocódigo)

```python
def decode_msf_bitstream(bit_a, bit_b):
    """
    bit_a, bit_b: lists of 60 bits each (second 00-59)
    Returns: dict with time, date, DUT1, parity_ok, dst
    """
    # Verify minute marker
    assert bit_a[0] == 1 and bit_b[0] == 1

    # Minute identifier check (bits 52-59 of A)
    minute_id = bit_a[52:60]
    assert minute_id == [0, 1, 1, 1, 1, 1, 1, 0]

    # DUT1 from bits 1-16 of B
    dut1 = decode_dut1(bit_b[1:17])

    # BCD time/date from bits 17-51 of A
    year = bcd_to_int(bit_a[17:25], weights=[80, 40, 20, 10, 8, 4, 2, 1])
    month = bcd_to_int(bit_a[25:30], weights=[10, 8, 4, 2, 1])
    day = bcd_to_int(bit_a[30:36], weights=[20, 10, 8, 4, 2, 1])
    dow = bcd_to_int(bit_a[36:39], weights=[4, 2, 1])
    hour = bcd_to_int(bit_a[39:45], weights=[20, 10, 8, 4, 2, 1])
    minute = bcd_to_int(bit_a[45:52], weights=[40, 20, 10, 8, 4, 2, 1])

    # Parity checks
    parity = {
        "year": odd_parity(bit_a[17:25] + [bit_b[54]]),
        "date": odd_parity(bit_a[25:36] + [bit_b[55]]),
        "dow": odd_parity(bit_a[36:39] + [bit_b[56]]),
        "time": odd_parity(bit_a[39:52] + [bit_b[57]]),
    }

    dst_warning = bit_b[53]
    dst_active = bit_b[58]

    return {
        "datetime": (year, month, day, hour, minute),
        "dow": dow,
        "dut1": dut1,
        "parity": parity,
        "dst_warning": dst_warning,
        "dst_active": dst_active,
    }
```

## Manutenção

A emissão é contínua, exceto durante a manutenção: 10:00–14:00 UTC na segunda quinta-feira de
dezembro e março, e 09:00–13:00 UTC na segunda quinta-feira de junho e setembro. Um período de
manutenção mais longo no verão é anunciado todos os anos [^bipm-2025].

## Notas de Receção

- A antena é praticamente omnidirecional, por isso o campo depende sobretudo da distância
  [^npl-msf-spec].
- Interferências locais de fontes comutadas e iluminação LED podem esconder o sinal.
- Em Portugal o MSF é recebido juntamente com o DCF77; ver os
  [exercícios de descodificação](03-time-signal-decoding-exercises-pt.md).

[^npl-msf-spec]: National Physical Laboratory, "MSF 60 kHz Time and Date Code", 2019, https://www.npl.co.uk/getattachment/2afd4c3b-fc8d-486c-b2b9-fc9a5a66394c/msf-time-date-code-2019.pdf
[^bipm-2025]: BIPM, Annual Report on Time Activities, "Time signals", 2025, https://webtai.bipm.org/ftp/pub/tai/annual-reports/bipm-annual-report/TIMESIGNALS/timesignals_2025.pdf
