---
type: Tutorial
title: Sinais Horários MSF, DCF77 e Beta — Exercícios Práticos
description: Exercícios de descodificação com gravações reais feitas em Portugal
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
x-translation-of: 03-time-signal-decoding-exercises
x-source-hash: "b2a32f592fc3"
---

# Descodificação de Sinais Horários — Exercícios Práticos

Exercícios com os sinais horários MSF (60 kHz) e DCF77 (77,5 kHz) recebidos em
Portugal. Os formatos estão descritos em [código de tempo MSF](03-msf-time-code.md) [^npl-msf-spec]
e [código de tempo DCF77](03-dcf77-time-code.md) [^ptb-dcf77-code]. O mesmo trabalho é
feito passo a passo no Lab 4.

## Exercício 1: encontrar as estações

![Espetro e cascata de 55 a 80 kHz](../assets/time-signals/band_overview_pt.png)

1. Quais são os dois picos dos sinais horários?
2. Que outras frequências têm um sinal contínuo?

## Exercício 2: descodificar à mão um minuto MSF

![Código MSF](../assets/time-signals/msf_code_pt.svg)

![Impulsos MSF](../assets/time-signals/msf_signal_pt.svg)

![Um minuto MSF sem anotações](../assets/time-signals/msf_minute_exercise_pt.png)

Leia os bits A e B de cada segundo (portadora desligada significa 1) e determine a data
e a hora. Verifique o identificador de minuto e os quatro bits de paridade.

## Exercício 3: descodificar à mão um minuto DCF77

![Código DCF77](../assets/time-signals/dcf77_code_pt.svg)

![Impulsos DCF77](../assets/time-signals/dcf77_signal_pt.svg)

![Um minuto DCF77 sem anotações](../assets/time-signals/dcf77_minute_exercise_pt.png)

É o mesmo minuto do exercício 2. Leia um bit por segundo, descodifique a data e a hora
e verifique P1, P2 e P3. Porque é que a hora é diferente da do MSF?

## Exercício 4: descodificar com Python

Execute na pasta dos notebooks em português:

```python
import soundfile as sf
from utils import (
    carrier_envelope,
    decode_dcf77_bitstream,
    decode_msf_bitstream,
    extract_dcf77_bits_from_envelope,
    extract_msf_bits_from_envelope,
)

signal, fs = sf.read("../../media/lab04/timesignals_20110202.wav")

msf = carrier_envelope(signal, fs, 60000)
for start, bit_a, bit_b in extract_msf_bits_from_envelope(msf):
    result = decode_msf_bitstream(bit_a, bit_b)
    print(start, result["datetime"], result["parity"])

dcf77 = carrier_envelope(signal, fs, 77500)
for start, bits in extract_dcf77_bits_from_envelope(dcf77):
    result = decode_dcf77_bitstream(bits)
    print(start, result["datetime"], result["parity"])
```

Um resultado só é fiável quando todas as paridades são `True`. Um desvanecimento pode
trocar um único bit e dar uma hora errada.

## Exercício 5: uma gravação que ainda não viu

Mude o nome do ficheiro para `msf_20170505.wav`, gravado na noite de 5 de maio de 2017.
Preveja a diferença entre as horas MSF e DCF77 antes de executar o código.

## Exercício 6: o sistema russo Beta

O horário está em [sinais horários Beta](03-beta-time-signals-pt.md).

![53 minutos de transmissões Beta](../assets/time-signals/beta_20170828_schedule_pt.png)

1. Por que ordem surgem as frequências e quanto tempo dura cada uma?

![Identificação da estação em Morse](../assets/time-signals/beta_20170828_morse_pt.png)

2. Descodifique o código Morse. Que estação é?

![Impulsos de tempo](../assets/time-signals/beta_20170828_time_pt.png)

3. De quanto em quanto tempo surge um impulso mais longo?

## Soluções

1. MSF a 60 kHz e DCF77 a 77,5 kHz.
2. [Solução MSF](../assets/time-signals/msf_minute_solution_pt.png): 2 de fevereiro de 2011, 16:28, hora do
   Reino Unido.
3. [Solução DCF77](../assets/time-signals/dcf77_minute_solution_pt.png): 2 de fevereiro de 2011, 17:28 CET. A
   hora CET está uma hora adiantada em relação à do Reino Unido.
4. MSF: 16:28 e 16:29. DCF77: 17:28.
5. MSF 5 de maio de 2017, 23:01 (hora de verão britânica). DCF77 6 de maio de 2017, 00:01
   (CEST).
6. 25,0, 25,1, 25,5, 23,0 e 20,5 kHz. A estação é a RJH69, enviada duas vezes. Surge um
   impulso mais longo em cada segundo, separado por dez intervalos curtos.

## Conceitos Relacionados

- [Observações de sinais horários](03-time-signal-observations-pt.md)
- [Sinais horários Beta](03-beta-time-signals-pt.md)

[^npl-msf-spec]: https://www.npl.co.uk/getattachment/2afd4c3b-fc8d-486c-b2b9-fc9a5a66394c/msf-time-date-code-2019.pdf
[^ptb-dcf77-code]: https://www.ptb.de/cms/en/ptb/fachabteilungen/abt4/fb-44/ag-442/dissemination-of-legal-time/dcf77/dcf77-time-code/
