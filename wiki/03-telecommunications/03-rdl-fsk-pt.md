---
type: Reference
title: RDL e Código Morse por Desvio de Frequência
description: O sinal VLF da Marinha russa conhecido por RDL, como a modulação por desvio de frequência transporta código Morse, e uma mensagem descodificada da nossa gravação de 2011
okf_version: "0.3"
generated:
  by: agent:claude-opus-5-5
  at: "2026-12-14T12:00:00Z"
status: draft
tags: [rdl, fsk, morse, russian-navy, vlf, krasnodar]
sources:
  - id: udxf-navy
    resource: https://www.udxf.nl/Russian%20navy.pdf
    title: Russian Navy, Voyenno-Morskoy Flot Rossii
    author: Fritz Nusser, Utility DXers Forum (UDXF)
    last_modified: "2020-12-01"
    classification: source:community
  - id: sigid-rdl
    resource: https://www.sigidwiki.com/wiki/RDL_VLF
    title: RDL VLF, Signal Identification Wiki
    author: Signal Identification Wiki contributors
    last_modified: "2026-12-14"
    classification: source:community
  - id: wiki-vlf-list
    resource: https://en.wikipedia.org/wiki/List_of_VLF_transmitters
    title: List of VLF transmitters
    author: Wikipedia contributors
    last_modified: "2026-12-12"
    classification: source:community
  - id: lutz-strange
    resource: http://www.vlf.it/harald/strangerec.htm
    title: Reception of strange signals with a PC
    author: Harald Lutz, www.vlf.it
    last_modified: "2001-08-05"
    classification: source:community
  - id: g4cnn-rdl
    resource: https://www.qsl.net/g4cnn/vlf/rdl.htm
    title: RDL
    author: John Sexton, G4CNN
    last_modified: "2026-12-14"
    classification: source:community
x-translation-of: 03-rdl-fsk
x-source-hash: "653268eb7c22"
---

# RDL e Código Morse por Desvio de Frequência

Os radiouvintes chamam **RDL** a um sinal VLF da Marinha russa que se ouve sobretudo em
18,1 kHz. Durante parte do tempo envia código Morse, e fá-lo sem nunca desligar a portadora:
salta entre duas frequências. É a **modulação por desvio de frequência (FSK**, do inglês
*frequency shift keying*).

Não encontrámos nenhuma descrição oficial ou académica do RDL. Tudo nesta página vem de
radiouvintes que publicam as suas observações e da nossa própria gravação.

## O que os radiouvintes relatam

- **Local.** As listas de emissores VLF situam o RDL em Krasnodar, Rússia, em 18,1 kHz, a
  44°46′24″ N, 39°32′50″ E, com uma torre central de 425 m [^wiki-vlf-list]. Um radiouvinte
  britânico descreve-o como "very strong in UK" (muito forte no Reino Unido) [^g4cnn-rdl].
- **Frequências.** 18,1, 21,1 e 27,3 kHz [^sigid-rdl]. Em 2001 outro radiouvinte registou o
  RDL em 21,1 kHz como um emissor "raramente ativo", ouvido a 5 de agosto de 2001 "só durante
  alguns segundos" [^lutz-strange].
- **Dois modos.** Um modo digital FSK rápido, usado na maior parte do tempo, e um modo FSK
  lento em código Morse, em texto claro, com um indicativo e números [^sigid-rdl].
- **Uma rede, seis emissores.** O Estado-Maior General das forças armadas russas tem uma rede
  VLF de seis emissores, nos mesmos locais que os [sinais horários Beta](03-beta-time-signals-pt.md).
  A frequência de 18,1 kHz só é usada para mensagens FSK em código Morse ou no modo digital
  CIS 36/50, e só uma estação está no ar de cada vez [^udxf-navy].

O último ponto é importante: nas mensagens em Morse, RDL é um **indicativo dos
destinatários**, usado "for short routine messages, for long 5FG messages and for Strategic
Flash Messages" (para mensagens curtas de rotina, mensagens longas em grupos de cinco
algarismos e mensagens estratégicas urgentes) [^udxf-navy]. RDL diz para quem é a mensagem.
Não diz qual dos seis emissores a enviou.

## Duas maneiras de enviar código Morse

Uma tecla de Morse tem duas posições: em baixo e em cima. Um emissor pode mostrá-las de duas
maneiras.

![Tecla de Morse, modulação liga-desliga, modulação por desvio de frequência e o espetrograma que dão](../assets/rdl/rdl_keying_pt.svg)

- **Modulação liga-desliga.** A portadora está ligada enquanto a tecla está em baixo e
  desligada enquanto está em cima. É assim que o SAQ, em Grimeton, envia Morse (Lab 3).
- **Modulação por desvio de frequência.** A portadora nunca para. A tecla em baixo envia uma
  frequência, a *marca*; a tecla em cima envia uma frequência um pouco diferente, o
  *espaço*. A diferença entre elas é o *desvio*.

Num espetrograma, a modulação liga-desliga dá uma linha tracejada. A FSK dá **duas linhas
tracejadas que se alternam**: onde uma tem um traço, a outra tem um intervalo.

Para ler FSK, um recetor pergunta em cada instante: qual das duas frequências é mais forte?
Se for a marca, a tecla está em baixo.

## A nossa gravação, 30 de junho de 2011

Gravámos o RDL em 21,1 kHz no Miradouro de São Cristóvão, Serra do Montemuro, Portugal, a
cerca de 3850 km de Krasnodar, com uma antena de quadro e uma placa de som. Um excerto de 60
segundos está em [`labs/media/lab03/rdl_20110630.wav`](../../labs/media/lab03/rdl_20110630.wav).

### Dois tons

![Espetro da gravação: os picos do espaço e da marca a 74 Hz um do outro, e a estação francesa FTA](../assets/rdl/rdl_tones_pt.png)

| Grandeza | Valor |
|---|---:|
| Espaço (tecla em cima) | 21 061 Hz |
| Marca (tecla em baixo) | 21 135 Hz |
| Desvio | 74 Hz |
| Centro | 21 098 Hz |
| Duração de um ponto | cerca de 70 ms |

O centro está perto de 21,1 kHz. A marca é a frequência mais alta. Um ponto de 70 ms
corresponde a cerca de 17 palavras por minuto. A bossa larga em 20,9 kHz é outro emissor, o
FTA de Sainte-Assise, França [^wiki-vlf-list].

### A mensagem

![Espetrograma da mensagem do RDL em quatro linhas de 11 segundos](../assets/rdl/rdl_message_pt.png)

Comparar a intensidade dos dois tons dá a posição da tecla, e as durações das marcas e dos
intervalos dão as letras.

![Amplitude da marca e do espaço, e a tecla em baixo/cima que dão: R D L R D L](../assets/rdl/rdl_decoding_pt.png)

A gravação completa tem a mesma mensagem duas vezes, depois de uma linha de `U`, entre dois
troços do modo digital rápido:

```text
UUUUUUU XXX XXX RDL RDL 78309 93931 NANOSNIK 6424 5988 K
```

Cada parte corresponde à forma que os radiouvintes descrevem para as *xxx Strategic Flash
Messages* [^udxf-navy]:

| Parte | Significado relatado pelos radiouvintes |
|---|---|
| `UUUUUUU` | "começa agora a emissão na vossa direção" |
| `XXX XXX` | uma mensagem urgente |
| `RDL RDL` | indicativo dos destinatários |
| `78309 93931` | grupos de cinco algarismos |
| `NANOSNIK` | uma palavra de código, sempre um substantivo |
| `6424 5988` | grupos que acompanham a palavra de código |
| `K` | espera-se uma resposta |

A mesma fonte cita uma mensagem com esta forma recebida em 18,1 kHz a 12 de abril de 2006:
`xxx xxx RDL RDL 25001 95801 brennyj 5369 1092 k` [^udxf-navy]. O significado das palavras e
dos números é secreto.

## Experimenta

O Lab 3, secção C, carrega o excerto, mede os dois tons e descodifica a mensagem com
`fsk_marks` e `decode_morse` de `labs/utils.py`. As figuras desta página são feitas por
[`figures/rdl.py`](../../figures/rdl.py).

## Conceitos Relacionados

- [Sinais horários russos Beta em VLF](03-beta-time-signals-pt.md)
- [Observações de sinais horários](03-time-signal-observations-pt.md)
- [Sistema de navegação Alpha](03-alpha-rsdn20-pt.md)

[^udxf-navy]: F. Nusser, "Russian Navy, Voyenno-Morskoy Flot Rossii", UDXF, versão final de junho de 2013, última atualização em dezembro de 2020, secções 1.2.2, 1.2.3 e 1.9, https://www.udxf.nl/Russian%20navy.pdf
[^sigid-rdl]: Signal Identification Wiki, "RDL VLF", https://www.sigidwiki.com/wiki/RDL_VLF
[^wiki-vlf-list]: Wikipedia, "List of VLF transmitters", https://en.wikipedia.org/wiki/List_of_VLF_transmitters
[^lutz-strange]: H. Lutz, "Reception of strange signals with a PC", www.vlf.it, http://www.vlf.it/harald/strangerec.htm
[^g4cnn-rdl]: J. Sexton, G4CNN, "RDL", https://www.qsl.net/g4cnn/vlf/rdl.htm
