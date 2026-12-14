# Ficheiros multimédia

Versão inglesa: [README.md](README.md).

Uma pasta por laboratório; os ficheiros usados em mais do que um estão em `shared/`. Cada ficheiro serve os notebooks em inglês e em português.

## Nomes

Minúsculas, palavras separadas por `_`, sem espaços. As gravações chamam-se `<fonte>_<aaaammdd>.wav`, ou `<fonte>_<nn>.wav` quando a data não é conhecida.

## Excertos

As gravações são excertos sem perdas (mesma taxa de amostragem e mesmas amostras) dos originais. Os originais são guardados pelos autores, fora do repositório.

## Ficheiros

| Ficheiro | Lab | Original | Excerto | Conteúdo |
|---|---|---|---|---|
| `shared/vlf_sample.wav` | 01, 02 | `vlf_sample.wav` | tudo | Amostra de uma gravação de VLF |
| `shared/saq.png` | README | `saq.png` | tudo | Imagem do projeto |
| `lab01/cow.wav` | 01 | `cow.wav` | tudo | Mugido de vaca |
| `lab01/crickets.wav` | 01 | `crickets.wav` | tudo | Grilos |
| `lab01/housefly.wav` | 01 | `housefly.wav` | tudo | Mosca |
| `lab01/dtmf_sequence.wav` | 01 | gerado | tudo | Tons telefónicos DTMF (teclas 15924) |
| `lab01/hidden_image.wav` | 01 | gerado | tudo | Palavra escondida num espetrograma |
| `lab02/vlf_band_01.wav` | 02 | `obser_001.wav` | 0:00–0:30 | Banda larga VLF/LF |
| `lab03/morse_00.wav` | 03 | `MORSE_00.wav` | tudo | Exercício de Morse gerado |
| `lab03/morse_01.wav` | 03 | `MORSE_01.wav` | tudo | Exercício de Morse gerado |
| `lab03/morse_02.wav` | 03 | `MORSE_02.wav` | tudo | Exercício de Morse gerado |
| `lab03/morse_03.wav` | 03 | `MORSE_03.wav` | tudo | Exercício de Morse gerado |
| `lab03/morse_04.wav` | 03 | `MORSE_04.wav` | tudo | Exercício de Morse gerado |
| `lab03/saq_20101024.wav` | 03 | `SAQ24102010.wav` | 0:30–0:57 | SAQ, 24 de outubro de 2010 |
| `lab03/saq_20151024.wav` | 03 | `SAQ24102015.wav` | 0:24–0:39 | SAQ e RDL, 24 de outubro de 2015 |
| `lab03/saq_20190630.wav` | 03 | `SAQ30062019.wav` | 1:09–2:01 | SAQ, 30 de junho de 2019 |
| `lab03/rdl_20100630.wav` | 03 | `RDL30062010.wav` | 2:00–2:51 | RDL, 30 de junho de 2010 |
| `lab03/rdl_20110630.wav` | 03 | `RDL.wav` | 1:58–2:58 | RDL, Morse FSK em 21,1 kHz, 30 de junho de 2011 |
| `lab04/timesignals_20110202.wav` | 04 | `logfile1_02_02_2011.wav` | 2:23–4:28 | MSF, DCF77 e Beta, 2 de fevereiro de 2011 |
| `lab04/msf_20170505.wav` | 04 | `Avelinha-5-5-2017-I.wav` | 0:00–1:41 | MSF e DCF77, Avelinha, 5 de maio de 2017 |
| `lab04/rjh69_20170828.wav` | 04 | `RJH6928082017_sample_I.wav` | 0:30–1:30 | RJH69 (Beta), 28 de agosto de 2017 |
| `lab04/beta_20170828_morse.wav` | 04 | `28_08_2017_Avelinha.WAV` | 9:58–10:05 | Identificação RJH69 em Morse, 25 kHz |
| `lab04/beta_20170828_time.wav` | 04 | `28_08_2017_Avelinha.WAV` | 17:08–17:13 | Impulsos de tempo Beta, 25 kHz |
| `lab04/beta_20170828_schedule.npz` | 04 | `28_08_2017_Avelinha.WAV` | tudo (53 min), médias de 2 s | Dados reduzidos, 16–28 kHz |
| `lab05/alpha_20110202.wav` | 05 | `g6.wav` | 0:00–1:00 | Banda Alpha, 2 de fevereiro de 2011 |


As figuras que usam estes ficheiros são geradas pelos scripts em [`figures/`](../../figures/).

## Origem, estação e licença

| Ficheiros | Estação | Data | Local | Recetor | Licença |
|---|---|---|---|---|---|
| `lab04/timesignals_20110202.wav` | MSF, DCF77 | 2 de fevereiro de 2011 | Miradouro de São Cristóvão, Serra do Montemuro, Portugal | antena de quadro e placa de som | CC BY-SA 4.0 |
| `lab04/msf_20170505.wav` | MSF, DCF77 | 5 de maio de 2017 | Avelinha, Portugal | antena de quadro e placa de som | CC BY-SA 4.0 |
| `lab04/beta_20170828_*`, `lab04/rjh69_20170828.wav` | RJH69 e outras estações Beta | 28 de agosto de 2017 | Avelinha, Portugal | antena de quadro e placa de som | CC BY-SA 4.0 |
| `lab03/rdl_20110630.wav` | RDL | 30 de junho de 2011 | Miradouro de São Cristóvão, Serra do Montemuro, Portugal | antena de quadro e placa de som | CC BY-SA 4.0 |
| `lab05/alpha_20110202.wav` | Alpha (RSDN-20) | 2 de fevereiro de 2011 | Miradouro de São Cristóvão, Serra do Montemuro, Portugal (antena este–oeste) | antena de quadro e placa de som | CC BY-SA 4.0 |
| `lab02/vlf_band_01.wav`, `shared/vlf_sample.wav` | banda VLF | não registada | Portugal | antena de quadro e placa de som | CC BY-SA 4.0 |
| `lab03/saq_*`, `lab03/rdl_20100630.wav` | SAQ (Grimeton), RDL | ver nome do ficheiro | Portugal | antena de quadro e placa de som | CC BY-SA 4.0 |
| `lab03/morse_*.wav` | gerados | não se aplica | não se aplica | não se aplica | CC BY-SA 4.0 |
| `lab01/dtmf_sequence.wav`, `lab01/hidden_image.wav` | gerados por `scripts/make_lab01_sounds.py` | não se aplica | não se aplica | não se aplica | CC BY-SA 4.0 |
| `lab01/cow.wav`, `lab01/crickets.wav`, `lab01/housefly.wav`, `shared/saq.png` | não se aplica | desconhecida | desconhecido | desconhecido | **por confirmar** |
