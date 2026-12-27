# Ficheiros multimédia

Versão inglesa: [README.md](README.md).

Uma pasta por laboratório; os ficheiros usados em mais do que um estão em `shared/`. Cada ficheiro serve os notebooks em inglês e em português.

## Nomes

Minúsculas, palavras separadas por `_`, sem espaços. As gravações chamam-se `<fonte>_<aaaammdd>.wav`, ou `<fonte>_<nn>.wav` quando a data não é conhecida.

## Excertos

As gravações são excertos sem perdas (mesma taxa de amostragem e mesmas amostras) dos originais. Os originais são guardados pelos autores, fora do repositório.

Uma exceção: `lab04/leap_second_20051231.wav` e `lab04/leap_second_20081231.wav` vêm de gravações a 5 milhões e a 1 milhão de amostras por segundo. Foram filtradas até 92 kHz e reamostradas a 200 000 amostras por segundo por [`scripts/make_leap_second_wav.py`](../../scripts/make_leap_second_wav.py). `lab05/loran_c_20060101.wav` vem da mesma gravação de 2005, filtrada até 120 kHz e reamostrada a 250 000 amostras por segundo por [`scripts/make_loran_wav.py`](../../scripts/make_loran_wav.py), para guardar o Loran-C (90–110 kHz).

## Ficheiros

| Ficheiro | Lab | Original | Excerto | Conteúdo |
|---|---|---|---|---|
| `shared/vlf_sample.wav` | 01, 02 | `vlf_sample.wav` | tudo | Amostra de uma gravação de VLF |
| `shared/banner_light.svg`, `shared/banner_dark.svg` | README | gerados por `figures/banner.py` | tudo | Banner do projeto: um espetro por cima de V, L e F em código Morse |
| `shared/saq.png` | não usado | `saq.png` | tudo | Antigo banner do projeto: espetro e espetrograma com o SAQ em 17,2 kHz |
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
| `lab03/saq_20151024.wav` | 01, 03 | `SAQ24102015.wav` | 0:24–0:39 | SAQ e RDL, 24 de outubro de 2015 |
| `lab03/saq_20190630.wav` | 03 | `SAQ30062019.wav` | 1:09–2:01 | SAQ, 30 de junho de 2019 |
| `lab03/rdl_20100630.wav` | não usado | `RDL30062010.wav` | 2:00–2:51 | A mesma gravação que `rdl_20110630.wav`; a data do nome está errada |
| `lab03/rdl_20110630.wav` | 03 | `RDL.wav` | 1:58–2:58 | RDL, Morse FSK em 21,1 kHz, 30 de junho de 2011 |
| `lab04/timesignals_20110202.wav` | 04 | `logfile1_02_02_2011.wav` | 2:23–4:28 | MSF, DCF77 e Beta, 2 de fevereiro de 2011 |
| `lab04/msf_20170505.wav` | 04 | `Avelinha-5-5-2017-I.wav` | 0:00–1:41 | MSF e DCF77, Avelinha, 5 de maio de 2017 |
| `lab04/rjh69_20170828.wav` | 04 | `RJH6928082017_sample_I.wav` | 0:30–1:30 | RJH69 (Beta), 28 de agosto de 2017 |
| `lab04/beta_20170828_morse.wav` | 04 | `28_08_2017_Avelinha.WAV` | 9:58–10:05 | Identificação RJH69 em Morse, 25 kHz |
| `lab04/beta_20170828_time.wav` | 04 | `28_08_2017_Avelinha.WAV` | 17:08–17:13 | Impulsos de tempo Beta, 25 kHz |
| `lab04/beta_20170828_schedule.npz` | 04 | `28_08_2017_Avelinha.WAV` | tudo (53 min), médias de 2 s | Dados reduzidos, 16–28 kHz |
| `lab04/leap_second_20051231.wav` | 04 | `f0000474.dz2`, `f0000475.dz2` | tudo, 0–92 kHz a 200 kHz (ver acima) | MSF, HBG e DCF77 durante o segundo intercalar, 23:59:09–00:01:08 UTC |
| `lab04/leap_second_20081231.wav` | 04 | `f0000140.dz2` | 1:54–3:27, 0–92 kHz a 200 kHz (ver acima) | MSF, HBG e DCF77 durante o segundo intercalar, 23:58:58–00:00:31 UTC |
| `lab05/alpha_20110202.wav` | 05 | `g6.wav` | 0:00–1:00 | Banda Alpha, 2 de fevereiro de 2011 |
| `lab05/loran_c_20060101.wav` | 05 | `f0000475.dz2` | 0:00–0:30, 0–120 kHz a 250 kHz (ver acima) | Cadeias Loran-C 6731 e 7499, 00:00:09–00:00:39 UTC, 1 de janeiro de 2006 |
| `lab06/loop_ns_avelinha_20110225.wav` | 06 | `meuNS2.WAV` | 0:50–1:00 | Um só quadro, eixo norte–sul, 25 de fevereiro de 2011 |
| `lab06/loop_nesw_avelinha_20110225.wav` | 06 | `meuNESO2.WAV` | 0:50–1:00 | Um só quadro, eixo nordeste–sudoeste, 25 de fevereiro de 2011 |
| `lab06/loop_ew_avelinha_20110225.wav` | 06 | `meuEO2.WAV` | 0:50–1:00 | Um só quadro, eixo este–oeste, 25 de fevereiro de 2011 |
| `lab06/loop_nwse_avelinha_20110225.wav` | 06 | `meuNOSE2.WAV` | 0:50–1:00 | Um só quadro, eixo noroeste–sudeste, 25 de fevereiro de 2011 |
| `lab06/rdf_todmorden_20120220.wav` | 06 | `rdf_Todmorden.wav` | 0:00–0:10 | Três canais (quadro 82°, quadro 10°, campo elétrico vertical), 20 de fevereiro de 2012 12:30 UT |


As figuras que usam estes ficheiros são geradas pelos scripts em [`figures/`](../../figures/).

## Origem, estação e licença

| Ficheiros | Estação | Data | Local | Recetor | Licença |
|---|---|---|---|---|---|
| `lab04/timesignals_20110202.wav` | MSF, DCF77 | 2 de fevereiro de 2011 | Miradouro de São Cristóvão, Serra do Montemuro, Portugal | antena de quadro e placa de som | CC BY-SA 4.0 |
| `lab04/msf_20170505.wav` | MSF, DCF77 | 5 de maio de 2017 | Avelinha, Portugal | antena de quadro e placa de som | CC BY-SA 4.0 |
| `lab04/beta_20170828_*`, `lab04/rjh69_20170828.wav` | RJH69 e outras estações Beta | 28 de agosto de 2017 | Avelinha, Portugal | antena de quadro e placa de som | CC BY-SA 4.0 |
| `lab04/leap_second_20051231.wav`, `lab04/leap_second_20081231.wav`, `lab05/loran_c_20060101.wav` | MSF, HBG, DCF77, Loran-C | 31 de dezembro de 2005 – 1 de janeiro de 2006, 31 de dezembro de 2008 – 1 de janeiro de 2009 | Slagelse, Dinamarca | Recetor de Poul-Henning Kamp: antena de quadro e filtro passa-baixo, 5 milhões (2005) ou 1 milhão (2008) de amostras por segundo, base de tempo de rubídio | Gravadas por Poul-Henning Kamp e cedidas por ele ao VLF-LAB em 2026, com "any right to the files that is mine to give"; não está abrangida pela licença do repositório |
| `lab03/rdl_20110630.wav`, `lab03/rdl_20100630.wav` | RDL | 30 de junho de 2011 | Miradouro de São Cristóvão, Serra do Montemuro, Portugal | antena de quadro e placa de som | CC BY-SA 4.0 |
| `lab05/alpha_20110202.wav` | Alpha (RSDN-20) | 2 de fevereiro de 2011 | Miradouro de São Cristóvão, Serra do Montemuro, Portugal (antena este–oeste) | antena de quadro e placa de som | CC BY-SA 4.0 |
| `lab06/loop_*_avelinha_20110225.wav` | Banda VLF, 0–24 kHz | 25 de fevereiro de 2011 | Avelinha, Portugal | um só quadro simples rodado para quatro posições, e placa de som, 48 kHz | CC BY-SA 4.0 |
| `lab06/rdf_todmorden_20120220.wav` | Banda VLF, 3–96 kHz | 20 de fevereiro de 2012 | Todmorden (Lumbutts), Inglaterra, 53,703° N 2,072° O | Recetor de Paul Nicholson: dois quadros de 20 m² e uma antena vertical de campo elétrico, 192 kHz ([Todmorden VLF](https://klubnl.pl/abelian.org/todmorden-vlf.html)) | Gravada pelo falecido Paul Nicholson, G8LMD, e cedida por ele ao VLF-LAB em 2012 para ensino; não está abrangida pela licença do repositório |
| `lab02/vlf_band_01.wav`, `shared/vlf_sample.wav` | banda VLF | não registada | Portugal | antena de quadro e placa de som | CC BY-SA 4.0 |
| `lab03/saq_*` | SAQ (Grimeton) | ver nome do ficheiro | Portugal | antena de quadro e placa de som | CC BY-SA 4.0 |
| `lab03/morse_*.wav` | gerados | não se aplica | não se aplica | não se aplica | CC BY-SA 4.0 |
| `shared/banner_*.svg` | gerados por `figures/banner.py` | não se aplica | não se aplica | não se aplica | CC BY-SA 4.0 |
| `lab01/dtmf_sequence.wav`, `lab01/hidden_image.wav` | gerados por `scripts/make_lab01_sounds.py` | não se aplica | não se aplica | não se aplica | CC BY-SA 4.0 |
| `lab01/cow.wav`, `lab01/crickets.wav`, `lab01/housefly.wav`, `shared/saq.png` | não se aplica | desconhecida | desconhecido | desconhecido | **por confirmar** |

## Imagens de outros autores

| Ficheiro | Conteúdo | Autor | Fonte | Licença |
|---|---|---|---|---|
| `lab06/goniometer_s25.jpg` | Radiogoniómetro S 25 da Royal Navy | HM Signal School, Portsmouth | [Commons](https://commons.wikimedia.org/wiki/File:Radiogoniometer_RN_S25_internal_workings.jpg) | Domínio público |
| `lab06/df_truck_1927.jpg` | Camião de radiogoniometria dos correios britânicos, 1927 | Radio News, julho de 1927 | [Commons](https://commons.wikimedia.org/wiki/File:British_Post_Office_interference_finding_truck_1927.jpg) | Domínio público |
| `lab06/huffduff_antenna_1951.png` | Antena huff-duff, fragata Shamsher, 1951 | Allan C. Green; pormenor de Althiphika | [Commons](https://commons.wikimedia.org/wiki/File:Shamsher_Pakistan_SLV_Green_1951_detail.png) | Domínio público |
| `lab06/huffduff_hms_belfast.jpg` | Recetor huff-duff, HMS Belfast | Rémi Kaupp, 2007 | [Commons](https://commons.wikimedia.org/wiki/File:HMS_Belfast_-_Huff_Duff.jpg) | CC BY-SA 3.0 |
