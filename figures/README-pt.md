# Figuras

Código que gera as figuras de [`wiki/assets/time-signals/`](../wiki/assets/time-signals/),
[`wiki/assets/vlf/`](../wiki/assets/vlf/), [`wiki/assets/alpha/`](../wiki/assets/alpha/), [`wiki/assets/rdl/`](../wiki/assets/rdl/),
[`wiki/assets/rdf/`](../wiki/assets/rdf/) e [`wiki/assets/loran/`](../wiki/assets/loran/), usadas nos notebooks dos Labs 2 a 6, na wiki e no futuro livro em PDF.

```bash
uv run python figures/make_all.py
```

| Script | Figuras | Dados |
|--------|---------|-------|
| `banner.py` | banner do README, para fundo claro e escuro (SVG, em `labs/media/shared/`) | nenhum |
| `diagrams.py` | diagramas dos códigos e sinais MSF e DCF77 (SVG) | nenhum |
| `recordings.py` | exercícios e soluções de um minuto, visão geral da banda, figuras Beta | `labs/media/lab04/` |
| `station_map.py` | mapa do local de receção e dos emissores | Natural Earth (descarregado pelo cartopy) |
| `vlf_intro.py` | uma onda entre o solo e a ionosfera, de dia e de noite; distância e azimute do DHO38 num mapa centrado em Viseu | Natural Earth, `labs/utils.py` |
| `alpha.py` | espetro da banda Alpha, dois ciclos de impulsos, ciclo médio de 3,6 s, linhas de posição | `labs/media/lab05/` |
| `station_maps.py` | mapas de localização dos novos recetores e emissores: Slagelse com DCF77, MSF e HBG; os recetores Alpha; as cadeias Loran-C | Natural Earth, `labs/utils.py` |
| `hyperbolic.py` | navegação hiperbólica: diferença de distâncias, posição, faixas; faixas Alpha sobre a Europa | `labs/utils.py` |
| `loran.py` | sequência de transmissão Loran-C: um grupo de impulsos, um ciclo da cadeia de Lessay | `labs/utils.py` |
| `rdl.py` | diagrama da tecla de Morse e da FSK (SVG), os dois tons do RDL, a mensagem em linhas, descodificação | `labs/media/lab03/` |
| `rdf.py` | radiogoniometria: um quadro e o seu diagrama em oito, quadros cruzados, frente ou trás, ecrã de Watson-Watt, os quadros de Todmorden | nenhum |
| `four_positions.py` | um só quadro rodado para quatro posições na Avelinha: o quadro, mapa dos seis emissores, sinal em cada posição, os dois passos até à direção | `labs/media/lab06/`, Natural Earth |
| `style.py` | paleta de cores das figuras originais, espetrograma, gravação | |

As figuras com texto existem em dois ficheiros, `_en` e `_pt`. Altere os dicionários
`TEXT` e volte a gerar; nunca edite os ficheiros de saída.

Uma figura de solução só é gerada se os bits descodificados passarem as verificações
de paridade.

`beta_20170828_schedule.npz` é uma versão reduzida (médias de 2 s, 16–28 kHz) de uma
gravação de 53 minutos e 1,8 GB que não está no repositório. Para a reconstruir:

```bash
uv run python figures/recordings.py --schedule-data <caminho para 28_08_2017_Avelinha.WAV>
```

Os scripts substituem os originais em Python 2 (`Timestations_overlap_*.py`,
`*plot_overlap*.py`, `mapa3.py`).
