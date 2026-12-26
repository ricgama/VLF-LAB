# Figuras

Código que gera as figuras de [`wiki/assets/time-signals/`](../wiki/assets/time-signals/) e
[`wiki/assets/alpha/`](../wiki/assets/alpha/), usadas nos notebooks dos Labs 4 e 5, na wiki e no futuro livro em PDF.

```bash
uv run python figures/make_all.py
```

| Script | Figuras | Dados |
|--------|---------|-------|
| `banner.py` | banner do README, para fundo claro e escuro (SVG, em `labs/media/shared/`) | nenhum |
| `diagrams.py` | diagramas dos códigos e sinais MSF e DCF77 (SVG) | nenhum |
| `recordings.py` | exercícios e soluções de um minuto, visão geral da banda, figuras Beta | `labs/media/lab04/` |
| `station_map.py` | mapa do local de receção e dos emissores | Natural Earth (descarregado pelo cartopy) |
| `alpha.py` | espetro da banda Alpha, dois ciclos de impulsos, ciclo médio de 3,6 s, linhas de posição | `labs/media/lab05/` |
| `rdl.py` | diagrama da tecla de Morse e da FSK (SVG), os dois tons do RDL, a mensagem em linhas, descodificação | `labs/media/lab03/` |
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
