<picture>
  <source media="(prefers-color-scheme: dark)" srcset="labs/media/shared/banner_dark.svg">
  <img alt="VLF-LAB" src="labs/media/shared/banner_light.svg">
</picture>

[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/ricgama/VLF-LAB/master)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.11.5+](https://img.shields.io/badge/python-3.11.5+-blue.svg)](https://www.python.org/downloads/)

English version: [README.md](README.md).

O **VLF-LAB** é uma coleção de notebooks Jupyter para análise e estudo de sinais de **muito baixa frequência (VLF)**, pensada como recurso educativo aberto que introduz **matemática, física e telecomunicações** através da análise prática de sinais de rádio.

---

## Visão Educativa

O VLF-LAB transforma o mundo invisível da rádio de baixa frequência num espaço que se pode tocar, ouvir e ver, para o **ensino STEAM** (Ciência, Tecnologia, Engenharia, Artes, Matemática). Os alunos trabalham com gravações VLF reais para explorar:

- **Matemática**: análise de Fourier, teoria da amostragem, sobreposição de ondas, geometria esférica, ângulos e azimutes
- **Física**: propagação eletromagnética, física da ionosfera, modos de guia de onda, interações Sol-Terra
- **Telecomunicações**: código Morse (CW), sinais horários (DCF77, MSF), sistemas de navegação (Alpha, Beta), VLF militar, radiogoniometria
- **História**: o alternador Alexanderson do SAQ, Watson-Watt e os primeiros radiogoniómetros, o HF/DF na Segunda Guerra Mundial
- **Engenharia**: projeto de recetores, teoria de antenas, processamento de sinal, análise de espetrogramas

---

## Laboratórios

| Lab | Título | Tema | Estado |
|-----|--------|------|--------|
| **01** | Análise de Sinal | Amostragem, FFT, espetrogramas, compromissos de resolução | Concluído |
| **02** | Introdução ao VLF | Banda VLF, emissores, mapas, distância e azimute | Concluído |
| **03** | Morse & SAQ | Descodificação de CW, alternador Alexanderson, património da UNESCO | Concluído |
| **04** | Estações Horárias | DCF77, MSF, Beta (russo), codificação da hora | Concluído |
| **05** | Navegação Alpha | Navegação hiperbólica, sistema russo Alpha | Concluído |
| **06** | Radiogoniometria | Antenas de quadro cruzadas, Watson-Watt, espetrograma colorido pela direção | Concluído |
| **07** | Erupções Solares e SID | Dia e noite, perturbações ionosféricas súbitas, raios X do GOES | Planeado |
| **08** | Rádio Natural | Sferics, tweeks, whistlers | Planeado |

Cada laboratório existe em **inglês** (`labs/notebooks/en/`) e em **português** (`labs/notebooks/pt/`), célula a célula. Cada um começa com uma pergunta, os objetivos, os pré-requisitos e o tempo estimado, dá um exemplo resolvido antes de cada exploração e termina com perguntas de "verifica se percebeste".

A [`wiki/`](wiki/) reúne as páginas de enquadramento (fundamentos, física do VLF, telecomunicações, processamento de sinal, hardware, educação) e está escrita para vir a ser um livro em PDF.

---

## Início Rápido

### Com `uv` (recomendado, mais rápido)

```bash
# Instalar o uv, se ainda não estiver instalado
curl -LsSf https://astral.sh/uv/install.sh | sh

# Clonar e preparar
git clone https://github.com/ricgama/VLF-LAB
cd VLF-LAB

# Criar o ambiente virtual e instalar as dependências
uv sync --all-extras

# Ativar o ambiente
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows

# Instalar o kernel do Jupyter
uv run python -m ipykernel install --name vlf-lab --user

# Abrir o Jupyter
uv run jupyter lab
```

### Com pip

```bash
git clone https://github.com/ricgama/VLF-LAB
cd VLF-LAB

# Criar o ambiente virtual
python -m venv .venv
source .venv/bin/activate  # Linux/macOS
# .venv\Scripts\activate   # Windows

# Instalar as dependências
pip install -e .[dev]

# Instalar o kernel do Jupyter
python -m ipykernel install --name vlf_lab --user

# Abrir o Jupyter
jupyter lab
```

---

## Estrutura do Repositório

```
VLF-LAB/
├── AGENTS.md                 # Regras do projeto e dos agentes
├── README.md                 # Versão inglesa deste ficheiro
├── README-pt.md              # Este ficheiro
├── LICENSE                   # MIT (código)
├── LICENSE-CONTENT.md        # CC BY-SA 4.0 (conteúdo educativo)
├── pyproject.toml            # Configuração do projeto para uv/pip
├── docs/
│   ├── vlf-lab-vision.md     # Potencial educativo STEAM
│   ├── vlf-resources.md      # Referências VLF e fontes abertas e verificadas
│   ├── lab-template-pt.md    # Como se organiza um laboratório (EN, PT)
│   ├── roadmap.md            # Lista de melhorias (EN)
│   └── roadmap-pt.md         # Lista de melhorias (PT)
├── figures/                  # Scripts que geram as figuras da wiki e dos notebooks
├── scripts/check.py          # Verificações de coerência do repositório
├── tests/                    # Testes pytest do utils.py e das verificações
├── wiki/                     # Páginas de enquadramento (pacote OKF, futuro livro em PDF)
├── labs/
│   ├── utils.py              # Funções partilhadas (sinal, mapas, descodificação, radiogoniometria)
│   ├── media/                # Áudio e imagens, uma pasta por laboratório (ver o seu README)
│   └── notebooks/
│       ├── en/               # Notebooks em inglês (6 laboratórios)
│       └── pt/               # Notebooks em português (6 laboratórios)
```

---

## Desenvolvimento

### Instalar as dependências de desenvolvimento

```bash
# Com uv (recomendado)
uv sync --all-extras

# Com pip
pip install -e .[dev]
```

### Qualidade do código

```bash
# Formatar o código
uv run ruff format .
uv run black .

# Verificar o estilo
uv run ruff check .

# Verificar os tipos
uv run mypy labs/utils.py

# Correr os testes
uv run pytest

# Coerência do repositório (notebooks, media, wiki, traduções, paletas)
uv run python scripts/check.py --execute --online
```

### Qualidade dos notebooks

```bash
# Verificar o código dos notebooks
uv run nbqa ruff check labs/notebooks/

# Verificar as ligações nos ficheiros markdown
uv run lychee docs/*.md README.md
```

---

## Documentação

- **[Visão STEAM](docs/vlf-lab-vision.md)** - Filosofia educativa e ideias de atividades
- **[Recursos VLF](docs/vlf-resources.md)** - Ligações e referências
- **[Roadmap](docs/roadmap-pt.md)** ([EN](docs/roadmap.md)) - Lista de melhorias

---

## Dependências Principais

| Pacote | Para quê |
|--------|----------|
| `numpy`, `scipy` | Cálculo numérico, FFT, processamento de sinal |
| `matplotlib` | Gráficos, espetrogramas, cascatas |
| `cartopy` | Projeções geográficas, mapas de emissores |
| `soundfile` | Leitura e escrita de áudio (WAV/FLAC) |
| `ipywidgets` | Controlos interativos nos notebooks |
| `tqdm` | Barras de progresso em cálculos longos |

---

## Ficheiros de Media

A pasta `labs/media/` contém gravações VLF reais:

- **Gravações de emissores**: SAQ (17,2 kHz), DCF77 (77,5 kHz), MSF (60 kHz), Alpha, Beta, RDL, VLF militar
- **Um só quadro em quatro posições** (Avelinha, Portugal, 2011), para radiogoniometria com uma única antena
- **Gravação de três canais** (duas antenas de quadro cruzadas e uma antena vertical) de Todmorden, Inglaterra, para radiogoniometria
- **Rádio natural**: sferics, whistlers (quando disponíveis)
- **Exemplos de áudio**: código Morse, DTMF, imagens escondidas em espetrogramas
- **Sinais de teste**: vaca, grilos, mosca, para praticar a análise espetral

A origem, o local, o recetor e a licença de cada ficheiro estão em [`labs/media/README-pt.md`](labs/media/README-pt.md).

---

## Contribuir

1. Faz um fork do repositório
2. Cria um ramo (`git checkout -b feature/nova-funcionalidade`)
3. Faz as alterações
4. Corre as verificações (`uv run ruff check . && uv run black --check .`)
5. Faz commit (`git commit -m 'Acrescenta nova funcionalidade'`)
6. Envia o ramo (`git push origin feature/nova-funcionalidade`)
7. Abre um Pull Request

O que há para fazer está no [Roadmap](docs/roadmap-pt.md).

---

## Licença

O código está sob a **licença MIT** ([LICENSE](LICENSE)) e o conteúdo educativo sob **CC BY-SA 4.0**: notebooks, wiki, documentação e as figuras geradas por `figures/` ([LICENSE-CONTENT.md](LICENSE-CONTENT.md)).

As gravações e imagens em `labs/media/` não estão todas abrangidas por ela: o material de outros autores mantém os seus próprios termos, indicados em [`labs/media/README-pt.md`](labs/media/README-pt.md).

## Agradecimentos

- Ao falecido **Paul Nicholson, G8LMD**, cuja gravação de três canais feita em Todmorden a 20 de fevereiro de 2012 e cujas explicações sobre radiogoniometria são a base do Lab06. Cedeu-as a este projeto em 2012.
- A **Poul-Henning Kamp**, cujas gravações da banda VLF e LF feitas em Slagelse, Dinamarca, durante os segundos intercalares de 31 de dezembro de 2005 e de 31 de dezembro de 2008 são usadas no Lab04 e, para o Loran-C, no Lab05. Cedeu-as a este projeto em 2026.
- A **Lionel Loudet**, cuja estação de monitorização SID A118 publica os seus dados sob CC BY-NC-SA 3.0.
- Aos autores das imagens históricas do Lab06, da Wikimedia Commons (indicados em cada legenda).
- À comunidade VLF de [vlf.it](http://www.vlf.it/), cujas páginas são citadas ao longo dos laboratórios.

---

## Contacto

- **Problemas e sugestões**: [GitHub Issues](https://github.com/ricgama/VLF-LAB/issues)

---

*VLF-LAB - Tornar o espetro de rádio invisível em algo que se vê, se ouve e se explora.*
