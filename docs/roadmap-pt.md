# Plano de Melhorias do VLF-LAB

Um guia visual à ciência e tecnologia da observação de VLF para professores e alunos
pré-universitários. Assenta em observações reais e na análise de sinal, com explicações ao
nível do pré-cálculo sempre que possível. A eletrónica dos recetores e amplificadores fica
em segundo plano.

A wiki converge para um **livro em PDF**. O inglês é a língua principal e o português a
secundária. Versão inglesa: [roadmap.md](roadmap.md).

Marcar cada caixa nos dois ficheiros. Estado das verificações automáticas:
`uv run python scripts/check.py --execute --online`.

## 0. Terreno seguro

- [x] Recuperar os dois notebooks do Lab05 (JSON inválido após uma execução de um agente)
- [x] Criar `scripts/check.py`
- [x] Comparar o Lab05 com o último commit e repor o que se perdeu (artigos da SPF e outras ligações)
- [x] Rever e fazer commit do trabalho pendente (Lab04, Lab05, `utils.py`, `wiki/`)
- [x] Reduzir as gravações grandes a excertos curtos
- [ ] Publicar as gravações originais noutro local (por exemplo Zenodo)
- [x] Registar origem, data, estação, recetor e licença de cada gravação
- [x] Deixar de seguir `vlf_lab.egg-info/` no git e ignorar a pasta
- [x] Acrescentar o ficheiro `LICENSE` anunciado no README

## 1. Notebooks que correm de ponta a ponta

- [x] Fazer funcionar `from utils import *` a partir das pastas dos notebooks
- [x] Corrigir os caminhos dos ficheiros (`media/...` para `../../media/...`)
- [x] Encontrar ou substituir os ficheiros `Avelinha-5-5-2017-I.wav` e `RJH6928082017_sample_I.wav` em falta em `media/time/`
- [x] Definir o kernel `python3` em todos os notebooks
- [x] Corrigir argumentos errados (`nomes`, `limits`) e chamadas a `Audio` sem `rate`
- [x] Substituir o áudio remoto que devolve HTTP 403 (exemplo do Titanic)
- [x] Corrigir as figuras ligadas pelo Lab04 (`assets/time-signals/...`)
- [x] Substituir a paleta `jet` do Lab05 por uma paleta do projeto
- [x] Igualar célula a célula as versões EN e PT dos Lab01, Lab02 e Lab03
- [x] Corrigir factos: as taxas de amostragem são 44100 e 192000 Hz; o Titanic afundou a 15 de abril de 1912

## 2. Qualidade didática de cada laboratório

As paletas de cores das figuras mantêm-se.

- [x] Definir um modelo de laboratório: pergunta, figura, gravação real, matemática, experimenta, para saber mais ([lab-template-pt.md](lab-template-pt.md))
- [x] Indicar no início os objetivos, os pré-requisitos e o tempo estimado
- [x] Uma ideia por célula de código; passar a preparação para `utils.py`
- [x] Remover as funções duplicadas no Lab02 e usar as de `utils.py`
- [x] Juntar num só local as coordenadas do observatório e dos emissores
- [x] Explicar a análise de Fourier como "multiplicar por um seno de teste e somar" antes de usar a FFT
- [x] Acrescentar controlos deslizantes: taxa de amostragem e aliasing, tamanho da janela nos espetrogramas
- [x] Acrescentar perguntas de "verifica o que aprendeste", com respostas
- [x] Dar um exemplo resolvido antes de cada exploração
- [x] Acrescentar texto alternativo às imagens
- [x] Lab01
- [x] Lab02
- [x] Lab03 (incluir um treinador de velocidade e tom de Morse)
- [x] Lab04: terminar DCF77, MSF e Beta, com extração da envolvente e testes dos descodificadores
- [x] Lab05: terminar o Alpha; mostrar no mapa as linhas de posição hiperbólicas

## 3. Wiki com fontes fiáveis

- [x] Remover ou substituir as citações inventadas (4 DOIs não existem, 2 apontam para obras sem relação)
- [x] Corrigir as ligações mortas
- [x] Remover as entradas `verified` que ninguém fez; passar essas páginas a `draft`
- [x] Remover as tabelas que descrevem funções ou ficheiros inexistentes
- [x] Confirmar na fonte cada número das páginas existentes
- [x] Mover as regras dos agentes de `.kilo/` para `wiki/AGENTS.md`

## 4. Estrutura da wiki (OKF) e conteúdo bilingue

- [ ] Remover o frontmatter dos `index.md` das subpastas e do `log.md` (regra do OKF)
- [ ] Criar as páginas portuguesas em falta (DCF77, MSF, índices)
- [ ] Rever cada tradução e registá-la com `check.py --stamp`
- [ ] Reorganizar em torno de perguntas de observação ("O que são estas riscas?", "Que horas diz este sinal?", "Porque muda o sinal ao pôr do sol?")
- [ ] Definir um modelo de página para um leitor pré-universitário
- [ ] Reduzir o hardware a uma página: como se obtém uma gravação

## 5. Livro em PDF

- [ ] Escolher a ferramenta com um protótipo de duas páginas (Pandoc ou Quarto), nas duas línguas
- [ ] Definir a ordem dos capítulos a partir dos ficheiros `index.md`
- [ ] Confirmar que equações, notas de rodapé, figuras SVG e ligações entre páginas sobrevivem
- [ ] Criar `scripts/build_book.py`, que produz um PDF por língua
- [ ] Acrescentar glossário e bibliografia

## 6. Automatização

- [ ] Correr os testes e o `check.py` no GitHub Actions quando não houver erros
- [ ] Acrescentar um hook de pre-commit com as verificações rápidas
- [ ] Testes unitários para distâncias, azimute, espetrogramas e descodificadores
- [ ] Usar apenas o Ruff (remover o Black e o respetivo teste)
- [ ] Atualizar o README e publicar uma versão portuguesa
- [ ] Configurar e testar o Binder

## 7. Para professores

- [ ] Notas para o professor e soluções de cada laboratório
- [ ] Grelha de avaliação simples
- [ ] Ideias de projetos para os alunos

## 8. Mais tarde, com a base consolidada

Ideias mantidas do levantamento anterior.

- [x] Lab06: radiogoniometria com antenas de quadro cruzadas (Watson-Watt), com a gravação de
      três canais de Todmorden de 20 de fevereiro de 2012, do falecido Paul Nicholson, G8LMD
- [ ] Lab07: erupções solares e perturbações ionosféricas súbitas, com os nossos registos
      SuperSID de janeiro a abril de 2012, o fluxo de raios X do GOES e os relatórios de
      eventos SID de [Lionel Loudet](https://sidstation.loudet.org/data-en.xhtml) (CC BY-NC-SA 3.0)
- [ ] Lab08: rádio natural (sferics, tweeks, whistlers)
- [ ] Versão que corre só no navegador (JupyterLite)
- [ ] Uso de arquivos públicos de dados (DIAS, Stanford SID, NOAA GOES)
- [ ] Lab02: diretividade da antena de quadro com as gravações E-O e N-S de 2 de fevereiro de 2011
- [x] Lab06: um só quadro rodado para quatro posições (Avelinha, 25 de fevereiro de 2011)
- [ ] Sintonia de um quadro com condensadores (13 de março de 2011)
- [ ] Gravações do SAQ Grimeton (2010, 2011, 2018, 2019) para uma atividade de Morse e história
- [ ] Gravação limpa de 60 kHz (Cujó, 27 de março de 2010) como exemplo de MSF sem ruído
- [x] Segundo intercalar de 31 de dezembro de 2005 nos sinais horários (DCF77, HBG, MSF), à
  semelhança dos textos de [Poul-Henning Kamp](https://phk.freebsd.dk/Leap/20051231_HBG/) e
  [PA3FWM](https://pa3fwm.nl/signals/leapsecond-2005/): secção 7 do Lab04, com dois minutos da
  gravação de Kamp em Slagelse, cedida por ele ao projeto
- [x] Segundo intercalar de 31 de dezembro de 2008, também gravado por Kamp em Slagelse (1 milhão
  de amostras por segundo): secção 7.4 do Lab04, com o minuto de 61 segundos inteiro, o HBG certo
  desta vez e o MSF atrasado no DUT1
- [x] Loran-C (LF, 100 kHz, desligado em 2015) na gravação de Kamp de 2005, como exemplo histórico de
  outro sistema hiperbólico: secção 5 do Lab05, com as cadeias de Lessay (6731) e de Sylt (7499)
- [ ] Analisar [klubnl.pl](https://klubnl.pl/wpr/en/) como possível fonte

## 9. Aplicação web (frontend)

Um site estático em `frontend/`, feito como o frontend do Wikion (Astro, sem backend, a wiki é
só lida). O áudio é processado no navegador: nenhum ficheiro sai do computador do utilizador.

- [ ] Fase 1, leitor da wiki: páginas EN/PT emparelhadas por `x-translation-of`, figuras,
      notas e fontes, pesquisa, indicação do estado (rascunho, verificado por quem)
- [ ] Fase 2, analisador de espetrogramas: abrir um ficheiro WAV (ler o cabeçalho, manter a
      sua frequência de amostragem, até 192 kHz), escolher janela, sobreposição, tamanho da
      FFT e gama de dB, cascata em movimento, selecionar uma caixa de tempo e frequência,
      ampliar, ouvir a seleção, exportá-la em WAV ou PNG
- [ ] Exportar as paletas dos labs (`colormap_vlf_standard`, `colormap_vlf_high_res`) para
      JSON, para que a aplicação e os notebooks usem as mesmas cores
- [ ] Fase 3, atividades: uma página por lab com a pergunta, a gravação e o analisador já
      configurado; mais tarde os próprios notebooks no navegador (JupyterLite)
- [ ] Fase 4, recetores online: lista de emissões VLF públicas, cada uma verificada por uma
      pessoa (operador, local, licença, amostragem, codec), com cascata em direto
- [ ] Gravar uma emissão em WAV no navegador (captura Web Audio), com hora e estação no nome
      do ficheiro; a gravação agendada precisa de um pequeno serviço local, a decidir depois
- [ ] Testes: contrato de dados com a wiki, e o analisador comparado com as figuras de
      `figures/` para o mesmo ficheiro

## Projetos relacionados

Vale a pena consultar para ter ideias. Estas notas vêm do levantamento anterior e não foram reverificadas.

- jansky (joebarbere): curso de radioastronomia com um capítulo de erupções simuladas em VLF
- Stanford SID e SuperSID: programa escolar de monitorização da ionosfera
- SIDpy (TCDSolar): processamento de dados SID
- vlfrx-tools: ferramentas para rádio natural e análise VLF

Ver também [vlf-lab-vision.md](vlf-lab-vision.md) e [vlf-resources.md](vlf-resources.md).
