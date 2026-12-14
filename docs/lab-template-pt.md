# Modelo dos labs

Todos os labs seguem a mesma ordem, para que professores e alunos saibam sempre onde estão. Os
notebooks de `labs/notebooks/en` e `labs/notebooks/pt` têm as mesmas células pela mesma ordem.

1. **Título e cabeçalho.** Uma célula de texto com:
   - **Pergunta:** a pergunta a que o lab responde, em palavras do dia a dia;
   - **Neste lab vais:** três ou quatro objetivos, cada um a começar por um verbo;
   - **Precisas de:** os labs anteriores e a matemática escolar usada;
   - **Tempo:** uma estimativa em minutos.
2. **Preparação.** Uma célula de código com os imports e `from utils import *`. As coordenadas
   vêm de `RECEIVING_SITES`, `TRANSMITTERS` e `ALPHA_STATIONS` em `labs/utils.py`.
3. **Secções**, cada uma com:
   - um texto curto que pergunta alguma coisa;
   - uma figura ou um som de uma gravação real em `labs/media/`;
   - a matemática, com pré-cálculo sempre que possível, resolvida uma vez com números;
   - **Experimenta:** um cursor ou uma pequena alteração ao código;
   - uma ideia por célula de código.
4. **Explorações.** Exercícios com gravações reais, depois de um exemplo resolvido do mesmo tipo.
5. **Verifica se percebeste.** Quatro ou cinco perguntas curtas; cada resposta fica escondida
   num bloco `<details>`.
6. **Ligações e referências.** Fontes que foram abertas, de preferência académicas ou de
   instituições nacionais.

Regras que se aplicam a tudo:

- As figuras mantêm as paletas de `colormap_vlf_standard()` e `colormap_vlf_high_res()`.
- As imagens têm um texto alternativo que as descreve.
- As figuras partilhadas com a wiki são geradas pelos scripts de `figures/` e ligadas a partir
  de `wiki/assets/`.
- O notebook em português escreve e desenha os seus rótulos em português.
