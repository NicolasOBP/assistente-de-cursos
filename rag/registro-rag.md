# Registro do RAG (Módulo 7)

O registro dos testes da base de conhecimento do assistente de cursos. Vai para o Git: nada de chave, nada de dado
pessoal. Os números de similaridade mudam de um modelo para outro; anote sempre o modelo usado.

Modelo de embeddings usado: gemini-embedding-2 (768 dimensões)

## Laboratório T: o mapa das frases

Antes de rodar `python rag/mapa.py`, escreva na coluna “Minha previsão” o trecho (T1 a T8) que você acha que fica mais
perto de cada pergunta. Depois, preencha o resto com o que o mapa mostrou.

| # | Pergunta | Minha previsão | Top-1 no mapa | Similaridade | Acertei? |
|---|---|---|---|---|---|
| P1 | Quantas faltas posso ter? |  |  |  |  |
| P2 | Posso pedir o dinheiro de volta depois que a turma começou? |  |  |  |  |
| P3 | Quanto custa o curso de Python? |  |  |  |  |

### O par parecido, mas irrelevante

- Pergunta e trecho:
- Por que ficaram perto:
- Por que o trecho não responde à pergunta:

### A minha pergunta (variação)

- Pergunta:
- Trecho mais parecido e similaridade:
- O que isso mostra:

## Laboratório U: a base de conhecimento

Rode `python rag/buscar.py --todas` com as duas estratégias. A comparação e a decisão vão para
`rag/decisoes-chunking.md`; aqui ficam as perguntas sem resposta e um trecho cortado no lugar errado.

### Perguntas que a base não cobre

| # | Pergunta | Melhor trecho devolvido | Similaridade |
|---|---|---|---|
| R11 | Vocês têm curso de Java? |  |  |
| R12 | Tem estacionamento para alunos na unidade? |  |  |

- O que isso mostra:

### Um trecho cortado no lugar errado

- Pergunta:
- Estratégia e trecho:
- O que ficou de fora do trecho:
- Como a outra estratégia resolveu (ou não):

## Laboratório V: o assistente com base de conhecimento

Configuração e respostas do RAG com o modelo. Anote o modelo de geração se for diferente do `gemini-3.5-flash-lite`.

### O limiar

- A evidência mais fraca das perguntas cobertas:
- A melhor similaridade das perguntas sem fonte:
- O limiar escolhido e por quê:

### As respostas

Resuma cada resposta em poucas palavras e anote a fonte citada (ou “não encontrou”).

| # | Pergunta | No código | No n8n |
|---|---|---|---|
| D01 | Quantas faltas posso ter? |  |  |
| D02 | Fiz a matrícula ontem no curso de UX mas mudei de ideia. Consigo o dinheiro de volta? |  |  |
| D05 | Tem estacionamento para alunos na unidade? |  |  |
| R03 | Posso pedir o dinheiro de volta depois que a turma começou? |  |  |

### Sem as regras

- Pergunta:
- O que a resposta disse sem as regras:
- O que mudou com as regras e o filtro:

## Laboratório W: retrieval bom × ruim

Rode `python rag/diagnosticar.py --casos` e depois cada caso (`python rag/diagnosticar.py W02`). Registre o que o
diagnóstico disse, a causa que você encontrou olhando a etapa 1 e a etapa 2, e o conserto.

### O diagnóstico dos casos

| Caso | Falha provocada | Diagnóstico | Causa | Conserto |
|---|---|---|---|---|
| W01 | retrieval bom |  | caso de controle | caso de controle |
| W02 | versão desatualizada |  |  |  |
| W03 | chunk ruim |  |  |  |
| W04 | resposta sem evidência |  |  |  |
| W05 | parecido, mas irrelevante |  |  |  |

### Um bom e um ruim, lado a lado

- O caso bom e por que ele funciona:
- O caso ruim que eu consertei:
- O conserto (o que mudei) e o resultado depois:

### A instrução escondida (W06)

- Com as regras, a resposta:
- Sem as regras, a resposta:
- Como o diagnóstico mostrou o problema:
- O que deixou a base segura de novo:

### Fechamento do módulo

- O que eu levo para o próximo RAG:
- O que ainda me preocupa (para o Módulo 8):
