# Decisões de chunking (Módulo 7)

Este arquivo vai para o Git junto com `rag/config.json`. Ele explica a configuração para quem vier depois (inclusive
você, daqui a três meses). Os números vêm de `python rag/buscar.py --todas` e mudam de um modelo para outro.

Modelo de embeddings: gemini-embedding-2 (768 dimensões)

## A base

- Documentos e formatos:
- O que muda de um formato para outro (listas, seções numeradas, tabelas):

## A comparação

| Estratégia | Chunks | Evidência no top 3 | Em 1º lugar | Contexto médio (caracteres) |
|---|---|---|---|---|
| tamanho (500, sobreposição 100) |  |  |  |  |
| secao (máximo 1.200) |  |  |  |  |
| variação: |  |  |  |  |

## A decisão

- Estratégia escolhida:
- Tamanho máximo e sobreposição:
- Por quê (o que vi nos trechos, e não só nos números):
- O que ela faz com as tabelas:
- Quando eu mudaria de ideia:

## Metadados de cada chunk

- Campos guardados: fonte, titulo, secao, tipo, vigente, atualizado_em.
- Para que servem:
