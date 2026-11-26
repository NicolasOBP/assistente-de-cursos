"""Indexa a pasta documentos/ (Green Belt, Módulo 7, Aula 2).

Uso (na raiz do repositório):
    python rag/indexar.py                         com a estratégia do rag/config.json
    python rag/indexar.py --estrategia tamanho    gera o índice da outra estratégia, para comparar
    python rag/indexar.py --estrategia tamanho --tamanho 200 --sobreposicao 40    testa outro tamanho

O índice é um arquivo JSON com os chunks, os metadados e um vetor por chunk (rag/indice-<estrategia>.json).
Fica fora do Git: é gerado a partir dos documentos e da configuração, e esses dois vão para o Git.
Trocou de modelo, de estratégia, de tamanho ou de documento: indexe de novo.
"""
import sys
import json
from datetime import datetime
from pathlib import Path

import embeddings
from chunking import ler_documento, cortar

RAIZ = Path(__file__).resolve().parent.parent
DOCUMENTOS = RAIZ / "documentos"
CONFIG = RAIZ / "rag" / "config.json"


def carregar_config():
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    if "--estrategia" in sys.argv:
        config["estrategia"] = sys.argv[sys.argv.index("--estrategia") + 1]
    for chave in ("tamanho", "sobreposicao", "tamanho_max"):
        if f"--{chave}" in sys.argv:
            config[chave] = int(sys.argv[sys.argv.index(f"--{chave}") + 1])
    if config["estrategia"] not in ("tamanho", "secao"):
        raise SystemExit(f"estratégia desconhecida: {config['estrategia']} (use tamanho ou secao)")
    return config


def caminho_indice(estrategia):
    return RAIZ / "rag" / f"indice-{estrategia}.json"


def montar_chunks(config, pasta=DOCUMENTOS):
    """Lê os documentos e corta cada um. Cada chunk leva os metadados do documento de onde veio."""
    chunks = []
    for arquivo in sorted(pasta.glob("*.md")):
        doc = ler_documento(arquivo)
        m = doc["metadados"]
        for i, c in enumerate(cortar(doc, config), 1):
            chunks.append({"id": f"{arquivo.stem}#{i}", "fonte": doc["fonte"], "titulo": m["titulo"],
                           "secao": c["secao"], "tipo": m.get("tipo", ""), "vigente": m.get("vigente", "sim"),
                           "atualizado_em": m.get("atualizado_em", ""), "texto": c["texto"]})
    return chunks


def indexar(config, pasta=DOCUMENTOS):
    """Monta os chunks e gera um embedding para cada um, no formato de documento (com o título)."""
    if config["modelo"] != embeddings.MODELO:
        print(f"Atenção: o config.json diz {config['modelo']}, mas o modelo em uso é {embeddings.MODELO}.")
    chunks = montar_chunks(config, pasta)
    vetores = embeddings.gerar([embeddings.como_documento(c["texto"], c["titulo"]) for c in chunks])
    for c, v in zip(chunks, vetores):
        c["vetor"] = [round(x, 6) for x in v]
    return {"modelo": embeddings.MODELO, "dimensoes": embeddings.DIMENSOES, "estrategia": config["estrategia"],
            "config": {k: config[k] for k in ("tamanho_max", "tamanho", "sobreposicao")},
            "criado_em": datetime.now().isoformat(timespec="seconds"), "chunks": chunks}


def milhar(n):
    return f"{n:,}".replace(",", ".")


def resumo(indice):
    print(f"Documentos: {len({c['fonte'] for c in indice['chunks']})} em documentos/")
    cfg = indice["config"]
    if indice["estrategia"] == "tamanho":
        print(f"Estratégia: tamanho ({milhar(cfg['tamanho'])} caracteres, sobreposição de {cfg['sobreposicao']})")
    else:
        print(f"Estratégia: secao (uma seção por chunk, no máximo {milhar(cfg['tamanho_max'])} caracteres)")
    print(f"\n  {'documento':<28} {'chunks':>6} {'tamanho médio':>14}")
    por_fonte = {}
    for c in indice["chunks"]:
        por_fonte.setdefault(c["fonte"], []).append(len(c["texto"]))
    for fonte, tamanhos in por_fonte.items():
        print(f"  {fonte:<28} {len(tamanhos):>6} {sum(tamanhos) // len(tamanhos):>14}")
    todos = [len(c["texto"]) for c in indice["chunks"]]
    print(f"  {'total':<28} {len(todos):>6} {sum(todos) // len(todos):>14}")
    chamadas = -(-len(todos) // embeddings.POR_CHAMADA)
    print(f"\nEmbeddings: {indice['modelo']} · {indice['dimensoes']} dimensões · "
          f"{len(todos)} textos em {chamadas} chamada{'s' if chamadas > 1 else ''}")


if __name__ == "__main__":
    config = carregar_config()
    try:
        indice = indexar(config)
    except embeddings.ErroEmbedding as e:
        raise SystemExit(f"Não deu para gerar os embeddings: {e}")
    destino = caminho_indice(config["estrategia"])
    destino.write_text(json.dumps(indice, ensure_ascii=False), encoding="utf-8")
    resumo(indice)
    print(f"Índice salvo em {destino.relative_to(RAIZ)} ({destino.stat().st_size // 1024} KB, fora do Git)")
