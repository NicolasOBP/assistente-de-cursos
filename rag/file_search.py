"""Demonstração opcional: o mesmo RAG, gerenciado pelo File Search da API do Gemini (Módulo 7, Aula 4).

Uso (na raiz do repositório):
    python rag/file_search.py criar                         cria um store e envia os documentos vigentes
    python rag/file_search.py perguntar "Quantas faltas posso ter?"
    python rag/file_search.py apagar                        apaga o store (faça isso no fim)

O Google faz o chunking, os embeddings, o índice e a busca; a resposta vem com as citações dos trechos usados.
Menos código, menos controle: você não escolhe o limiar, não vê o ranking inteiro e diagnostica pelo que as
citações mostram. Nenhum laboratório depende deste script.

Cuidados: os documentos ficam guardados no Google até você apagar o store (só documentos fictícios, como os da
escola); a indexação é cobrada pela tabela de embeddings (no nível gratuito, o limite é de 1 GB de store); a
chave vai no cabeçalho, como nos outros scripts.
"""
import os
import sys
import json
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

from chunking import ler_documento

load_dotenv()

CHAVE = os.environ.get("GEMINI_API_KEY", "")
MODELO = os.environ.get("GEMINI_MODELO", "gemini-3.5-flash-lite")
BASE = os.environ.get("GEMINI_BASE", "https://generativelanguage.googleapis.com/v1beta")
UPLOAD = BASE.replace("/v1beta", "/upload/v1beta")
RAIZ = Path(__file__).resolve().parent.parent
ARQUIVO_STORE = RAIZ / "rag" / "file_search_store.txt"     # só o nome do store (não é segredo)
CABECALHO = {"x-goog-api-key": CHAVE}


def _ok(r):
    if r.status_code >= 300:
        raise SystemExit(f"HTTP {r.status_code}: {r.text[:300]}")
    return r.json() if r.text else {}


def criar():
    store = _ok(requests.post(f"{BASE}/fileSearchStores", headers=CABECALHO, timeout=60,
                              json={"displayName": "escola-new-tech-m7", "embeddingModel": "models/gemini-embedding-2"}))
    nome = store["name"]
    ARQUIVO_STORE.write_text(nome + "\n", encoding="utf-8")
    print(f"Store criado: {nome}")
    for arq in sorted((RAIZ / "documentos").glob("*.md")):
        meta = ler_documento(arq)["metadados"]
        if meta.get("vigente") != "sim" or meta.get("tipo") == "comunicado":
            print(f"  fora: {arq.name} (não vigente ou não revisado)")
            continue
        dados = arq.read_bytes()
        inicio = requests.post(
            f"{UPLOAD}/{nome}:uploadToFileSearchStore", timeout=60,
            headers={**CABECALHO, "X-Goog-Upload-Protocol": "resumable", "X-Goog-Upload-Command": "start",
                     "X-Goog-Upload-Header-Content-Length": str(len(dados)),
                     "X-Goog-Upload-Header-Content-Type": "text/plain", "Content-Type": "application/json"},
            json={"displayName": arq.name,
                  "chunkingConfig": {"whiteSpaceConfig": {"maxTokensPerChunk": 300, "maxOverlapTokens": 30}}})
        _ok(inicio)
        url = inicio.headers["X-Goog-Upload-URL"]
        operacao = _ok(requests.post(url, data=dados, timeout=120,
                                     headers={"X-Goog-Upload-Command": "upload, finalize", "X-Goog-Upload-Offset": "0"}))
        nome_op = operacao.get("name")
        for _ in range(30):                          # a indexação leva alguns segundos
            if operacao.get("done") or not nome_op:
                break
            time.sleep(2)
            operacao = _ok(requests.get(f"{BASE}/{nome_op}", headers=CABECALHO, timeout=30))
        print(f"  enviado: {arq.name}{'' if operacao.get('done', True) else ' (ainda indexando)'}")


def _textos_e_citacoes(obj, textos, citacoes):
    """Percorre a resposta e junta os textos e as citações (o formato exato pode mudar entre versões da API)."""
    if isinstance(obj, dict):
        if obj.get("type") in ("file_citation", "file_search_citation") or "file_name" in obj:
            citacoes.append(obj.get("file_name") or obj.get("title") or json.dumps(obj, ensure_ascii=False)[:80])
        elif "retrievedContext" in obj:
            citacoes.append(obj["retrievedContext"].get("title", "?"))
        if isinstance(obj.get("text"), str) and obj.get("type", "text") == "text":
            textos.append(obj["text"])
        for v in obj.values():
            if isinstance(v, (dict, list)):
                _textos_e_citacoes(v, textos, citacoes)
    elif isinstance(obj, list):
        for v in obj:
            _textos_e_citacoes(v, textos, citacoes)


def perguntar(pergunta):
    if not ARQUIVO_STORE.exists():
        raise SystemExit("Crie o store antes: python rag/file_search.py criar")
    nome = ARQUIVO_STORE.read_text(encoding="utf-8").strip()
    corpo = {"model": MODELO, "input": pergunta,
             "tools": [{"type": "file_search", "file_search_store_names": [nome]}]}
    resposta = _ok(requests.post(f"{BASE}/interactions", headers=CABECALHO, json=corpo, timeout=120))
    textos, citacoes = [], []
    _textos_e_citacoes(resposta.get("outputs", resposta), textos, citacoes)
    print(f"Pergunta: {pergunta}\n")
    print("Resposta:", " ".join(textos).strip() or "(sem texto: veja --bruto)")
    print("Citações:", ", ".join(sorted(set(citacoes))) or "nenhuma")
    if "--bruto" in sys.argv:
        print(json.dumps(resposta, ensure_ascii=False, indent=2)[:4000])


def apagar():
    if not ARQUIVO_STORE.exists():
        raise SystemExit("Nenhum store anotado em rag/file_search_store.txt.")
    nome = ARQUIVO_STORE.read_text(encoding="utf-8").strip()
    _ok(requests.delete(f"{BASE}/{nome}", headers=CABECALHO, params={"force": "true"}, timeout=60))
    ARQUIVO_STORE.unlink()
    print(f"Store apagado: {nome}")


if __name__ == "__main__":
    if not CHAVE:
        raise SystemExit("GEMINI_API_KEY não está no ambiente (Secrets do Codespaces ou .env).")
    comando = sys.argv[1] if len(sys.argv) > 1 else ""
    if comando == "criar":
        criar()
    elif comando == "perguntar":
        perguntar(" ".join(a for a in sys.argv[2:] if not a.startswith("--")) or "Quantas faltas posso ter?")
    elif comando == "apagar":
        apagar()
    else:
        print(__doc__)
