"""O mapa das frases: quais trechos ficam perto de cada pergunta (Green Belt, Módulo 7, Laboratório T).

Uso (na raiz do repositório):
    python rag/mapa.py                           as perguntas P1 a P3 contra os trechos T1 a T8
    python rag/mapa.py --frase "Tem aula gravada?"   a sua pergunta contra os mesmos trechos
    python rag/mapa.py --matriz                  a tabela inteira de similaridades

Antes de rodar, anote no registro qual trecho você acha que fica mais perto de cada pergunta.
Todos os textos vão numa chamada só (batchEmbedContents): menos requisições, menos risco de 429.
"""
import sys
import json
import textwrap
from pathlib import Path

from embeddings import gerar, como_consulta, como_documento, similaridade, MODELO, DIMENSOES

FRASES = Path(__file__).resolve().parent.parent / "testes" / "frases_mapa.json"


def num(x):
    return f"{x:.2f}".replace(".", ",")


def barra(x):
    return "█" * max(1, round(x * 20))


def mapa(perguntas, trechos, quantos=3):
    textos = [como_consulta(p) for p in perguntas.values()] + [como_documento(t) for t in trechos.values()]
    vetores = gerar(textos)
    vp = dict(zip(perguntas, vetores[:len(perguntas)]))
    vt = dict(zip(trechos, vetores[len(perguntas):]))
    print(f"Modelo: {MODELO} · {DIMENSOES} dimensões · {len(textos)} textos em 1 chamada\n")
    resultado = {}
    for pid, pergunta in perguntas.items():
        ranking = sorted(((similaridade(vp[pid], vt[tid]), tid) for tid in trechos), reverse=True)
        resultado[pid] = ranking
        print(textwrap.fill(pergunta, 62, initial_indent=f"{pid:<4}", subsequent_indent="    "))
        for s, tid in ranking[:quantos]:
            print(f"    {num(s)}  {barra(s):<20}  {tid}  {textwrap.shorten(trechos[tid], 32, placeholder=' ...')}")
        print()
    return resultado, vp, vt


def matriz(perguntas, trechos):
    textos = [como_consulta(p) for p in perguntas.values()] + [como_documento(t) for t in trechos.values()]
    vetores = gerar(textos)
    vp, vt = vetores[:len(perguntas)], vetores[len(perguntas):]
    print(f"Modelo: {MODELO} · {DIMENSOES} dimensões\n")
    print("      " + "".join(f"{t:>6}" for t in trechos))
    for pid, a in zip(perguntas, vp):
        print(f"{pid:<6}" + "".join(f"{num(similaridade(a, b)):>6}" for b in vt))


if __name__ == "__main__":
    dados = json.loads(FRASES.read_text(encoding="utf-8"))
    args = sys.argv[1:]
    if args[:1] == ["--frase"] and len(args) > 1:
        mapa({"P?": " ".join(args[1:])}, dados["trechos"], quantos=5)
    elif args[:1] == ["--matriz"]:
        matriz(dados["perguntas"], dados["trechos"])
    else:
        mapa(dados["perguntas"], dados["trechos"])
