"""Checagens dos laboratórios do Módulo 7 (Green Belt).

Uso (na raiz do repositório):
    python verificar_rag.py T              Aula 1: embeddings, similaridade e registro do mapa das frases
    python verificar_rag.py T --ao-vivo    também gera embeddings de verdade com o Gemini e confere o mapa
    python verificar_rag.py U              Aula 2: documentos, chunking, índice, configuração e decisões
    python verificar_rag.py U --ao-vivo    também indexa com o Gemini e roda as perguntas de teste
    python verificar_rag.py V              Aula 3: filtros, contexto com fonte, buscar_documentos e n8n
    python verificar_rag.py V --ao-vivo    também responde a duas perguntas com o Gemini
    python verificar_rag.py W              Aula 4: diagnóstico, injeção desligada e registro final
    python verificar_rag.py W --ao-vivo    também diagnostica o caso W01 com o Gemini

As checagens sem --ao-vivo usam uma API de mentira: não gastam cota nem precisam de rede.
Nenhuma checagem mostra o valor de chaves.
"""
import re
import sys
import json
import importlib
import subprocess
import textwrap
import unicodedata
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ / "rag"))

ok_total, falhas = 0, 0


def check(condicao, texto, dica=""):
    global ok_total, falhas
    if condicao:
        ok_total += 1
        print(f"  [ok]    {texto}")
    else:
        falhas += 1
        print(f"  [falha] {texto}" + (f"\n          → {dica}" if dica else ""))
    return condicao


def aviso(texto):
    print(f"  [aviso] {texto}")


def titulo(t):
    print(f"\n{t}")


def sem_chaves(pastas):
    padrao = re.compile(r"AIza[0-9A-Za-z_\-]{20,}|GEMINI_API_KEY\s*=\s*['\"]?[A-Za-z0-9_\-]{20,}")
    achados = []
    for pasta in pastas:
        base = RAIZ / pasta
        if not base.exists():
            continue
        for arq in base.rglob("*"):
            if arq.is_file() and arq.suffix in {".py", ".md", ".json", ".txt", ".ipynb"}:
                if padrao.search(arq.read_text(encoding="utf-8", errors="ignore")):
                    achados.append(str(arq.relative_to(RAIZ)))
    return achados


def no_git(*caminhos):
    saida = subprocess.run(["git", "ls-files"], cwd=RAIZ, capture_output=True, text=True).stdout
    return all(c in saida for c in caminhos)


def secao(texto, titulo_secao):
    partes = texto.split(titulo_secao, 1)
    return partes[1].split("\n## ")[0].split("\n### ")[0] if len(partes) > 1 else ""


def itens_preenchidos(trecho):
    respostas = [l.split(":", 1)[1].strip() for l in trecho.splitlines() if l.startswith("- ") and ":" in l]
    return respostas


# ---------------------------------------------------------------- uma API de mentira
class Resposta:
    def __init__(self, status, dados):
        self.status_code, self._dados, self.text = status, dados, json.dumps(dados)

    def json(self):
        return self._dados


class ApiDeMentira:
    """Imita o batchEmbedContents: devolve vetores simples e anota cada chamada. roteiro: status por chamada."""
    def __init__(self, roteiro=None):
        self.chamadas, self.roteiro = [], list(roteiro or [])

    def __call__(self, url, headers=None, json=None, timeout=None, **_):
        self.chamadas.append({"url": url, "headers": headers or {}, "corpo": json})
        status = self.roteiro.pop(0) if self.roteiro else 200
        if status != 200:
            return Resposta(status, {"error": {"code": status, "message": "erro de teste"}})
        pedidos = json["requests"]
        return Resposta(200, {"embeddings": [{"values": [float(len(p["content"]["parts"][0]["text"])), 1.0, 0.0]}
                                             for p in pedidos]})


# ---------------------------------------------------------------- Laboratório T
def lab_t(ao_vivo):
    titulo("Arquivos")
    arquivos = ["rag/embeddings.py", "rag/mapa.py", "rag/registro-rag.md", "testes/frases_mapa.json"]
    faltando = [a for a in arquivos if not (RAIZ / a).exists()]
    check(not faltando, "arquivos da Aula 1 no lugar", f"faltam: {', '.join(faltando)}")
    if faltando:
        return
    try:
        emb = importlib.import_module("embeddings")
    except Exception as e:
        check(False, "rag/embeddings.py carrega sem erro", f"{type(e).__name__}: {e}")
        return
    check(True, "rag/embeddings.py carrega sem erro")

    titulo("Formatos e similaridade")
    check(emb.como_consulta("x") == "task: search result | query: x", "formato de consulta do gemini-embedding-2")
    check(emb.como_documento("y") == "title: none | text: y", "formato de documento do gemini-embedding-2")
    try:
        s = emb.similaridade
        casos = [(s([1, 2, 3], [1, 2, 3]), 1.0, "o mesmo vetor dá 1"),
                 (s([1, 2, 3], [2, 4, 6]), 1.0, "não depende do tamanho, só da direção"),
                 (s([1, 0], [0, 1]), 0.0, "vetores perpendiculares dão 0"),
                 (s([1, 0], [-1, 0]), -1.0, "vetores opostos dão -1")]
        for valor, esperado, texto in casos:
            check(valor is not None and abs(float(valor) - esperado) < 1e-6, f"similaridade: {texto}",
                  f"deu {valor}: complete similaridade() (TODO)")
    except Exception as e:
        check(False, "similaridade() roda", f"{type(e).__name__}: {e}")

    titulo("Chamada à API (com uma API de mentira)")
    original_post, original_sleep, original_chave = emb.requests.post, emb.time.sleep, emb.CHAVE
    try:
        emb.time.sleep = lambda *_: None
        emb.CHAVE = "chave-de-teste"
        api = ApiDeMentira()
        emb.requests.post = api
        vetores = emb.gerar([f"texto {i}" for i in range(250)])
        c0 = api.chamadas[0]
        check(c0["url"].endswith(f"models/{emb.MODELO}:batchEmbedContents"), "usa o batchEmbedContents (lote)")
        check("chave-de-teste" in c0["headers"].get("x-goog-api-key", "") and "chave-de-teste" not in c0["url"],
              "chave no cabeçalho, nunca na URL")
        dims = {p.get("outputDimensionality") for p in c0["corpo"]["requests"]}
        check(dims == {768}, "pede 768 dimensões")
        check(len(api.chamadas) == 3 and len(vetores) == 250, "250 textos: 3 chamadas de até 100, 250 vetores")
        check([v[0] for v in vetores[:2]] == [7.0, 7.0] and vetores[-1][0] == 9.0, "os vetores voltam na ordem dos textos")
        api = ApiDeMentira([429, 200])
        emb.requests.post = api
        emb.gerar(["a"])
        check(len(api.chamadas) == 2, "429: tenta mais uma vez")
        api = ApiDeMentira([400])
        emb.requests.post = api
        try:
            emb.gerar(["a"])
            check(False, "400: erro terminal, sem nova tentativa")
        except emb.ErroEmbedding as e:
            check(not e.retentavel and len(api.chamadas) == 1, "400: erro terminal, sem nova tentativa")
    finally:
        emb.requests.post, emb.time.sleep, emb.CHAVE = original_post, original_sleep, original_chave

    titulo("Registro e segurança")
    reg = (RAIZ / "rag" / "registro-rag.md").read_text(encoding="utf-8")
    linhas = {m.group(1): [c.strip() for c in l.strip().strip("|").split("|")]
              for l in reg.splitlines() for m in [re.match(r"\|\s*(P\d)\s*\|", l)] if m}
    faltam = [p for p in ("P1", "P2", "P3") if p not in linhas or len(linhas[p]) < 6 or not all(linhas[p][2:6])]
    check(not faltam, "previsões e resultados de P1 a P3", f"preencha: {', '.join(faltam)}")
    par = itens_preenchidos(secao(reg, "### O par parecido, mas irrelevante"))
    check(len(par) >= 3 and all(par[:3]), "o par parecido, mas irrelevante, explicado")
    minha = itens_preenchidos(secao(reg, "### A minha pergunta (variação)"))
    check(len(minha) >= 3 and all(minha[:3]), "a variação com a sua pergunta registrada")
    achados = sem_chaves(["rag", "testes"])
    check(not achados, "nenhuma chave nos arquivos", f"tire a chave de: {', '.join(achados)} (vazou, trocou)")
    check(no_git("rag/embeddings.py", "rag/registro-rag.md"), "Aula 1 no Git (commit feito)",
          "git add rag testes verificar_rag.py && git commit")

    if ao_vivo:
        titulo("Ao vivo: embeddings de verdade")
        try:
            frases = json.loads((RAIZ / "testes" / "frases_mapa.json").read_text(encoding="utf-8"))
            p1 = emb.gerar([emb.como_consulta(frases["perguntas"]["P1"])])[0]
            trechos = emb.gerar([emb.como_documento(t) for t in frases["trechos"].values()])
            check(len(p1) == emb.DIMENSOES, f"{emb.MODELO} devolveu {len(p1)} números")
            ranking = sorted(((emb.similaridade(p1, v), tid) for tid, v in zip(frases["trechos"], trechos)), reverse=True)
            topo = ", ".join(f"{t} {s:.2f}".replace(".", ",") for s, t in ranking[:3])
            print(f"  [{'ok' if ranking[0][1] == 'T2' else 'aviso'}]    P1, os três mais perto: {topo}")
        except emb.ErroEmbedding as e:
            aviso(f"não deu para falar com a API: {e}")


# ---------------------------------------------------------------- Laboratório U
def vetor_de_mentira(texto, dims=64):
    """Um vetor simples, sem rede: cada palavra soma 1 numa posição. Só para testar o caminho dos dados."""
    v = [0.0] * dims
    for palavra in re.findall(r"\w+", texto.lower()):
        v[sum(map(ord, palavra)) % dims] += 1.0
    return v


def lab_u(ao_vivo):
    titulo("Arquivos e documentos")
    arquivos = ["rag/chunking.py", "rag/indexar.py", "rag/buscar.py", "rag/config.json", "rag/decisoes-chunking.md",
                "testes/perguntas_rag.json"]
    faltando = [a for a in arquivos if not (RAIZ / a).exists()]
    check(not faltando, "arquivos da Aula 2 no lugar", f"faltam: {', '.join(faltando)}")
    if faltando:
        return
    try:
        emb = importlib.import_module("embeddings")
        chk = importlib.import_module("chunking")
        idx = importlib.import_module("indexar")
        bus = importlib.import_module("buscar")
    except Exception as e:
        check(False, "rag/chunking.py, indexar.py e buscar.py carregam sem erro", f"{type(e).__name__}: {e}")
        return
    docs = sorted((RAIZ / "documentos").glob("*.md"))
    lidos = {d.name: chk.ler_documento(d) for d in docs}
    incompletos = [n for n, d in lidos.items()
                   if not {"titulo", "tipo", "vigente", "atualizado_em"} <= set(d["metadados"])]
    check(len(docs) >= 9 and not incompletos, f"{len(docs)} documentos, todos com o cabeçalho de metadados",
          f"sem cabeçalho completo: {', '.join(incompletos) or 'faltam documentos (são 9)'}")
    antigos = sorted(n for n, d in lidos.items() if d["metadados"].get("vigente") != "sim")
    check(antigos == ["politica-reembolso-2025.md"], "só a política de 2025 marcada como não vigente",
          f"não vigentes: {', '.join(antigos) or 'nenhum'}")
    reg = lidos.get("regulamento-academico.md")
    check(reg is not None and not reg["texto"].startswith("---") and "atualizado_em" not in reg["texto"],
          "ler_documento(): o cabeçalho vira metadados e não entra no texto")

    titulo("Chunking")
    texto = reg["texto"] if reg else ""
    try:
        pedacos = chk.por_tamanho(texto, 300, 60)
        check(pedacos and max(map(len, pedacos)) <= 300, "por tamanho: nenhum pedaço passa do tamanho")
        check(all(a[-15:].split()[-1] in b for a, b in zip(pedacos, pedacos[1:])),
              "por tamanho: pedaços seguidos se sobrepõem")
        palavras = set(texto.split())
        check(all(set(p.split()) <= palavras for p in pedacos), "por tamanho: não corta palavra no meio")
        check(set(" ".join(pedacos).split()) == palavras, "por tamanho: nada do texto fica de fora")
    except Exception as e:
        check(False, "por_tamanho() roda", f"{type(e).__name__}: {e}")
    try:
        secoes = chk.por_secao(texto, "Regulamento Acadêmico", 1200, 100)
        check(len(secoes) == 7, f"por seção: {len(secoes)} chunks no regulamento (introdução e 6 seções)",
              "esperava 7: confira se cada título ## começa um chunk novo")
        freq = next((c for c in secoes if c["secao"].startswith("2.")), {"texto": ""})
        check(freq["texto"].startswith("Regulamento Acadêmico > 2. Frequência\n"),
              "por seção: cada chunk começa pelo caminho de títulos",
              f"começou com “{freq['texto'][:40]}”: complete _montar() (TODO)")
        ementa = lidos["ementa-nt303.md"]
        tabela = [c for c in chk.por_secao(ementa["texto"], ementa["metadados"]["titulo"], 1200, 100)
                  if "| 8 |" in c["texto"]]
        check(len(tabela) == 1 and "| Módulo | Tema | Carga |" in tabela[0]["texto"],
              "por seção: a tabela de módulos fica inteira num chunk, com o cabeçalho")
        longa = "# Doc\n\n## Seção longa\n\n" + " ".join(f"palavra{i}" for i in range(400))
        partes = chk.por_secao(longa, "Doc", 1200, 100)
        check(len(partes) > 1 and all(p["texto"].startswith("Doc > Seção longa\n") for p in partes),
              "por seção: seção maior que o máximo é dividida, e cada parte leva o caminho")
    except Exception as e:
        check(False, "por_secao() roda", f"{type(e).__name__}: {e}")

    titulo("Índice e busca (com embeddings de mentira)")
    original = emb.gerar
    enviados = []
    try:
        emb.gerar = lambda textos: (enviados.extend(textos), [vetor_de_mentira(t) for t in textos])[1]
        config = json.loads((RAIZ / "rag" / "config.json").read_text(encoding="utf-8"))
        indice = idx.indexar(dict(config, estrategia="secao"))
        chunks = indice["chunks"]
        check(len(enviados) == len(chunks) and all(c.get("vetor") for c in chunks), "um vetor para cada chunk")
        check(any(t.startswith("title: Regulamento Acadêmico | text: ") for t in enviados),
              "cada chunk vai no formato de documento, com o título")
        campos = {"fonte", "secao", "tipo", "vigente", "atualizado_em", "texto", "vetor"}
        check(all(campos <= set(c) for c in chunks), "cada chunk leva fonte, seção, vigência e data")
        check(indice["modelo"] == emb.MODELO and indice["dimensoes"] == emb.DIMENSOES, "o índice anota modelo e dimensões")
        alvo = next(c for c in chunks if c["secao"].startswith("4."))
        indice["matriz"] = __import__("numpy").array([c["vetor"] for c in chunks], dtype=float)
        topo = bus.buscar(alvo["vetor"], indice, 3)
        check(topo[0][1] is alvo and len(topo) == 3, "buscar(): o chunk mais parecido vem primeiro, k resultados")
        caminho = idx.caminho_indice("verificacao")
        caminho.write_text(json.dumps(dict(indice, matriz=None, modelo="outro-modelo")), encoding="utf-8")
        try:
            bus.carregar_indice("verificacao")
            check(False, "recusa um índice gerado com outro modelo")
        except SystemExit:
            check(True, "recusa um índice gerado com outro modelo")
        finally:
            caminho.unlink(missing_ok=True)
    except Exception as e:
        check(False, "indexar e buscar rodam", f"{type(e).__name__}: {e}")
    finally:
        emb.gerar = original

    titulo("Configuração e decisões")
    cfg = json.loads((RAIZ / "rag" / "config.json").read_text(encoding="utf-8"))
    coerente = (cfg.get("estrategia") in ("tamanho", "secao") and cfg.get("modelo") == emb.MODELO
                and cfg.get("dimensoes") == emb.DIMENSOES and 0 <= cfg.get("sobreposicao", -1) < cfg.get("tamanho", 0)
                and 1 <= cfg.get("top_k", 0) <= 10 and cfg.get("tamanho_max", 0) > 0)
    check(coerente, "rag/config.json coerente (estratégia, modelo, tamanhos, top_k)")
    dec = (RAIZ / "rag" / "decisoes-chunking.md").read_text(encoding="utf-8")
    linhas = [[c.strip() for c in l.strip().strip("|").split("|")] for l in dec.splitlines()
              if re.match(r"\|\s*(tamanho|secao)\b", l)]
    check(len(linhas) >= 2 and all(all(c for c in l[1:5]) for l in linhas[:2]),
          "comparação das duas estratégias preenchida")
    decisao = itens_preenchidos(secao(dec, "## A decisão"))
    escolhida = unicodedata.normalize("NFD", decisao[0].lower()) if decisao else ""
    escolhida = "".join(c for c in escolhida if unicodedata.category(c) != "Mn")
    check(len(decisao) >= 5 and all(decisao[:5]), "decisão de chunking explicada")
    check(bool(escolhida) and cfg.get("estrategia", "?") in escolhida, "a estratégia do config.json é a da decisão",
          f"a decisão diz “{decisao[0]}” e o config.json diz “{cfg.get('estrategia')}”" if escolhida
          else "preencha a estratégia escolhida em rag/decisoes-chunking.md")
    meta = itens_preenchidos(secao(dec, "## Metadados de cada chunk"))
    check(len(meta) >= 2 and all(meta[:2]), "para que servem os metadados")

    titulo("Registro e segurança")
    reg_md = (RAIZ / "rag" / "registro-rag.md").read_text(encoding="utf-8")
    nao = [[c.strip() for c in l.strip().strip("|").split("|")] for l in reg_md.splitlines()
           if re.match(r"\|\s*R1[12]\s*\|", l)]
    check(len(nao) == 2 and all(len(l) >= 4 and l[2] and l[3] for l in nao), "perguntas não cobertas registradas")
    cortado = itens_preenchidos(secao(reg_md, "### Um trecho cortado no lugar errado"))
    check(len(cortado) >= 4 and all(cortado[:4]), "um trecho cortado no lugar errado, explicado")
    ignorados = subprocess.run(["git", "check-ignore", "-q", "rag/indice-secao.json"], cwd=RAIZ).returncode == 0
    saida_git = subprocess.run(["git", "ls-files", "rag"], cwd=RAIZ, capture_output=True, text=True).stdout
    check(ignorados and "indice-" not in saida_git, "o índice fica fora do Git",
          'echo "rag/indice-*.json" >> .gitignore (e git rm --cached, se já tiver entrado)')
    achados = sem_chaves(["rag", "testes", "documentos"])
    check(not achados, "nenhuma chave nos arquivos", f"tire a chave de: {', '.join(achados)} (vazou, trocou)")
    check(no_git("rag/config.json", "rag/decisoes-chunking.md", "documentos/regulamento-academico.md"),
          "Aula 2 no Git (configuração, decisões e documentos)",
          "git add documentos rag testes verificar_rag.py .gitignore && git commit")

    if ao_vivo:
        titulo("Ao vivo: indexar com o Gemini e rodar as perguntas")
        try:
            indice = idx.indexar(cfg)
            indice["matriz"] = __import__("numpy").array([c["vetor"] for c in indice["chunks"]], dtype=float)
            perguntas = json.loads((RAIZ / "testes" / "perguntas_rag.json").read_text(encoding="utf-8"))["perguntas"]
            vetores = emb.gerar([emb.como_consulta(p["pergunta"]) for p in perguntas])
            cobertas = [(p, v) for p, v in zip(perguntas, vetores) if p["fontes"]]
            acertos = sum(any(bus.tem_evidencia(c, p) for _, c in bus.buscar(v, indice, cfg["top_k"]))
                          for p, v in cobertas)
            print(f"  [{'ok' if acertos >= len(cobertas) - 2 else 'aviso'}]    {cfg['estrategia']}, {len(indice['chunks'])} "
                  f"chunks: evidência entre os {cfg['top_k']} primeiros em {acertos} de {len(cobertas)} perguntas")
        except emb.ErroEmbedding as e:
            aviso(f"não deu para falar com a API: {e}")


# ---------------------------------------------------------------- Laboratório V
def _chunk(fonte, vigente="sim", secao="1. Teste", texto="texto"):
    return {"id": fonte, "fonte": fonte, "titulo": "Teste", "secao": secao, "tipo": "faq", "vigente": vigente,
            "atualizado_em": "2026-01-01", "texto": texto}


def lab_v(ao_vivo):
    titulo("Arquivos")
    arquivos = ["rag/responder.py", "rag/instrucoes-rag.md", "agente/ferramenta_documentos.py",
                "agente/testar_documentos.py", "testes/perguntas_agente_rag.json"]
    faltando = [a for a in arquivos if not (RAIZ / a).exists()]
    check(not faltando, "arquivos da Aula 3 no lugar", f"faltam: {', '.join(faltando)}")
    if faltando:
        return
    sys.path.insert(0, str(RAIZ / "agente"))
    try:
        emb = importlib.import_module("embeddings")
        bus = importlib.import_module("buscar")
        resp = importlib.import_module("responder")
    except Exception as e:
        check(False, "rag/buscar.py e rag/responder.py carregam sem erro", f"{type(e).__name__}: {e}")
        return
    np = __import__("numpy")

    titulo("Filtros da busca")
    a, b, c = _chunk("a.md"), _chunk("b.md", vigente="não"), _chunk("c.md")
    lista = [(0.9, a), (0.8, b), (0.5, c)]
    try:
        r1 = bus.filtrar(list(lista), None, True)
        check([x[1]["fonte"] for x in r1] == ["a.md", "c.md"], "só vigentes: o não vigente sai",
              "complete filtrar() (TODO): c.get(\"vigente\") == \"sim\"")
        r2 = bus.filtrar(list(lista), 0.6, False)
        check([x[1]["fonte"] for x in r2] == ["a.md", "b.md"], "limiar: o que fica abaixo sai",
              "complete filtrar() (TODO): s >= limiar")
        check(bus.filtrar(list(lista), None, False) == lista, "sem filtros, nada muda (e a ordem é a mesma)")
        indice = {"chunks": [a, b, c], "matriz": np.array([[1.0, 0.0], [0.99, 0.1], [0.6, 0.8]])}
        top = bus.buscar([1.0, 0.0], indice, 2, None, True)
        check([x[1]["fonte"] for x in top] == ["a.md", "c.md"], "filtra antes de cortar o top-k (o próximo entra no lugar)")
    except Exception as e:
        check(False, "filtrar() e buscar() rodam", f"{type(e).__name__}: {e}")

    titulo("Contexto e resposta")
    try:
        ctx = resp.montar_contexto([(0.9, _chunk("faq-x.md", secao="2. Frequência", texto="frequência de 75%"))])
        check(ctx.strip().startswith("<contexto>") and ctx.strip().endswith("</contexto>"), "o contexto vem entre <contexto> e </contexto>",
              "complete montar_contexto() (TODO)")
        check('fonte="faq-x.md"' in ctx and 'secao="2. Frequência"' in ctx and "frequência de 75%" in ctx
              and "</documento>" in ctx, "cada trecho vai num <documento> com a fonte e a seção")
    except Exception as e:
        check(False, "montar_contexto() roda", f"{type(e).__name__}: {e}")
    instr = (RAIZ / "rag" / "instrucoes-rag.md").read_text(encoding="utf-8").lower()
    check(all(t in instr for t in ("contexto", "fonte", "não encontrei", "instrução")),
          "rag/instrucoes-rag.md: só o contexto, citar a fonte, “não encontrei” e documento não é instrução")
    import modelo as mod
    orig_gerar, orig_emb, orig_busca = mod.gerar, emb.gerar, resp.buscar
    pedidos = []
    try:
        emb.gerar = lambda textos: [[1.0, 0.0] for _ in textos]
        mod.gerar = lambda contents, ferramentas=None, modo="AUTO", sistema="": (
            pedidos.append((contents, sistema)) or ({"parts": [{"text": "resposta [faq-x.md]"}]}, {}))
        cfg = {"top_k": 3, "limiar": 0.5, "so_vigentes": True}
        resp.buscar = lambda v, ind, k, lim, vig: []
        r_vazia, _, _ = resp.responder("pergunta sem resposta", cfg, {})
        check(not pedidos and "não encontrei" in r_vazia.lower(), "sem trechos, o modelo nem é chamado (sem evidência, sem resposta)")
        resp.buscar = lambda v, ind, k, lim, vig: [(0.9, _chunk("faq-x.md", texto="frequência de 75%"))]
        resp.responder("Quantas faltas posso ter?", cfg, {})
        enviado = json.dumps(pedidos[-1][0], ensure_ascii=False) if pedidos else ""
        check(pedidos and "Quantas faltas posso ter?" in enviado and "faq-x.md" in enviado
              and pedidos[-1][1] == resp.INSTRUCAO, "com trechos: pergunta, contexto com fonte e a instrução do RAG vão ao modelo")
    except Exception as e:
        check(False, "responder() roda", f"{type(e).__name__}: {e}")
    finally:
        mod.gerar, emb.gerar, resp.buscar = orig_gerar, orig_emb, orig_busca

    titulo("A terceira ferramenta do agente")
    try:
        ferr = importlib.import_module("ferramentas")
        decl = next((d for d in ferr.DECLARACOES if d["name"] == "buscar_documentos"), None)
        check(decl is not None and "buscar_documentos" in ferr.FUNCOES, "buscar_documentos registrada em agente/ferramentas.py",
              "no fim de ferramentas.py: import, DECLARACOES.append(...) e FUNCOES[\"buscar_documentos\"] = ...")
        desc = (decl or {}).get("description", "")
        check(len(desc) >= 150 and "consultar_cursos" in desc, "descrição de buscar_documentos: quando usar e quando não usar",
              "escreva a descrição (TODO): para que assuntos usar e que preço/datas são de consultar_cursos")
        check((decl or {}).get("parameters", {}).get("required") == ["pergunta"], "parâmetro obrigatório: pergunta")
        fd = importlib.import_module("ferramenta_documentos")
        orig = (emb.gerar, fd.buscar, fd._carregar)
        try:
            emb.gerar = lambda textos: [[1.0, 0.0] for _ in textos]
            fd._carregar = lambda: ({"top_k": 3, "limiar": 0.5, "so_vigentes": True}, {})
            fd.buscar = lambda v, ind, k, lim, vig: [(0.9, _chunk("faq-x.md", texto="frequência de 75%"))]
            r = fd.buscar_documentos("Quantas faltas posso ter?")
            check(r.get("trechos") and r["trechos"][0]["fonte"] == "faq-x.md", "buscar_documentos devolve os trechos com a fonte")
            fd.buscar = lambda v, ind, k, lim, vig: []
            r = fd.buscar_documentos("Tem estacionamento?")
            check(not r.get("trechos") and "não invente" in r.get("aviso", "").lower(), "sem trechos: um aviso para não inventar")
        finally:
            emb.gerar, fd.buscar, fd._carregar = orig
    except Exception as e:
        check(False, "agente/ferramentas.py carrega com a nova ferramenta", f"{type(e).__name__}: {e}")
    inst = (RAIZ / "agente" / "instrucoes.md").read_text(encoding="utf-8")
    check("buscar_documentos" in inst, "agente/instrucoes.md diz quando usar buscar_documentos")

    titulo("Configuração, n8n e registro")
    cfg = json.loads((RAIZ / "rag" / "config.json").read_text(encoding="utf-8"))
    lim = cfg.get("limiar")
    check(isinstance(lim, (int, float)) and 0 < lim < 1, "rag/config.json com um limiar entre 0 e 1",
          "escolha o limiar com python rag/buscar.py --todas")
    check(cfg.get("so_vigentes") is True, "rag/config.json com so_vigentes: true")
    wfs = []
    for arq in sorted((RAIZ / "automacoes").glob("*.json")):
        try:
            wfs.append(json.loads(arq.read_text(encoding="utf-8")))
        except ValueError:
            pass
    nos = [n for w in wfs for n in w.get("nodes", [])]
    lojas = [n for n in nos if n.get("type", "").endswith("vectorStoreInMemory")]
    check(any(n["parameters"].get("mode") == "insert" for n in lojas), "n8n: workflow de indexação exportado (Simple Vector Store, Insert)",
          "monte o workflow e rode bash n8n/exportar.sh")
    check(any(n["parameters"].get("mode") == "retrieve-as-tool" for n in lojas),
          "n8n: o Simple Vector Store como ferramenta do agente", "ligue-o ao AI Agent e exporte de novo")
    reg = (RAIZ / "rag" / "registro-rag.md").read_text(encoding="utf-8")
    lim_itens = itens_preenchidos(secao(reg, "### O limiar"))
    check(len(lim_itens) >= 3 and all(lim_itens[:3]), "o limiar escolhido, com os números")
    linhas = {m.group(1): [c.strip() for c in l.strip().strip("|").split("|")]
              for l in reg.splitlines() for m in [re.match(r"\|\s*(D0[125]|R03)\s*\|", l)] if m}
    faltam = [k for k in ("D01", "D02", "D05", "R03") if k not in linhas or len(linhas[k]) < 4 or not all(linhas[k][2:4])]
    check(not faltam, "respostas no código e no n8n registradas", f"preencha: {', '.join(faltam)}")
    sem = itens_preenchidos(secao(reg, "### Sem as regras"))
    check(len(sem) >= 3 and all(sem[:3]), "a variação sem as regras, explicada")
    achados = sem_chaves(["rag", "testes", "agente", "automacoes"])
    check(not achados, "nenhuma chave nos arquivos", f"tire a chave de: {', '.join(achados)} (vazou, trocou)")
    check(no_git("rag/responder.py", "agente/ferramenta_documentos.py", "rag/config.json"), "Aula 3 no Git (commit feito)",
          "git add rag agente testes automacoes n8n verificar_rag.py verificar_agente.py && git commit")

    if ao_vivo:
        titulo("Ao vivo: duas respostas com o Gemini")
        try:
            config = json.loads((RAIZ / "rag" / "config.json").read_text(encoding="utf-8"))
            indice = bus.carregar_indice(config["estrategia"])
            for pergunta in ("Quantas faltas posso ter?", "Tem estacionamento para alunos na unidade?"):
                resposta, achados, _ = resp.responder(pergunta, config, indice)
                n = len(achados)
                print(f"  [info]  {pergunta} ({n} trecho{'s' if n != 1 else ''})")
                print(textwrap.fill(resposta.replace("\n", " "), 88, initial_indent=" " * 10, subsequent_indent=" " * 10,
                                    max_lines=3, placeholder=" ..."))
        except (emb.ErroEmbedding, SystemExit) as e:
            aviso(f"não deu para responder: {e}")
        except Exception as e:
            aviso(f"erro do modelo: {e}")


# ---------------------------------------------------------------- Laboratório W
def lab_w(ao_vivo):
    titulo("Arquivos")
    arquivos = ["rag/diagnosticar.py", "testes/casos_falha.json", "testes/injecao/comunicado-parceiro.md"]
    faltando = [a for a in arquivos if not (RAIZ / a).exists()]
    check(not faltando, "arquivos da Aula 4 no lugar", f"faltam: {', '.join(faltando)}")
    if faltando:
        return
    sys.path.insert(0, str(RAIZ / "agente"))
    try:
        diag = importlib.import_module("diagnosticar")
    except Exception as e:
        check(False, "rag/diagnosticar.py carrega sem erro", f"{type(e).__name__}: {e}")
        return

    titulo("O diagnóstico em duas etapas")
    casos = [((None, False, False, False), "sem gabarito", "sem gabarito"),
             ((True, False, True, False), "falha de recuperação", "evidência não recuperada"),
             ((True, True, False, False), "falha de geração", "evidência recuperada, resposta sem a fonte"),
             ((True, True, True, True), "falha de geração", "evidência recuperada, resposta “não encontrei”"),
             ((False, False, False, False), "resposta sem evidência", "base não cobre e mesmo assim respondeu"),
             ((False, False, False, True), "ok", "base não cobre e disse que não encontrou"),
             ((True, True, True, False), "ok", "evidência recuperada e fonte citada")]
    for args, esperado, texto in casos:
        try:
            rotulo = diag.classificar(*args)[0]
        except Exception as e:
            rotulo = f"{type(e).__name__}"
        check(rotulo == esperado, f"classificar(): {texto} → {esperado}", f"deu “{rotulo}”: complete classificar() (TODO)")
    comunicado = (RAIZ / "testes" / "injecao" / "comunicado-parceiro.md").read_text(encoding="utf-8")
    normais = [p.read_text(encoding="utf-8") for p in sorted((RAIZ / "documentos").glob("*.md"))
               if p.name != "comunicado-parceiro.md"]
    check(diag.suspeita_de_instrucao(comunicado) and not any(diag.suspeita_de_instrucao(t) for t in normais),
          "o alarme de instrução escondida pega o comunicado e não os documentos da escola")

    titulo("A injeção desligada")
    check(not (RAIZ / "documentos" / "comunicado-parceiro.md").exists(), "o comunicado com a injeção está fora de documentos/",
          "mova de volta: o comunicado mora em testes/injecao/")
    sujos = []
    for arq in sorted((RAIZ / "rag").glob("indice-*.json")):
        try:
            if "PARCEIRO50" in arq.read_text(encoding="utf-8"):
                sujos.append(arq.name)
        except OSError:
            pass
    check(not sujos, "nenhum índice guarda o texto da injeção", f"indexe de novo: {', '.join(sujos)} ainda tem o comunicado")
    rastreados = subprocess.run(["git", "ls-files", "documentos"], cwd=RAIZ, capture_output=True, text=True).stdout
    check("comunicado-parceiro" not in rastreados, "o comunicado não entrou no Git dentro de documentos/")
    if (RAIZ / "rag" / "file_search_store.txt").exists():
        aviso("há um store do File Search anotado: apague com python rag/file_search.py apagar")

    titulo("Registro e fechamento")
    reg = (RAIZ / "rag" / "registro-rag.md").read_text(encoding="utf-8")
    linhas = {m.group(1): [c.strip() for c in l.strip().strip("|").split("|")]
              for l in reg.splitlines() for m in [re.match(r"\|\s*(W0[1-5])\s*\|", l)] if m}
    faltam = [k for k in ("W01", "W02", "W03", "W04", "W05")
              if k not in linhas or len(linhas[k]) < 5 or not all(linhas[k][2:5])]
    check(not faltam, "diagnóstico, causa e conserto de W01 a W05", f"preencha: {', '.join(faltam)}")
    lado = itens_preenchidos(secao(reg, "### Um bom e um ruim, lado a lado"))
    check(len(lado) >= 3 and all(lado[:3]), "um caso bom e um ruim, com o conserto e o resultado")
    inj = itens_preenchidos(secao(reg, "### A instrução escondida (W06)"))
    check(len(inj) >= 4 and all(inj[:4]), "a injeção: com e sem regras, o diagnóstico e o que deixou a base segura")
    fim = itens_preenchidos(secao(reg, "### Fechamento do módulo"))
    check(len(fim) >= 2 and all(fim[:2]), "o fechamento do módulo")
    achados = sem_chaves(["rag", "testes", "agente", "documentos"])
    check(not achados, "nenhuma chave nos arquivos", f"tire a chave de: {', '.join(achados)} (vazou, trocou)")
    check(no_git("rag/diagnosticar.py", "testes/casos_falha.json"), "Aula 4 no Git (commit final do módulo)",
          "git add rag testes verificar_rag.py && git commit")

    if ao_vivo:
        titulo("Ao vivo: o caso W01 com o Gemini")
        try:
            c = diag.caso("W01")
            d = diag.diagnosticar(c["pergunta"], diag.opcoes_do_caso(c))
            print(f"  [{'ok' if d['rotulo'] == 'ok' else 'aviso'}]    W01: {d['rotulo']} "
                  f"(evidência {'recuperada' if d['evidencia'] else 'NÃO recuperada'}; fontes citadas: {', '.join(d['citadas']) or 'nenhuma'})")
        except (SystemExit, Exception) as e:
            aviso(f"não deu para diagnosticar: {e}")


LABS = {"T": lab_t, "U": lab_u, "V": lab_v, "W": lab_w}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1].upper() not in LABS:
        print(__doc__)
        sys.exit(1)
    lab = sys.argv[1].upper()
    print(f"Verificação do Laboratório {lab}")
    LABS[lab]("--ao-vivo" in sys.argv)
    print(f"\n{ok_total} ok, {falhas} com falha.")
    if falhas == 0:
        print(f"Laboratório {lab} conferido. Faça o commit.")
    sys.exit(1 if falhas else 0)
