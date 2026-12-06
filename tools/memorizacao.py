#!/usr/bin/env python3
"""memorizacao - quanto de um corpus o SmolTreeFull treinado guardou, token a token e versiculo a versiculo.

Feito para a Biblia de tools/preparar_biblia.py (um versiculo por linha, "Livro C:V texto"), mas
qualquer --text-file serve para as medidas por token e por linha.

1. Cobertura com o texto verdadeiro como contexto: a NLL de cada token do corpus inteiro, em
   janelas de --seq-len com passo de meia janela (todo token pontuado tem ao menos meia janela de
   contexto). Um token com p > 0,5 e escolhido pela descida gulosa: cada bit do caminho dele tem
   probabilidade condicional >= p > 0,5. Entao uma linha (versiculo) com todos os tokens acima de
   0,5 sai exata na geracao gulosa a partir do mesmo contexto.
2. Geracao gulosa de --verses versiculos sorteados, a partir de dois prompts: o versiculo anterior
   mais a referencia ("com contexto") e so a referencia depois de um fim de documento ("so a
   referencia"). Conta acertos exatos e a semelhanca de caracteres (difflib).

O treino tem de ter lido o mesmo texto inteiro: --text-file biblia.txt --max-chars 0 --max-docs 0
--val-docs 0, sem --tree (o padrao --max-chars 4000 corta 15% da Biblia). As contagens da arvore
gravada conferem isso, e o resumo traz o resultado em "corpus_do_treino".

Uso: python tools/memorizacao.py --out-dir DIR --text-file biblia.txt [--seq-len 1024] [--verses 50]
"""
import argparse
import difflib
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

import build_tree  # noqa: E402
import finetune_smol_tree as ft  # noqa: E402
import smol_tree  # noqa: E402
import tree_lm  # noqa: E402


def carregar(args, device):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_dir = Path(args.out_dir)
    tree = build_tree.load_tree(out_dir / "tree.json")
    spec = tree_lm.TreeSpec(tree["codes"])
    if (out_dir / "model.pt").exists():
        state = torch.load(out_dir / "model.pt", map_location="cpu")
    else:
        state = torch.load(out_dir / "checkpoint.pt", map_location="cpu")["model"]
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16)
    # from_base fixa o RoPE/NoPE de cada camada pela camada de origem; os pesos vem do treino
    model = smol_tree.SmolTreeFull.from_base(base, spec, dtype=torch.bfloat16, n_layers=spec.layers)
    faltando, sobrando = model.load_state_dict(state, strict=False)   # buffers nao persistentes ficam de fora
    if faltando or sobrando:          # senao parte do modelo seria a da base, e nao a treinada
        sys.exit(f"o estado gravado nao cobre o modelo: faltam {faltando[:5]}, sobram {sobrando[:5]}")
    model.set_attention("dense")
    return tree, tokenizer, model.to(device).eval()


def linhas_por_token(tokenizer, texts: list[str]) -> tuple[list[int], list[int], list[str], set[int]]:
    """O fluxo de ft.tokenize; para cada token, o indice da linha (versiculo) a que pertence; as
    linhas; e os indices das linhas que abrem um documento (no fluxo, vem logo depois de um EOS)."""
    ids, linha_do_token, linhas, aberturas = [], [], [], set()
    for doc in texts:
        inicio_das_linhas, posicao = [], 0
        aberturas.add(len(linhas))
        for linha in doc.split("\n"):
            inicio_das_linhas.append(posicao)
            posicao += len(linha) + 1
            linhas.append(linha)
        primeira = len(linhas) - len(inicio_das_linhas)
        codificado = tokenizer(doc, add_special_tokens=False, return_offsets_mapping=True)
        for token, (comeco, _) in zip(codificado["input_ids"], codificado["offset_mapping"]):
            indice = max(i for i, inicio in enumerate(inicio_das_linhas) if inicio <= comeco)
            ids.append(token)
            linha_do_token.append(primeira + indice)
        ids.append(tokenizer.eos_token_id)                  # o fim do documento fica com a ultima linha
        linha_do_token.append(len(linhas) - 1)
    return ids, linha_do_token, linhas, aberturas


@torch.no_grad()
def nll_por_token(model, stream: torch.Tensor, seq_len: int, batch: int, device) -> torch.Tensor:
    """nll[i] = -log p(stream[i] | ate seq_len tokens anteriores); nll[0] fica NaN."""
    n, half = stream.numel(), seq_len // 2
    last = max(n - 1 - seq_len, 0)
    starts = list(range(0, last + 1, half))
    if starts[-1] != last:
        starts.append(last)
    nll = torch.full((n,), float("nan"))
    for i in range(0, len(starts), batch):
        chunk = starts[i:i + batch]
        width = min(seq_len, n - 1)
        tokens = torch.stack([stream[s:s + width] for s in chunk]).to(device)
        targets = torch.stack([stream[s + 1:s + width + 1] for s in chunk]).to(device)
        values = model.token_nll(tokens, targets).float().cpu()
        for row, s in zip(values, chunk):
            span = nll[s + 1:s + width + 1]
            fresh = torch.isnan(span)
            if s:                                           # so a segunda metade, que tem contexto
                fresh[:half] = False
            span[fresh] = row[fresh]
    return nll


def prompts_do_versiculo(tokenizer, linhas: list[str], aberturas: set[int], i: int):
    """(referencia, texto, prompts) da linha i. "com_contexto" e o trecho do fluxo de treino logo
    antes do texto: o versiculo anterior e a referencia, com o EOS entre eles quando o versiculo
    abre o capitulo. "so_referencia" e a referencia depois de um EOS."""
    cabeca = linhas[i][:linhas[i].index(":")]
    numero = linhas[i][len(cabeca):].split(" ", 1)[0]                  # ":16"
    referencia, verdade = cabeca + numero, linhas[i][len(cabeca) + len(numero):].strip()
    eos = [tokenizer.eos_token_id]
    ref_ids = tokenizer(referencia, add_special_tokens=False)["input_ids"]
    if i in aberturas:
        contexto = tokenizer(linhas[i - 1], add_special_tokens=False)["input_ids"] + eos + ref_ids
    else:
        contexto = tokenizer(linhas[i - 1] + "\n" + referencia, add_special_tokens=False)["input_ids"]
    return referencia, verdade, {"com_contexto": contexto, "so_referencia": eos + ref_ids}


@torch.no_grad()
def gerar(model, tokenizer, prompt: list[int], n_new: int, device) -> str:
    sequence = model.generate(torch.tensor([prompt], device=device), n_new)[0, len(prompt):].tolist()
    if tokenizer.eos_token_id in sequence:
        sequence = sequence[:sequence.index(tokenizer.eos_token_id)]
    return tokenizer.decode(sequence).split("\n")[0].strip()


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="memorizacao.py", description=__doc__.split("\n\n")[0])
    parser.add_argument("--out-dir", required=True, help="saida do train_smol_tree_full.py (model.pt ou checkpoint.pt, e tree.json)")
    parser.add_argument("--text-file", required=True)
    parser.add_argument("-m", "--model", default=ft.DEFAULT_MODEL)
    parser.add_argument("--seq-len", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--verses", type=int, default=50, help="versiculos sorteados para a geracao (0 = nenhum)")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    start = time.time()
    tree, tokenizer, model = carregar(args, device)
    texts = ft.load_texts(argparse.Namespace(text_file=args.text_file, max_chars=0, max_docs=0))
    ids, linha_do_token, linhas, aberturas = linhas_por_token(tokenizer, texts)
    if ids != ft.tokenize(tokenizer, texts):
        sys.exit("a tokenizacao por documento nao bate com a do treino")
    stream = torch.tensor(ids)
    # sem --tree, a arvore guarda as contagens do corpus de treino: se baterem, e o mesmo texto
    corpus_do_treino = torch.bincount(stream, minlength=tree["vocab"]).tolist() == tree["counts"]
    if not corpus_do_treino:
        print("aviso: as contagens da arvore nao batem com este corpus; ou o treino usou --tree, ou leu outro "
              "texto (o padrao --max-chars 4000 corta cada documento: treine com --max-chars 0 --max-docs 0). "
              "A cobertura pode incluir texto que o modelo nunca viu.", file=sys.stderr, flush=True)
    nll = nll_por_token(model, stream, args.seq_len, args.batch, device)

    scored = ~torch.isnan(nll)
    greedy = (nll < math.log(2)) & scored                  # p > 0,5: a descida gulosa escolhe o token
    linha = torch.tensor(linha_do_token)
    tokens_por_linha = torch.bincount(linha[scored], minlength=len(linhas))
    certos_por_linha = torch.bincount(linha[greedy], minlength=len(linhas))
    exata = (tokens_por_linha > 0) & (certos_por_linha == tokens_por_linha)
    por_livro = defaultdict(lambda: [0, 0])
    for i, texto in enumerate(linhas):
        livro = texto.split(":")[0].rsplit(" ", 1)[0]          # "1 Samuel 3:16 ..." -> "1 Samuel"
        por_livro[livro][0] += int(exata[i])
        por_livro[livro][1] += 1
    resumo = {"corpus_do_treino": corpus_do_treino, "tokens": int(scored.sum()), "nll_media": round(float(nll[scored].mean()), 4),
              "bits_por_token": round(float(nll[scored].mean()) / math.log(2), 3),
              "tokens_p_maior_0_5": round(float(greedy.sum() / scored.sum()), 4),
              "tokens_p_maior_0_99": round(float(((nll < -math.log(0.99)) & scored).sum() / scored.sum()), 4),
              "linhas": len(linhas), "linhas_exatas": round(float(exata.float().mean()), 4),
              "segundos_cobertura": round(time.time() - start, 1)}
    print(json.dumps(resumo, ensure_ascii=False), flush=True)
    piores = sorted(por_livro.items(), key=lambda kv: kv[1][0] / kv[1][1])
    print(json.dumps({"por_livro_pior_primeiro": {livro: round(a / t, 3) for livro, (a, t) in piores}},
                     ensure_ascii=False), flush=True)

    if args.verses:
        rng = random.Random(args.seed)
        candidatos = [i for i in range(1, len(linhas)) if ":" in linhas[i] and linhas[i - 1]]
        acertos = {"com_contexto": [], "so_referencia": []}
        if not candidatos:
            print("aviso: nenhuma linha com referencia 'C:V'; a geracao fica de fora", file=sys.stderr, flush=True)
            return 0
        for i in rng.sample(candidatos, min(args.verses, len(candidatos))):
            referencia, verdade, prompts = prompts_do_versiculo(tokenizer, linhas, aberturas, i)
            alvo = len(tokenizer(" " + verdade + "\n", add_special_tokens=False)["input_ids"]) + 4
            for nome, prompt in prompts.items():
                saida = gerar(model, tokenizer, prompt, alvo, device)
                acertos[nome].append((saida == verdade, difflib.SequenceMatcher(None, saida, verdade).ratio()))
                if len(acertos[nome]) <= 3:
                    print(json.dumps({"prompt": nome, "referencia": referencia, "gerado": saida, "verdade": verdade},
                                     ensure_ascii=False), flush=True)
        print(json.dumps({nome: {"exatos": round(sum(a for a, _ in r) / len(r), 3),
                                 "semelhanca_media": round(sum(s for _, s in r) / len(r), 3), "versiculos": len(r)}
                          for nome, r in acertos.items()} | {"segundos": round(time.time() - start, 1)},
                         ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
