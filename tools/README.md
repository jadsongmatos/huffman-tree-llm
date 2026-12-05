# Ferramentas de verificação

Scripts que conferem o que o README principal afirma, cada um com a saída guardada em `resultados/` (ou `mutacao/resultados/`). Rodam a partir da raiz do repositório; `test_tools.py`, na raiz, confere que as listas de mutantes ainda se aplicam ao código e que a simulação Zipf reproduz os números do README.

| Script | O que faz | Saída guardada |
|---|---|---|
| `mutacao/executar.py` | Teste de mutação: para cada mutante da lista `mutacao/mutantes_<lista>.py`, copia o repositório para um diretório temporário, injeta o defeito e roda os testes do arquivo mutado (`pytest -x`). Teste falhando = mutante morto; tudo passando = defeito que a suíte não enxerga. `--checar` só confere que cada trecho ainda aparece uma vez e que o mutante compila. | `mutacao/resultados/<lista>.txt` |
| `compilar_fa4.py` | Compila sem GPU, em `FakeTensorMode`, o forward e o backward do flash-attn4 (código de `huggingface/kernels-community`, de onde sai a versão 2 do Kernel Hub) com o `mask_mod` de `tree_attention.py`, os `aux_tensors` e os blocos esparsos. `--quebrada` compila uma máscara que lê um `aux_tensor` inexistente e precisa falhar. | `resultados/compilar_fa4.txt` |
| `simulacao_zipf.py` | Por camada, os blocos que `tree_attention` calcula contra os de uma atenção causal densa (528 com 4096 tokens), e os blocos com alguma célula visível na ordem original. Simulação: contagens Zipf com V = 100.278 e 4096 tokens sorteados i.i.d. São os números do README. | `resultados/simulacao_zipf.json` |
| `blocos_olmo.py` | A primeira versão dessa simulação, em NumPy: 8192 tokens, os 74 IDs de preenchimento do tokenizador do OLMo 3 (profundidade 28, ou 21 só com os IDs usados), células lidas e blocos mantidos na ordem original e agrupados por nó. Usa só a máscara da subárvore, sem a chave 0 sempre visível do SmolTree. | `resultados/blocos_olmo.txt` |
| `sonda_escala.py` | Tempo e memória de `attention_matrix.layer_masks` com V = 128.256 (o vocabulário do SmolLM3), contagens Zipf e uma janela de 64 tokens. | `resultados/sonda_escala.txt` |

## Teste de mutação

```
python tools/mutacao/executar.py count_shards            # uma lista inteira
python tools/mutacao/executar.py tree_attention "hi sem -1"   # só os mutantes nomeados
python tools/mutacao/executar.py attention_matrix --checar
```

| Lista | Arquivos mutados | Testes | Resultado |
|---|---|---|---|
| `attention_matrix` | `attention_matrix.py` | `test_attention_matrix.py`, `test_attention_matrix_tree.py` | 41 de 41 mortos |
| `count_shards` | `count_shards.py` | `test_count_shards.py` | 62 de 63 mortos, 1 equivalente |
| `tree_attention` | `tree_attention.py`, `smol_tree.py`, `train_smol_tree_full.py` | `test_tree_attention.py`, `test_smol_tree.py`, `test_smol_tree_full.py`, `test_train_smol_tree_full.py` | 58 de 58 mortos |

O equivalente de `count_shards` é tirar o cast para `intp` antes do `np.bincount`: com numpy 2.5 o `bincount` já aceita `uint64`, e a checagem do maior ID roda antes. O cast fica para versões mais antigas do numpy.

`mutacao/resultados/historico/` guarda a primeira rodada de `count_shards` e de `tree_attention`, antes dos testes acrescentados para os sobreviventes: em `count_shards`, 3 sobreviventes (um deles o equivalente) e um mutante que não compilava; em `tree_attention`, 3 sobreviventes. As listas atuais têm o mutante corrigido e os testes novos matam os outros.

## Compilação do FlashAttention-4 sem GPU

```
pip install nvidia-cutlass-dsl "apache-tvm-ffi>=0.1.11" einops
git clone --depth 1 --filter=blob:none --sparse https://github.com/huggingface/kernels-community
git -C kernels-community sparse-checkout set flash-attn4
python tools/compilar_fa4.py --fonte kernels-community/flash-attn4/torch-ext --arch 90
python tools/compilar_fa4.py --fonte kernels-community/flash-attn4/torch-ext --arch 90 --quebrada
```

Com `pip install --target DIR`, passe `--deps DIR`. O resultado guardado é do commit `4003e9f` do `kernels-community`, com nvidia-cutlass-dsl 4.9.0: SM90 compila forward e backward; SM80 compila o forward, e o backward o próprio kernel só tem de SM90 em diante; SM100 pede o driver da NVIDIA para compilar. Compilar não executa nada: o tempo e a exatidão numérica do kernel ficam para uma GPU (`python tree_attention.py --tree ARVORE.json --bench`).

## Simulações

```
python tools/simulacao_zipf.py > tools/resultados/simulacao_zipf.json
python tools/blocos_olmo.py
python tools/sonda_escala.py
```

As três são simulações com tokens sorteados de uma lei de Zipf, não texto real: texto real repete tokens em rajadas, então os números mudam com dados reais.
