# LLM com vocabulário em árvore de Huffman

Protótipo de pesquisa. O vocabulário é uma árvore de Huffman construída **só com as frequências dos tokens do dataset**, sem depender de treino: a raiz tem todos os IDs e cada folha tem exatamente um.

- A profundidade **D** da árvore é o número de camadas; a camada *k+1* corresponde ao nível *k*.
- O roteador de cada camada emite um bit do caminho (softmax hierárquico espalhado pelas camadas, sem LM head). Chegar a uma folha termina a previsão do próximo token.
- A atenção só lê as chaves da subárvore do caminho já decidido e fica mais seletiva a cada camada (a camada 1, na raiz, é densa).
- Cada camada tem dois módulos de pesos; o caminho escolhe um deles por token.

![Diagrama do modelo em árvore de Huffman sobre o SmolLM3](figuras/diagrama_smoltree.png)

Diagrama do modelo (`smol_tree.py`): a pilha de camadas com os dois módulos e o roteador de um bit por camada, a máscara de atenção das camadas 2 a 4 no exemplo de Gênesis 1:1, a correspondência entre os níveis da árvore e as camadas, e a cabeça hierárquica com a perda. A fonte editável está em `figuras/diagrama_smoltree/` (`Main.dc.html` e `canvas.json`, do canvas de design do Claude, onde ela abre e é editada).

![Matriz de atenção completa, todas as camadas somadas](figuras/matriz_atencao_completa.png)

Figura gerada com `python attention_matrix.py -o figuras/matriz_atencao_completa.png`: o painel A é o exemplo Gênesis 1:1 (11 palavras, D = 4) e o painel B usa o manual embutido do Python como corpus de palavras. Ela **não** usa a árvore real do FineWeb2-HQ.

## Arquivos

| Arquivo | O que faz |
|---|---|
| `build_tree.py` | Percorre o corpus com o tokenizador, conta as ocorrências de cada ID e grava a árvore de Huffman (JSON). Passo independente de modelo e de treino; ID sem ocorrência entra com peso 1. |
| `count_shards.py` | Mesma árvore a partir de shards já tokenizados (arrays crus de IDs, formato OLMo-core), locais ou por http(s) em streaming, em paralelo e retomável (`--state`). Não carrega o tokenizador nem o torch para contar. |
| `tokenizar_shards.py` | Tokeniza os parquets de um dataset do Hub (padrão: o português do FineWeb2-HQ) nesses shards crus, em `uint32`, com o início de cada documento ao lado. O fluxo de IDs é o mesmo do treino, com o EOS no fim de cada documento. Lê só a coluna `text`, roda em paralelo e retoma de onde parou. |
| `tree_lm.py` | Referência não otimizada em PyTorch: cada camada é um nível da árvore. Fixa a semântica e permite testar as invariantes. |
| `smol_tree.py` | O desenho sobre o SmolLM3: `SmolTree` (base congelada + dois LoRA por projeção) e `SmolTreeFull` (modelo nativo treinável, dois módulos reais por camada, sem LoRA). |
| `train_smol_tree_full.py` | Treino completo (todos os pesos, sem LoRA) do `SmolTreeFull`: a árvore define D e o modelo é derivado dela. `--attention dense\|flex\|fa4` escolhe quem calcula a atenção. Otimizador: Muon do PyTorch nas matrizes das camadas, com cada um dos dois módulos ortogonalizado como matriz própria, e AdamW no embedding, na cabeça hierárquica e nos vetores. Com `--shards`, treina nos shards do `tokenizar_shards.py` sem tokenizar nada na partida. `--schedule wsd` permite estender o treino depois. |
| `dados_shards.py` | Janelas de treino lidas dos shards `.u32` por memmap, sem reposição: cada janela uma vez por época, numa ordem fixada pela semente. A posição no fluxo é todo o estado dos dados, e a retomada continua dela. |
| `tree_attention.py` | Atenção restrita que só calcula os blocos com células visíveis: consultas e chaves reordenadas por (nó, posição) e um `BlockMask` consumido pela FlexAttention do PyTorch ou pelo FlashAttention-4 do Kernel Hub (`kernels-community/flash-attn4`). Também mede, por camada, a fração de blocos calculados. |
| `finetune_smol_tree.py` | Fluxo do adaptador: base congelada + LoRA por caminho. Aqui a árvore é suavizada para caber no número de camadas da base. |
| `attention_matrix.py` | Matriz de atenção completa (todas as camadas somadas), com a máscara real de cada camada. |
| `copy_task.py` | Probe de cópia (indução): `TreeLM` contra um Transformer denso. |
| `token_partition.py` | Contagem de frequência por ID, códigos de Huffman e partições balanceadas por massa. |
| `adaptive_dataset.py` | Huffman adaptativo (FGK e Vitter) sobre o FineWeb2-HQ em nível de byte; `token_partition.py` importa dele. Vem do projeto `huffman-coding-website` (MIT). |
| `adaptive_huffman.py` | Codecs de Huffman adaptativo, FGK e Vitter (algoritmo A), sobre bytes, que `adaptive_dataset.py` usa. Também do `huffman-coding-website` (MIT), extraído do digest em `referencias/`. |

Cada módulo tem o seu `test_*.py`. `tools/` guarda os scripts de verificação (teste de mutação, compilação do kernel e simulações), com os resultados, e `referencias/` o material de apoio; o README de cada pasta descreve o que há nela.

## Testes

```
pip install -r requirements.txt
pytest -q
```

451 testes passam com Python 3.12.16, torch 2.15.0, numpy 2.5.5, matplotlib 3.11.2, transformers 5.26.0, pytest 9.2.0 e nvidia-cutlass-dsl 4.9.0, em 98 s na CPU (com as GPUs escondidas). Sem o `cutlass`, o teste do `mask_mod` em CuTe é pulado. Boa parte do tempo é da simulação Zipf de `test_tools.py`, que confere os números citados abaixo. Sem `transformers`, alguns módulos de teste são pulados. O treino precisa do `torch.optim.Muon` (torch 2.9 ou mais novo).

## Árvore e figura com dados reais

```
python build_tree.py -t HuggingFaceTB/SmolLM3-3B-Base -c por_Latn -o tree.json
python attention_matrix.py --tree tree.json --text-file texto.txt -o matriz.png
```

`build_tree.py` precisa de acesso ao Hugging Face (tokenizador e streaming do FineWeb2-HQ) ou de um corpus local (`--text-file`) com um tokenizador local. Com `--tree`, o `attention_matrix.py` pede o trecho por `--text-file` (tokenizado com o tokenizador gravado na árvore) ou por `--ids`; `--start`, `--tokenizer`, `-t` e `--variant tree|smol` são opcionais.

### Contagem sobre shards pré-tokenizados (ex.: mistura do OLMo 3)

```
python count_shards.py -V 100278 \
    --list OLMo-mix-0625-official.txt \
    --base-dir https://olmo-data.org/ --tokenizer-id allenai/dolma3-tokenizer \
    --tokenizer allenai/dolma2-tokenizer --state contagem.npz -j 32 -o tree.json
```

Os shards são arrays crus sem cabeçalho (um `.npy` com cabeçalho é recusado); o dtype padrão é o menor inteiro sem sinal que cabe `V-1`, a mesma regra do OLMo-core (`-d` muda). A lista aceita `CAMINHO` ou `ROTULO,CAMINHO`, com `{TOKENIZER}` trocado por `--tokenizer-id`. Transferência truncada (Content-Length), 408/425/429 e 5xx são repetidos com espera exponencial (`--retries`); outros 4xx e IDs fora do vocabulário param a execução. Com `--state`, rodar de novo retoma só os shards que faltam. O caminho por URL foi testado só contra um servidor HTTP local: olmo-data.org não estava acessível no ambiente onde o código foi escrito.

## Atenção esparsa com o Kernel Hub

Na ordem original das posições as células visíveis ficam espalhadas: na simulação abaixo, os 528 blocos 128 × 128 de uma atenção causal de 4096 tokens têm todos alguma célula visível em todas as camadas, então um kernel por blocos não pula nada. `tree_attention.py` reordena, em cada camada, as consultas por (nó do caminho, posição) e as chaves por (nó do token, posição), com a chave 0 (o sink do SmolLM3) na frente. Nessa ordem as chaves visíveis a uma consulta formam um intervalo `[lo, hi]` mais a chave 0, e só os blocos dos mesmos grupos têm células visíveis. Os blocos são exatos: um bloco é listado se tem alguma célula visível e marcado como cheio (sem avaliar máscara) se todas as suas células são visíveis.

```
pip install kernels nvidia-cutlass-dsl "apache-tvm-ffi>=0.1.11"
python train_smol_tree_full.py --tree tree.json --dtype bf16 --attention fa4    # H100/H200, B200/B300
python train_smol_tree_full.py --tree tree.json --attention flex                # A100, RTX 30/40 (Triton)
python tree_attention.py --tree tree.json --seq-len 4096 --bench                # fração de blocos e tempos
```

No código: `model.set_attention("fa4")` (ou `"flex"`, `"dense"`). O backend `fa4` carrega o kernel com `kernels.get_kernel("kernels-community/flash-attn4", version=2)` e passa um `mask_mod` em CuTe que lê `lo`/`hi` como `aux_tensors`, mais os blocos como `block_sparse_tensors` (forward) e `block_sparse_tensors_bwd` (backward).

| GPU | `fa4` (Kernel Hub) | `flex` (PyTorch) |
|---|---|---|
| SM90 (H100/H200) | forward e backward, blocos 128 × 128 | forward e backward |
| SM100/SM103 (B200/B300) | forward e backward, blocos 256 × 128 | forward e backward |
| SM8x (A100, RTX 30/40) | só forward, blocos 128 × 64 | forward e backward |
| SM120 (RTX 50) | sem blocos esparsos: recusado | forward e backward |

O que foi verificado aqui, sem GPU e sem acesso ao Hub:

- a máscara do layout é idêntica à do `SmolTree` em todas as camadas, e os blocos são exatos;
- a mesma conta feita só nos blocos listados (emulação em PyTorch) dá a mesma saída e os mesmos gradientes que a máscara densa, inclusive no `SmolTreeFull` inteiro; a FlexAttention na CPU dá a mesma saída (a CPU não tem backward nem pula blocos);
- o backend `fa4` cumpre o contrato do `flash_attn_func` diante de um módulo substituto (formatos, int32, `aux_tensors`, blocos nos dois sentidos);
- o código-fonte do flash-attn4 (repositório `huggingface/kernels-community`, commit `4003e9f`, de onde sai a versão 2 do Hub) compila com esse `mask_mod` e esses blocos, em `FakeTensorMode` (`tools/compilar_fa4.py`, saída em `tools/resultados/compilar_fa4.txt`): forward e backward para SM90, só o forward para SM80 (o backward do kernel não existe abaixo de SM90). Uma máscara quebrada de propósito falha na compilação, então o `mask_mod` entra mesmo no kernel. SM100 não pôde ser compilado aqui (precisa do driver da NVIDIA).

Nada rodou numa GPU: o tempo real e a exatidão numérica do kernel ficam para o `--bench` e para os testes numa máquina com CUDA.

Em simulação (`tools/simulacao_zipf.py`: contagens Zipf com V = 100.278, sequência de 4096 tokens sorteados i.i.d., blocos 128 × 128), as 20 camadas calculam em média 23,8% dos blocos de uma atenção causal densa: 100% na camada 1, 60% na 2 e entre 13% e 18% da sexta em diante (71 dos 528 blocos na última). Texto real repete tokens em rajadas, então esses números mudam com dados reais.

## Estado e limitações

- Com `--attention flex` ou `fa4`, a atenção pula os blocos sem células visíveis; as projeções e o FFN continuam rodando para todos os tokens (um dos dois módulos por token, por indexação). O ganho de tempo real não foi medido.
- `TreeLM` (`tree_lm.py`) usa um sink aprendido em vez da chave 0 e continua só com a máscara densa.
- A árvore real (SmolLM3 + FineWeb2-HQ, ou a mistura do OLMo) ainda não foi construída. O D real depende das contagens, inclusive dos IDs sem ocorrência (peso 1).
