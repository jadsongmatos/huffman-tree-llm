# LLM com vocabulário em árvore de Huffman

Protótipo de pesquisa. O vocabulário é uma árvore de Huffman construída **só com as frequências dos tokens do dataset**, sem depender de treino: a raiz tem todos os IDs e cada folha tem exatamente um.

- A profundidade **D** da árvore é o número de camadas; a camada *k+1* corresponde ao nível *k*.
- O roteador de cada camada emite um bit do caminho (softmax hierárquico espalhado pelas camadas, sem LM head). Chegar a uma folha termina a previsão do próximo token.
- A atenção só lê as chaves da subárvore do caminho já decidido e fica mais seletiva a cada camada (a camada 1, na raiz, é densa).
- Cada camada tem dois módulos de pesos; o caminho escolhe um deles por token.

![Matriz de atenção completa, todas as camadas somadas](figuras/matriz_atencao_completa.png)

Figura gerada com `python attention_matrix.py -o figuras/matriz_atencao_completa.png`: o painel A é o exemplo Gênesis 1:1 (11 palavras, D = 4) e o painel B usa o manual embutido do Python como corpus de palavras. Ela **não** usa a árvore real do FineWeb2-HQ.

## Arquivos

| Arquivo | O que faz |
|---|---|
| `build_tree.py` | Percorre o corpus com o tokenizador, conta as ocorrências de cada ID e grava a árvore de Huffman (JSON). Passo independente de modelo e de treino; ID sem ocorrência entra com peso 1. |
| `count_shards.py` | Mesma árvore a partir de shards já tokenizados (arrays crus de IDs, formato OLMo-core), locais ou por http(s) em streaming, em paralelo e retomável (`--state`). Não carrega o tokenizador nem o torch para contar. |
| `tree_lm.py` | Referência não otimizada em PyTorch: cada camada é um nível da árvore. Fixa a semântica e permite testar as invariantes. |
| `smol_tree.py` | O desenho sobre o SmolLM3: `SmolTree` (base congelada + dois LoRA por projeção) e `SmolTreeFull` (modelo nativo treinável, dois módulos reais por camada, sem LoRA). |
| `train_smol_tree_full.py` | Treino completo (todos os pesos, sem LoRA) do `SmolTreeFull`: a árvore define D e o modelo é derivado dela. |
| `finetune_smol_tree.py` | Fluxo do adaptador: base congelada + LoRA por caminho. Aqui a árvore é suavizada para caber no número de camadas da base. |
| `attention_matrix.py` | Matriz de atenção completa (todas as camadas somadas), com a máscara real de cada camada. |
| `copy_task.py` | Probe de cópia (indução): `TreeLM` contra um Transformer denso. |
| `token_partition.py` | Contagem de frequência por ID, códigos de Huffman e partições balanceadas por massa. |
| `adaptive_dataset.py` | Huffman adaptativo (FGK e Vitter) sobre o FineWeb2-HQ em nível de byte; `token_partition.py` importa dele. Suas funções de FGK/Vitter importam `adaptive_huffman`, que não está neste repositório. |

Cada módulo tem o seu `test_*.py`.

## Testes

```
pip install -r requirements.txt
pytest -q
```

353 testes passam (Python 3.12.16, torch 2.15.0, numpy 2.5.5, matplotlib 3.11.2, transformers 5.26.0, pytest 9.2.0; 43 s em 2 núcleos de CPU). Sem `transformers`, alguns módulos de teste são pulados.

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

## Estado e limitações

- As máscaras só restringem a atenção; não há kernel esparso, então não há economia de FLOPs.
- A árvore real (SmolLM3 + FineWeb2-HQ, ou a mistura do OLMo) ainda não foi construída. O D real depende das contagens, inclusive dos IDs sem ocorrência (peso 1).
