# Referências

Material anexado na conversa em que o projeto foi desenhado, guardado como veio (só os nomes de dois arquivos mudaram).

| Arquivo | Nome original | O que é |
|---|---|---|
| `Frequência_dos_tokens.md` | `Frequência_dos_tokens.md` | Pergunta e resposta exportadas do ChatGPT sobre a relação entre os IDs de um tokenizador e a frequência dos tokens. |
| `huffman-coding-website_digest.txt` | `digest.txt` | Digest (formato gitingest) do projeto `huffman-coding-website`, licença MIT: Huffman estático sobre os tokens de um tokenizador do Hugging Face (`huffman_hf_tokenizer.py`) e Huffman adaptativo, FGK e Vitter, sobre o FineWeb2-HQ (`adaptive_huffman.py`, `adaptive_dataset.py`, `adaptive_animation.py`), com testes, README e AGENTS.md. |
| `arvore_huffman_genesis.png` | `1000084151.png` | Árvore de Huffman de Gênesis 1:1 tokenizado ("No princípio criou Deus os céus e a terra"): folhas com o token, o código e a frequência; nós internos com a combinação dos tokens e a soma das frequências. |

Do digest, `adaptive_huffman.py`, `test_adaptive_huffman.py` e `test_adaptive_dataset.py` foram extraídos para a raiz do repositório, sem alterações; o `adaptive_dataset.py` da raiz é idêntico ao do digest. O texto da licença MIT do `huffman-coding-website` não veio no digest.

Não incluído: `1000087194.webp`, o diagrama da arquitetura do Qwen4 (35B-A3B) de Sebastian Raschka, com a marca d'água dele, que serviu de referência visual para `figuras/diagrama_smoltree.png`. O original está na galeria do autor, [LLM Architecture Gallery: Qwen4 35B-A3B](https://sebastianraschka.com/llm-architecture-gallery/models/qwen4-35b-a3b/), que não dá licença para reusar as figuras; como este repositório é público, fica o link no lugar da imagem.
