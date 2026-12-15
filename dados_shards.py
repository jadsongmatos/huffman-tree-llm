"""
dados_shards - janelas de treino e de validacao lidas dos shards crus do tokenizar_shards.py.

Os shards (`.u32`, IDs em uint32 sem cabecalho) sao abertos por memmap: nada e tokenizado nem
copiado para a RAM na partida, e o cache de paginas do sistema guarda o que ja foi lido.

Treino SEM reposicao. Um shard de n tokens tem (n - 1) // L janelas de L + 1 tokens, a janela k
comecando em k*L: os alvos de janelas vizinhas se encostam, sem repetir nem pular token. Uma epoca e
uma permutacao de todas as janelas de todos os shards, sorteada a partir de (semente, epoca). O unico
estado e a posicao no fluxo, o numero de janelas ja consumidas: retomar dela reproduz os mesmos
lotes, mesmo com outro --batch ou --accum. Sortear com reposicao, como o sample_batch, deixaria ~37%
(1/e) do corpus de fora numa epoca e repetiria outra parte.

As janelas ignoram as fronteiras de documento, como no sample_batch: o EOS separa os documentos
dentro do fluxo.
"""
import os

import numpy as np
import torch


def abrir(caminho) -> np.ndarray:
    """O shard inteiro como array uint32 sem copia (memmap); um arquivo vazio vira um array vazio."""
    tamanho = os.path.getsize(caminho)
    if tamanho % 4:
        raise ValueError(f"{caminho}: {tamanho} bytes nao e um shard de uint32 (o tamanho nao e multiplo de 4)")
    if tamanho == 0:
        return np.zeros(0, dtype=np.uint32)
    return np.memmap(caminho, dtype=np.uint32, mode="r")


class JanelasSemReposicao:
    """Janelas de seq_len + 1 tokens, cada uma uma vez por epoca, numa ordem que so depende da semente."""

    def __init__(self, caminhos, seq_len: int, semente: int = 0):
        if seq_len < 1:
            raise ValueError("seq_len precisa ser >= 1")
        self.seq_len, self.semente = seq_len, semente
        self.shards = [abrir(caminho) for caminho in caminhos]
        janelas = [max(0, (len(shard) - 1) // seq_len) for shard in self.shards]
        self.inicio = np.concatenate([[0], np.cumsum(janelas, dtype=np.int64)])   # primeira janela global de cada shard
        self.por_epoca = int(self.inicio[-1])
        if self.por_epoca == 0:
            raise ValueError(f"nenhum shard tem uma janela inteira de {seq_len + 1} tokens")
        self.tokens = sum(len(shard) for shard in self.shards)
        self._epoca, self._ordem = None, None

    def _permutacao(self, epoca: int) -> np.ndarray:
        if epoca != self._epoca:
            self._ordem = np.random.default_rng([self.semente, epoca]).permutation(self.por_epoca)
            self._epoca = epoca
        return self._ordem

    def janela(self, posicao: int) -> np.ndarray:
        """A janela de numero `posicao` do fluxo (0, 1, 2, ...), atravessando as epocas."""
        epoca, indice = divmod(posicao, self.por_epoca)
        janela = int(self._permutacao(epoca)[indice])
        shard = int(np.searchsorted(self.inicio, janela, side="right")) - 1
        comeco = (janela - int(self.inicio[shard])) * self.seq_len
        return self.shards[shard][comeco:comeco + self.seq_len + 1]

    def lote(self, posicao: int, n: int, device):
        """(entradas, alvos) das janelas posicao .. posicao + n - 1, em int64 no device."""
        linhas = torch.from_numpy(np.stack([self.janela(posicao + j) for j in range(n)]).astype(np.int64))
        return linhas[:, :-1].to(device), linhas[:, 1:].to(device)


def janelas_de_validacao(caminho, seq_len: int, batch: int, device, max_janelas: int = 64):
    """O ft.eval_windows(spread=True) lido de um shard: ate max_janelas janelas igualmente espacadas."""
    fluxo = abrir(caminho)
    disponiveis = (len(fluxo) - 1) // seq_len
    quantas = min(disponiveis, max_janelas)
    if quantas < 1:
        raise ValueError(f"{caminho}: o shard de validacao e menor que uma janela de {seq_len + 1} tokens")
    escolhidas = [i * disponiveis // quantas for i in range(quantas)]
    linhas = torch.from_numpy(np.stack([fluxo[i * seq_len:i * seq_len + seq_len + 1] for i in escolhidas]).astype(np.int64))
    return [(linhas[i:i + batch, :-1].to(device), linhas[i:i + batch, 1:].to(device)) for i in range(0, quantas, batch)]
