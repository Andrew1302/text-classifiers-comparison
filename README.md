# Encoders Transformer congelados para detecção de toxicidade no ToLD-Br

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Andrew1302/text-classifiers-comparison/blob/main/toldbr-frozen-encoders.ipynb)

Trabalho final de PCS3838 Inteligência Artificial (Escola Politécnica da USP).

| Integrante | NUSP |
|---|---|
| Gabriel Silva Vilas | 13680150 |
| Fabrício dos Reis Ferreira | 12552645 |
| Andrew Carvalho de Sá | 13681252 |

Três encoders Transformer de propósito geral, adequados ao português, ficam congelados e transformam cada tweet do ToLD-Br em um vetor de 768 dimensões. Sobre esses vetores treinamos Regressão Logística (LR) e Perceptron Multicamadas (MLP) para separar tweets tóxicos de não tóxicos. As seis configurações são comparadas por Validação Cruzada (CV) estratificada com cinco folds, os mesmos para todas.

O notebook [`toldbr-frozen-encoders.ipynb`](toldbr-frozen-encoders.ipynb) está executado. A lógica fica no pacote [`src/textclf/`](src/textclf/), e o notebook chama esse pacote e mostra os resultados. O relatório está em [`report/13680150_12552645_13681252.pdf`](report/13680150_12552645_13681252.pdf).

## Resultados

Média ± desvio-padrão amostral (ddof=1) nos cinco folds de validação. Precisão, sensibilidade (recall) e F1 referem-se à classe tóxica. O F1 macro é a métrica usada por Leite et al. (2020).

| Encoder | Classificador | Acurácia | Precisão | Recall | F1 | F1 macro |
|---|---|---|---|---|---|---|
| BERTimbau | LR | 0,739 ± 0,006 | 0,722 ± 0,011 | 0,664 ± 0,005 | 0,691 ± 0,006 | 0,732 ± 0,006 |
| BERTimbau | MLP | 0,737 ± 0,007 | 0,705 ± 0,014 | 0,695 ± 0,016 | 0,700 ± 0,007 | 0,733 ± 0,007 |
| mBERT | LR | 0,686 ± 0,011 | 0,659 ± 0,013 | 0,594 ± 0,022 | 0,625 ± 0,016 | 0,677 ± 0,012 |
| mBERT | MLP | 0,674 ± 0,005 | 0,637 ± 0,011 | 0,607 ± 0,014 | 0,621 ± 0,003 | 0,668 ± 0,004 |
| XLM-R | LR | 0,706 ± 0,007 | 0,685 ± 0,011 | 0,616 ± 0,008 | 0,648 ± 0,007 | 0,698 ± 0,007 |
| XLM-R | MLP | 0,701 ± 0,006 | 0,663 ± 0,014 | 0,655 ± 0,033 | 0,658 ± 0,012 | 0,696 ± 0,006 |

Os valores por fold estão no notebook (seção 7) e em [`artifacts/results/`](artifacts/results/). Nas matrizes de confusão abaixo, cada tweet aparece uma vez, com a predição do modelo do fold em que ficou na validação.

![Matrizes de confusão das seis configurações](images/confusion_matrices.png)

## Análise

O BERTimbau teve o maior F1 macro (0,732 com LR e 0,733 com MLP), seguido do XLM-R (0,698 e 0,696) e do mBERT (0,677 e 0,668). A ordem se repetiu em todos os folds, com os dois classificadores. Em um mesmo fold, a menor vantagem do BERTimbau sobre o XLM-R foi de 0,028 de F1 macro. Já a troca de LR por MLP mudou o F1 macro de cada fold entre −0,026 e +0,008, ora para cima, ora para baixo. Com o BERTimbau, as médias dos dois classificadores diferem em menos de 0,001.

Com o BERTimbau, a MLP marcou 43,5% dos tweets como tóxicos e a LR, 40,6%. Por isso a MLP tem recall maior (0,695 contra 0,664) e precisão menor (0,705 contra 0,722). São 289 falsos negativos a menos e 323 falsos positivos a mais. Em todas as configurações o recall ficou abaixo da precisão, ou seja, o erro mais comum é deixar passar um tweet tóxico.

BERTimbau e mBERT têm a mesma arquitetura, e o BERTimbau parte dos pesos do mBERT antes de continuar o pré-treino no brWaC, um corpus da web brasileira, com um vocabulário de 29.794 subpalavras feito para o português. A diferença entre os dois (0,055 de F1 macro com LR e 0,065 com MLP) mostra o efeito desse pré-treino adicional e do vocabulário próprio. Os dois tokenizers geram em média 30,3 tokens por tweet, então a diferença não vem de um deles fragmentar muito mais o texto. Nossa hipótese para a ordem completa é a proximidade entre o corpus de pré-treino e a linguagem informal dos tweets. O XLM-R foi pré-treinado em texto da web (CommonCrawl) em 100 línguas, e o mBERT só na Wikipédia de 104 línguas.

## Comparação com Leite et al. (2020)

| Modelo | F1 macro | Avaliação |
|---|---|---|
| BoW + AutoML (Leite et al., 2020) | 0,74 | partição única 80/10/10 |
| BR-BERT com ajuste fino (Leite et al., 2020) | 0,76 | partição única 80/10/10 |
| M-BERT-BR com ajuste fino (Leite et al., 2020) | 0,75 | partição única 80/10/10 |
| BERTimbau congelado + LR | 0,732 | CV de 5 folds |
| BERTimbau congelado + MLP | 0,733 | CV de 5 folds |
| XLM-R congelado + LR | 0,698 | CV de 5 folds |
| XLM-R congelado + MLP | 0,696 | CV de 5 folds |
| mBERT congelado + LR | 0,677 | CV de 5 folds |
| mBERT congelado + MLP | 0,668 | CV de 5 folds |

BR-BERT e M-BERT-BR são o BERTimbau e o mBERT com ajuste fino (fine-tuning) de ponta a ponta. Com a LR, congelar o encoder custa 0,028 de F1 macro ao BERTimbau e 0,073 ao mBERT. Nenhuma configuração congelada alcança o BoW + AutoML dos autores (0,74). A mais próxima, BERTimbau + MLP, fica a 0,007.

Ajuste fino, BoW e o melhor encoder congelado ficam a menos de 0,03 um do outro. A concordância média entre os anotadores é baixa (α de Krippendorff 0,55), e nossa hipótese é que parte desse teto venha do ruído dos rótulos. Os protocolos diferem: o artigo avalia em uma única partição de teste dos 21.000 tweets, sem remover duplicatas, e não informa a variação entre execuções.

## Método

- Dados: `ToLD-BR.csv` do [repositório dos autores](https://github.com/JAugusto97/ToLD-Br), no commit `6b325d2`, conferido por sha256. Um tweet é tóxico quando ao menos um dos três anotadores marcou alguma das seis categorias, a mesma regra do artigo, o que dá 9.255 tóxicos em 21.000. Removemos 187 textos repetidos (174 grupos, 59 deles com rótulos conflitantes), mantendo a primeira ocorrência, para que um texto idêntico não caia em treino e validação ao mesmo tempo. Restam 20.813 tweets, 44,1% tóxicos. Quase-duplicatas continuam: ignorando o prefixo "rt", as menções `@user`, URLs, caixa e espaços, sobram 190 tweets repetidos (0,9%).
- Encoders: [`neuralmind/bert-base-portuguese-cased`](https://huggingface.co/neuralmind/bert-base-portuguese-cased), [`google-bert/bert-base-multilingual-cased`](https://huggingface.co/google-bert/bert-base-multilingual-cased) e [`FacebookAI/xlm-roberta-base`](https://huggingface.co/FacebookAI/xlm-roberta-base), todos de tamanho base (12 camadas, 768 dimensões), com o commit de cada um registrado em `artifacts/embeddings/*.json`.
- Vetor por texto: média dos estados da última camada sobre os tokens com `attention_mask == 1`, com os pesos congelados (`model.eval()`, `torch.inference_mode()`). `max_length = 128` trunca no máximo 0,20% dos tweets em qualquer dos tokenizers.
- Folds: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, calculado uma vez e lido pelas seis configurações. Cada fold tem 44,1% de tóxicos.
- Classificadores: `Pipeline(StandardScaler, classificador)`, ajustado só na parte de treino de cada fold. A LR é um `LogisticRegressionCV` que escolhe C entre 10 valores de 1e-4 a 1e4 por CV interna de 3 folds com F1 macro. O valor escolhido foi C ≈ 0,006 nos 15 ajustes, um ponto interno da grade. A MLP tem uma camada oculta de 256 unidades ReLU, Adam e parada antecipada (early stopping) com 10% da parte de treino. Ela parou entre 12 e 25 épocas, contando as 10 sem melhora.
- Ambiente: os embeddings foram calculados em uma GPU T4 do Colab (cerca de 11 s por encoder), e os classificadores foram ajustados em CPU. As versões das bibliotecas estão na seção 11 do notebook.

Limitação da CV: dois conjuntos de treino quaisquer têm 3 de seus 4 folds em comum (75% das linhas de cada um). Os cinco valores não são independentes, e o desvio-padrão subestima a incerteza da média (Bengio e Grandvalet, 2004). Por isso a conclusão sobre os encoders se apoia na ordem, que se repetiu em todos os folds.

## Reprodução

Localmente, com [uv](https://docs.astral.sh/uv/):

```bash
uv sync
uv run pytest
uv run jupyter nbconvert --to notebook --execute --inplace toldbr-frozen-encoders.ipynb
uv run python scripts/verify_results.py --artifacts artifacts
```

Os testes (`uv run pytest`) e o script [`scripts/verify_results.py`](scripts/verify_results.py) conferem o pipeline e recalculam as métricas a partir dos arquivos salvos.

No Colab, o botão no topo abre o notebook, que instala o pacote a partir deste repositório. `SMOKE=1` roda tudo em uma amostra estratificada de 600 tweets, e `FORCE_RECOMPUTE=1` ignora os caches. Sem os embeddings em cache, o notebook os recalcula, o que em CPU leva bem mais tempo do que em GPU.

## Estrutura

```
src/textclf/          pacote: dados, folds, encoders, classificadores, experimento, métricas, gráficos
tests/                testes (pytest)
scripts/              verificação independente dos artefatos
data/                 ToLD-BR.csv e seu sha256
artifacts/results/    métricas por fold, predições de validação, resumo e tabelas
images/               figuras
```

Embeddings e modelos ajustados ficam em `artifacts/embeddings/` e `artifacts/models/` e não são versionados.

## Referências

- Leite, J. A.; Silva, D.; Bontcheva, K.; Scarton, C. Toxic Language Detection in Social Media for Brazilian Portuguese: New Dataset and Multilingual Analysis. AACL-IJCNLP 2020, p. 914–924. https://aclanthology.org/2020.aacl-main.91/
- Souza, F.; Nogueira, R.; Lotufo, R. BERTimbau: Pretrained BERT Models for Brazilian Portuguese. BRACIS 2020, p. 403–417.
- Devlin, J.; Chang, M.-W.; Lee, K.; Toutanova, K. BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding. NAACL 2019, p. 4171–4186. https://aclanthology.org/N19-1423/
- Conneau, A. et al. Unsupervised Cross-lingual Representation Learning at Scale. ACL 2020, p. 8440–8451. https://aclanthology.org/2020.acl-main.747/
- Reimers, N.; Gurevych, I. Sentence-BERT: Sentence Embeddings using Siamese BERT-Networks. EMNLP-IJCNLP 2019, p. 3982–3992. https://aclanthology.org/D19-1410/
- Bengio, Y.; Grandvalet, Y. No Unbiased Estimator of the Variance of K-Fold Cross-Validation. JMLR 5, p. 1089–1105, 2004.
- Guia de validação cruzada do scikit-learn: https://scikit-learn.org/stable/modules/cross_validation.html
