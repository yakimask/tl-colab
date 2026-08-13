# tl-colab

TransformerLens を Google Colab で触るための作業リポジトリ。

## 使い方

1. Colab で `notebooks/00_setup.ipynb` を開く（GitHub から直接開ける）
2. 先頭のセットアップセルを実行する
3. ローカルでコードを直したら、Colab 側はセットアップセルを再実行するだけで反映される

`tl_colab/utils.py` に実験用のヘルパーを置く。ノートブックには極力ロジックを書かない
（ノートブック内のコードはローカルから直せないため）。
