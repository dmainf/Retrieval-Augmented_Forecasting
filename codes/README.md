# Retrieval-Augmented Forecasting with Chronos-2

凍結した Chronos-2 に，過去の窓（事例）を渡して予測する．論文の骨組みは `docs/paper.html`，研究の経緯は `docs/raf-note.html`．

提案手法は `--select proposed --heads auto` で走る（`--select` と `--heads` 以外の既定は提案手法の値）．選択ヘッドはデータごとに `heads.py --head-weights exact` で val から選び，`--heads auto` は同じ履歴と事例の文脈で選んだ結果（既定なら `runs/heads/<データ>_val_exact_sl128_h1024.json`）を読む．

- (A) 事例を共変量の行として並列に置き，group attention で読ませる（`--fusion parallel`）
- (B) 最初の予測パッチの列だけ，クエリから事例を隠す（`--hide P1`）
- (C) 選択ヘッド 3 つの attention weight で事例を選ぶ（`--select proposed --heads auto`）
- (D) 候補ごとに key を前計算し，クエリごとに train の窓から引いた候補 2048 件から 128 件を選ぶ（`--head-weights precompute --candidates 2048 --top-k 128`）
- (E) attention weight を v 前項の大きさで割って選ぶ（`--value-score avpre`）

## 構成

| ファイル | 役割 |
|---|---|
| `codes/dataset.py` | parquet の読み込み，train/val/test の分割（Informer と同じ境目），窓の切り出し |
| `codes/chronos2.py` | Chronos-2 の forward．並列と連結，隠す列，ヘッドの q・k・v と重みの取り出し．`python3 codes/chronos2.py` で本体との一致を確かめる |
| `codes/selection.py` | 候補の引き方と選び方（ランダム，文脈照合，予測対象で選ぶ，ヘッドの重み，続きを隠して流した q・k・v を使う点数） |
| `codes/run.py` | 入口．予測と正解を `<出力先>/<名前>.parquet` に縦長で保存（1 行＝チャネル×クエリ×予測の何点目 `h`．列は `date` `true` `q0.1`〜`q0.9` など） |
| `codes/heads.py` | 選択ヘッドを val で選ぶ（test は使わない） |
| `codes/provenance.py` | 結果を作ったコードのコミット，ライブラリの版，モデルの revision，データの sha256 を `_args.json` に書く |
| `codes/evaluate.py` | MSE・MAE・分位点損失（QL）．各チャネルを train の標準偏差で割ってチャネルで平均する．`--compare` で手法どうしの差を標準誤差つきで，`--picks` で選んだ事例を予測対象で選んだ事例と比べる |
| `codes/contrib.py` | 選んだ事例の寄与を前項と変化項に分けて調べる（(E) の解析，val） |

## 準備

```bash
pip3 install "chronos-forecasting>=2.0" pandas pyarrow einops
```

`Datasets/_parquet/<dataset>.parquet`（`date` 列＋各チャネル）を置く．

## 実行

```bash
python3 codes/heads.py --dataset ETTh1 --head-weights exact          # → runs/heads/ETTh1_val_exact_sl128_h1024.json
python3 codes/run.py --eval-split test --output-dir runs/main         # 参照なし
python3 codes/run.py --eval-split test --output-dir runs/main --select proposed --heads auto
python3 codes/run.py --eval-split test --output-dir runs/main --select proposed --heads auto --value-score avpre
python3 codes/run.py --eval-split test --output-dir runs/main --select ctx --fusion concat --top-k 10 --candidates 0
python3 codes/evaluate.py runs/main/*_test_*.parquet
```

**途中から再開する，2 つのプロセスで分ける**：各チャネルのクエリを約 200 件ずつの塊（予測のバッチの倍数）に分け，塊が終わるたびに `<名前>.parts/` に保存する．同じ引数で流し直すと，終わった塊を飛ばして続きから流す．同じ引数で `--device mps` と `--device cpu --threads 6` を同時に流すと，塊を早い者勝ちで分け合い（GPU だけより約 1.6 倍速い），最後に終わったほうが `<名前>.parquet` にまとめる．どの塊をどちらで流したかは `_args.json` の `channel_runs` に，実行環境は `provenance` に残る．mps と cpu で分けた結果と mps だけの結果の差は最大 1.3e-5．

## 結果の名前

`<データ>_<split>_<手法>[_<条件>...]`（＋ `_selected.parquet`，`_args.json`）．小文字で，項目は `_`，項目の中は `-` でつなぐ．

- 手法：`none`，`random`，`ctx`（文脈照合），`oracle`（予測対象で選ぶ．診断），`proposed`（(A)〜(D)），`proposed-e`（(A)〜(E)），`proposed-<点数>`（ほかの `--value-score`）．連結なら頭に `concat-` が付く．
- 条件：基準と違うものだけ付く．基準は既定と同じだが，履歴・事例の文脈・K だけは 2026-12-03 に既定を変える前の値（512，512，256）のままにしてある（それまでの結果の名前の意味を変えないため）．なので既定で流すと `_k128_sl128_h1024` が付く．ヘッドのファイル名も同じ基準で `_sl`・`_h` が付く．`k10`（K），`m1024`・`mall`（候補の数，全窓），`nohide`・`hide-p1-c1`，`exact`（重みを正確に取る），`sl`・`db`・`s`（文脈の長さ，窓の間隔，seed），`pl`・`h`・`es`（予測の長さ，履歴，起点の間隔），`selonly`，`ch-...`（チャネルを絞ったとき），`--tag` の値．
- ヘッドは名前に入れない（`_args.json` に残る）．

## 引数

| 引数 | 既定 | 意味 |
|---|---|---|
| `--select` | `none` | `none`：参照なし．`random`：候補の最初の K 件．`ctx`：クエリの直近 `--seq-len` 時点と窓の文脈を，それぞれ自分の平均と標準偏差で標準化したユークリッド距離が近い順．`oracle`：予測対象と窓の続きで同じように選ぶ（診断）．`proposed`：選択ヘッドの attention weight |
| `--fusion` | `parallel` | `parallel`：事例を共変量の行に．`concat`：事例を履歴の前に時間方向につなぎ，あいだに欠測を 1 パッチ空ける（履歴 512・事例 576 時点なら 12 件まで） |
| `--top-k` | `128` | 事例の数 K |
| `--candidates` | `2048` | クエリごとにランダムに引く候補の数．`0` は使える全窓．どの選び方もこの中から選ぶ |
| `--hide` | `P1` | クエリが事例を読まない列．`P1`〜`P4` は予測パッチ，`C1` は文脈の最後のパッチ，`REG`．`""` で隠さない．連結では隠さない |
| `--heads` | なし（`proposed` では必須） | `auto`：同じ履歴と事例の文脈で選んだ `runs/heads/<データ>_val_exact[_sl<S>][_h<L>].json` のヘッド．または `L12H1,L11H10,L10H12` のように並べる（第何層の何番目か，1 から数える） |
| `--head-weights` | `precompute` | `precompute`：各行を単独で通して key を前計算する．`exact`：クエリと候補をまとめて通す（候補 2048 件はメモリに載らない） |
| `--value-score` | `none` | `proposed` で，候補を続きを隠しても通し，q，k，v を「全体・前項・変化項」で使う（`precompute` のみ）．`avpre` が (E)：qk ÷ ‖(v~ − v₀)W_O‖．ほかの点数の式は `selection.py` の `head_terms` |
| `--history` / `--seq-len` / `--pred-len` | `1024` / `128` / `64` | クエリの履歴，事例の文脈，予測の長さ（L，S，K の既定は 2026-12-03 に 512，512，256 から変更．`runs/grid` の test で ETT の 4 つに共通して最もよかった値） |
| `--eval-stride` | `10` | 起点の間隔（5 データの test で，手法どうしの差とブロックブートストラップの標準誤差が 5 時点おきとほぼ同じ．2026-11-30 に 5 から変更） |
| `--seed` | `42` | 候補を引く乱数の種 |
| `--device` | `mps` | `mps` か `cpu` |
| `--output-dir` | `./runs` | 出力先．実験ごとに `runs/<実験>/` を指定する |
| `--tag` | なし | 名前の末尾に付ける |

前計算した key と value は `runs/cache/` に保存し，次の実行で読み直す．
