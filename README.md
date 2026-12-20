# taste-map

料理の新しいアイデアを、機械学習でクリエイティブに探す。

![抹茶からブルーチーズまでの道を出した、味の地図の画面](images/map.png)

## 何をしているか

食材どうしの「一緒に使われやすさ」を機械学習で覚えさせ、食材を1枚の地図に並べました。

世界のレシピのデータには、山椒やみょうがのような日本の食材がほとんど入っていません。そこで、農林水産省「うちの郷土料理」の1,351品を重ねて、穴を埋めています。

それでも残る穴は、自分で食べて言葉にし、地図に書き足していく予定です。

## 使っている機械学習

1. **つながりを1つにする** … 世界のレシピ、郷土料理、香りの成分の3つのつながりを、1つの網にします。

   ![しょうがのまわりの、3種類のつながり](images/process_1.png)

2. **網の上を歩く** … 食材から食材へ、つながりをたどって何度も歩きます。郷土料理のつながりを優先し、郷土料理での証拠が少ない食材では、世界のデータも歩きやすくしています。

   ![しょうがから歩いた、本物の道](images/process_2.png)

3. **近くに出てくる食材を覚える** … 歩いた道で近くに出てくる食材どうしが、近い数字の並び（64個）になるよう学習します。5回学習して合わせ、偶然のぶれを減らしています。

   ![近くに出た食材どうしの数字を近づける様子と、4つの食材の64個の数字](images/process_3.png)

4. **あいだを歩く** … 2つの食材の数字のあいだを少しずつ動き、そのつど一番近い食材を選んで道にします。

   ![しそからバジルまで、あいだを歩いた道](images/process_4.png)

5. **平面に描く** … 64個の数字を、画面に描けるよう2つにまとめます。位置はおおよそです。

   ![食材の地図](images/process_5.png)


### くわしく

| すること | 方法 | 道具 |
|---|---|---|
| 食材を数字の並びにする | node2vec と同じ考え方（ランダムウォーク + skip-gram + negative sampling）。3種類のつながりを重みをつけて歩く | PyTorch |
| 郷土料理の組み合わせの強さ | NPMI（一緒に使われる度合い） | Python |
| 2つの食材のあいだを歩く | 球面補間（SLERP）と、コサイン類似度で一番近い食材を選ぶ | ブラウザの JavaScript |
| 地図に描く | UMAP で2次元にする | umap-learn |
| 確かめる | 郷土料理の2割を隠し、料理から抜いた食材を当てる | `experiments/01_map/` |

### 数式とアーキテクチャ

下の図と式は、`scripts/04_train_map.py`（学習）と `scripts/05_build_page.py`（地図）、`app/template.html`（道）の中身をそのまま書いたものです。

```mermaid
flowchart TB
  A[FlavorGraph<br>食材どうし 111,355本] --> G
  B[郷土料理 1,351品<br>NPMI 2,516本] --> G
  C[FlavorGraph<br>食材と香りの成分 35,775本] --> G
  G[3層のグラフ<br>8,461点] --> W[重みつき<br>ランダムウォーク]
  W --> S[skip-gram +<br>negative sampling<br>64次元]
  S -->|5回学習して<br>つなげる| E[320次元の<br>食材ベクトル]
  E --> L[SLERP<br>あいだの道]
  E --> U[UMAP<br>2次元の地図]
```

**1. つながりを1つにする**

郷土料理で一緒に使われる度合い（NPMI）。$`k`$：両方を使う料理の数、$`c_a, c_b`$：それぞれを使う料理の数、$`N`$：料理の数。

$$\mathrm{NPMI}(a,b)=\frac{\log \dfrac{k\,N}{c_a\,c_b}}{-\log \dfrac{k}{N}}$$

$`k \ge 2`$ かつ $`\mathrm{NPMI}>0`$ の組だけを、つながりの重み $`w_{\mathrm{jp}}(a,b)`$ にする。世界のレシピと香りの成分は、FlavorGraph の score をそのまま重みにする（0 のときは 0.1）。

**2. 網の上を歩く**

いまの食材 $`v`$ から、まずどのつながり（層 $`\ell`$）を通るかを選ぶ。

$$P(\ell \mid v)\ \propto\ \lambda_\ell\cdot \mathbb{1}[\deg_\ell(v)>0]\cdot g_\ell(v),\qquad g_{\mathrm{jp}}(v)=\frac{\deg_{\mathrm{jp}}(v)}{\deg_{\mathrm{jp}}(v)+60},\quad g_{\mathrm{world}}=g_{\mathrm{chem}}=1$$

$`\lambda_{\mathrm{world}}=0.1,\ \lambda_{\mathrm{jp}}=1.0,\ \lambda_{\mathrm{chem}}=0.03`$。次に、その層の重みに比例して次の食材 $`u`$ を選ぶ。

$$P(u \mid v,\ell)=\frac{w_\ell(v,u)}{\sum_{u'} w_\ell(v,u')}$$

1本の道は24歩。1回の学習（epoch）で、全部の食材から10本ずつ、郷土料理につながる食材からはさらに40本ずつ歩く。1つ前の食材だけを見て次を決める（node2vec で $`p=q=1`$ にあたる）。

**3. 近くに出てくる食材を覚える**

道の上で前後2歩以内に出た組 $`(c,o)`$ について、食材の表 $`\mathbf{v}`$ と文脈の表 $`\mathbf{u}`$（どちらも 8,461×64）を学習する。$`\sigma`$ はシグモイド関数。

$$\mathcal{L}=-\log\sigma(\mathbf{v}_c^{\top}\mathbf{u}_o)-\sum_{k=1}^{8}\log\sigma(-\mathbf{v}_c^{\top}\mathbf{u}_{n_k}),\qquad n_k\sim P_n(x)\propto f(x)^{0.75}$$

$`f(x)`$ は道に出てきた回数。Adam、学習率 0.01 から直線で下げる、バッチ 32,768、10 epoch。
5回（seed 0〜4）学習し、それぞれ平均を引いて長さを1にそろえてから、つなげて320次元にする。

$$\tilde{\mathbf{x}}=\frac{\mathbf{x}-\bar{\mathbf{x}}}{\lVert \mathbf{x}-\bar{\mathbf{x}}\rVert},\qquad \mathbf{e}=[\tilde{\mathbf{x}}^{(0)};\dots;\tilde{\mathbf{x}}^{(4)}]\in\mathbb{R}^{320}$$

2つの食材の近さは、コサイン類似度 $`\cos(a,b)=\hat{\mathbf{e}}_a^{\top}\hat{\mathbf{e}}_b`$。

**4. あいだを歩く**

$`\theta=\arccos(\hat{\mathbf{e}}_a^{\top}\hat{\mathbf{e}}_b)`$ として、

$$\mathbf{p}(t)=\frac{\sin((1-t)\theta)}{\sin\theta}\,\hat{\mathbf{e}}_a+\frac{\sin(t\theta)}{\sin\theta}\,\hat{\mathbf{e}}_b,\qquad t=\frac{k}{n+1}\ (k=1,\dots,n)$$

それぞれの $`\mathbf{p}(t)`$ に一番近い食材を、まだ道に出ていないものから選ぶ。紹介ページでは $`n=5`$。

**5. 平面に描く**

UMAP（n_neighbors=12, min_dist=0.35, metric=cosine, random_state=7）で320次元を2次元にし、0〜1 におさめる。

**確かめ方**

隠した料理から食材を1つ抜き、残りの食材 $`R`$ との近さの平均で、郷土料理の全食材に順位をつける。

$$s(x)=\frac{1}{|R|}\sum_{r\in R}\cos(x,r)$$


**学習の回数と学習曲線**

![学習曲線：損失、当てる力、安定性の1周ごとの変化](experiments/02_runs/fig1.png)

![学習を1・2・3・5・10回やり直して合わせたときの、安定性と当てる力](experiments/02_runs/fig2.png)

損失は3周目でほぼ下がりきり、当てる力も5周目ごろから横ばいになる。やり直す回数を増やすと安定性は上がる（1回 82%、5回 91%、10回 93%）が、当てる力はほとんど変わらない（珍しい食材の順位 29位 → 28位 → 27位）。5回にしているのは、伸びが小さくなり始めるところだから。くわしくは `experiments/02_runs/`。

## 何ができるか

`app/map.html` をブラウザで開くと、次のことができます。

- **2つの食材のあいだを歩く** … たとえば「抹茶」から「ブルーチーズ」へ。途中に、卵黄、クリームチーズなどが出てきます。
- **食材の近所を見る** … 近い食材と、それが一緒に入っている郷土料理（農水省のページへのリンク付き）。
- **すき間を見つける** … 地図の上では近いのに、データの中ではまだ一緒に使われていない食材。

## 気をつけること

- 地図で近いことは、おいしいことの保証ではありません。試すきっかけとして使ってください。
- 組み合わせを当てる力は、単純な集計表と同じくらいです。
- 郷土料理のデータなので、現代の家庭料理や外食、お菓子は少なめです。

## これから

1. 気になった道を1つ選んで、実際に作って食べる
2. 味を [味の記録](data/tasting/tasting_log.csv) に書く
3. その記録を地図に足して、提案がどう変わるかを見る

## 使い方

- 地図を見るだけ: `app/map.html` をダウンロードしてブラウザで開く
- 作り直す: 下の手順（FlavorGraph の3ファイルを `data/raw/flavorgraph/` に置いてから）

```bash
uv venv --python 3.13 .venv && uv pip install --python .venv/bin/python -r requirements.txt
python3 scripts/01_fetch_maff.py && python3 scripts/03_build_jp.py
.venv/bin/python scripts/04_train_map.py
.venv/bin/python scripts/05_build_page.py
```

## フォルダの中身

| 場所 | 中身 |
|---|---|
| `app/map.html` | 味の地図の画面 |
| `data/` | 加工したデータと出典（`data/README.md`） |
| `experiments/01_map/` | 地図の作り方と精度 |
| `experiments/02_runs/` | 学習の回数と学習曲線 |
| `scripts/` | データを集めて地図を作るコード |

## ライセンス

コードは MIT。データはそれぞれの元の条件に従う（`data/README.md`）。『卵百珍』の表は CC BY-SA 4.0。

## 出典

「うちの郷土料理」（農林水産省）を加工して作成。FlavorGraph（Apache-2.0）。『江戸料理レシピデータセット』（CODH作成）『日本古典籍データセット』（国文研所蔵）を翻案。
