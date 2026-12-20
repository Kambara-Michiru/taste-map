# データの出どころと使い方（2026-12-17 取得）

| 元データ | 集めたもの | 条件 | 置き場所 |
|---|---|---|---|
| [FlavorGraph](https://github.com/lamypark/FlavorGraph) | 食材6,653、つながり147,179 | Apache-2.0 | `raw/flavorgraph/` |
| [うちの郷土料理](https://www.maff.go.jp/j/keikaku/syokubunka/k_ryouri/index.html)（農林水産省） | 47都道府県の1,365品。うち材料あり1,351品 | [公共データ利用規約 第1.0版に準拠](https://www.maff.go.jp/j/use/link.html) | `raw/maff_html/`、`processed/maff_*.csv` |
| [江戸料理レシピデータセット](http://codh.rois.ac.jp/edo-cooking/)（CODH） | 『卵百珍』107品の食材・調味料・調理法 | CC BY-SA 4.0 | `processed/edo_tamago.csv` |

## 公開するときに書く出典
- 出典:「うちの郷土料理」（農林水産省）（https://www.maff.go.jp/j/keikaku/syokubunka/k_ryouri/index.html）を加工して作成
- 『江戸料理レシピデータセット』（CODH作成）『日本古典籍データセット』（国文研所蔵）を翻案

郷土料理の写真と作り方の文章は、第三者の権利がありうるので表に入れていない。`raw/` はページの控えで、git にも入れず、公開しない。

## 表
- `processed/maff_dishes.csv` … 料理、都道府県、食材の数、URL（レシピ提供者の名前は入れていない。元のページで読める）
- `processed/maff_ingredients.csv` … 料理 × 食材（元の表記 raw と、そろえた名前 name）
- `processed/jp_ingredient_counts.csv` … 食材ごとの料理数
- `processed/jp_pairs.csv` … 2品以上で一緒に使われた組み合わせと強さ（NPMI）
- `processed/bridge_jp_flavorgraph.csv` … 日本語の食材と FlavorGraph の対応
- `aliases.txt` … 表記をそろえる対応表。**Claude が作った**ので、違和感があれば直す
- `tasting/` … 自分の味の記録

## 作り直す
```bash
python3 scripts/01_fetch_maff.py
python3 scripts/02_fetch_edo.py
python3 scripts/03_build_jp.py
```
FlavorGraph の3ファイルは GitHub の `input/` から手で置いた。

## 知っておくこと
- 対応表は、醤油の濃口と薄口、ゆずの実と皮などを1つにまとめている。細かい違いを見たいときは分ける。
- 「A または B」と書かれた材料は A だけを数えている。
- 食材1,575種のうち、2品以上に出るのは308種。残りはめずらしい食材か、まだそろっていない表記。
- 郷土料理なので、抹茶の菓子や現代の家庭料理、外食は少ない。
- つながりの数は、FlavorGraph と郷土料理で数え方が違う。多い少ないを直接くらべない。
