# gihyo 2018-12 code

技術評論社でのCNNの記事の再掲載にあたって、コードの動作検証用に作成
以下の二つのコードが対象

- image_classify.py
- char_cnn.py

## 1. 目次

- [1. 目次](#1-目次)
- [2. 前提](#2-前提)
- [3. HOW TO USE](#3-how-to-use)
  - [3.1. 準備](#31-準備)
  - [3.2. 画像データ](#32-画像データ)
  - [3.3. 画像分類](#33-画像分類)
  - [3.4. 画像推論（1枚）](#34-画像推論1枚)
  - [3.5. よくある失敗と対処](#35-よくある失敗と対処)
  - [3.6. テキスト分類](#36-テキスト分類)
    - [3.6.1. テキストデータ](#361-テキストデータ)

## 2. 前提

dockerが既にシステムにインストールされて実行可能であること。

## 3. HOW TO USE

実行順序（画像分類〜推論）は以下を推奨。

1. `make`
2. `make download-image`
3. `make image-classify`
4. `make image-predict`

### 3.1. 準備

まずは以下のコマンドで機械学習実行用のdocker imageを作成する。

```
$ make
```

### 3.2. 画像データ

以下を実行すると画像データをダウンロードする。

```
$ make download-image
```

このコマンドはいらすとやの男性画像・女性画像を取得して保存する。
他のデータを利用したい場合は各自で用意すること。

### 3.3. 画像分類

`make download-image` で `data/image` 以下に画像を準備した後、以下を実行

```
$ make image-classify
```

学習・テストが実行され、結果の学習済みモデルが`result/image_model.h5`として保存される。

### 3.4. 画像推論（1枚）

学習済みモデルで1枚の画像を推論する。

```
$ make image-predict
```

別の画像で推論したい場合は、`PREDICT_IMAGE`を指定する。

```
$ make image-predict PREDICT_IMAGE=data/image/woman/hime_takabisya_laugh.png
```

### 3.5. よくある失敗と対処

- `docker: permission denied`  
  Docker実行権限を確認（Docker Desktop起動、ユーザー権限）。
- `Sequence has length 0`  
  `data/image`配下にクラスディレクトリと画像が無い。`make download-image`を先に実行。
- `input ran out of data`  
  データ件数に対して学習ステップが過大。現行コードではデータ件数に合わせて実行される。

### 3.6. テキスト分類

`data/text`以下に学習・テスト用のテキストを保存して以下のコマンドを実行

```
$ make text-classify
```

学習・テストが実行され、結果の学習済みモデルが`result/text_model.h5`として保存される。

#### 3.6.1. テキストデータ

事前に太宰治の「人間失格」と夏目漱石の「こころ」を青空文庫から落としてきたものを保存してある。
学習を実行すると文章が太宰治っぽいか夏目漱石っぽいかを学習することになる。
他のデータを利用したい場合は各自で用意すること。
