# -*- coding:utf-8 -*-

from keras.layers import Activation, Conv2D, Dense, Flatten, MaxPooling2D
from keras.models import Sequential
from keras.preprocessing.image import ImageDataGenerator

import pathlib


def create_model(class_count):
    """CNN モデルを構築して返す。

    畳み込み層（Conv2D）で画像の局所的な特徴を抽出し、
    プーリング層（MaxPooling2D）で空間サイズを圧縮、
    最後に全結合層（Dense）でクラス分類を行う典型的な CNN 構造。

    Args:
        class_count: 分類するクラスの数（例: man/woman なら 2）
    """
    # Sequential モデル：層を上から順番に積み重ねるシンプルな構造
    model = Sequential()

    # ── 第1畳み込みブロック ──────────────────────────────────────────
    # 3×3 のフィルタ（カーネル）を 64 枚使って画像をスキャンし、
    # エッジや色のグラデーションといった「低レベルな特徴」を検出する。
    # input_shape=(32, 32, 3) は入力画像のサイズを表す。
    #   - 32, 32 : 縦 32 ピクセル × 横 32 ピクセル
    #   - 3      : チャンネル数（channel）
    #
    # 【チャンネルとは】
    # 画像を構成する「層（レイヤー）」の数のこと。
    #   グレースケール … チャンネル数 1（明暗のみ）
    #   RGB カラー    … チャンネル数 3（赤・緑・青）
    #   RGBA          … チャンネル数 4（赤・緑・青・透明度）
    # 今回のイラスト画像は RGB カラーなのでチャンネル数は 3。
    #
    # activation="relu" は負の値を 0 に切り捨てる活性化関数で、学習を安定させる。
    model.add(Conv2D(64, (3, 3), activation="relu", input_shape=(32, 32, 3)))

    # 2×2 の領域の中で最大値だけを残し、特徴マップを縦横それぞれ 1/2 に縮小する。
    # これにより計算量が減るとともに、画像内での位置ずれに対して頑健になる。
    model.add(MaxPooling2D(pool_size=(2, 2)))

    # ── 第2畳み込みブロック ──────────────────────────────────────────
    # フィルタ数を 128 枚に増やして、より複雑で抽象的な特徴（形状・模様など）を学習する。
    # 第1ブロックで縮小済みの特徴マップに対してさらに畳み込みを行う。
    model.add(Conv2D(128, (3, 3), activation="relu"))

    # 再度 2×2 のプーリングで特徴マップを圧縮する。
    model.add(MaxPooling2D(pool_size=(2, 2)))

    # ── 全結合ブロック ───────────────────────────────────────────────
    # 2次元の特徴マップを 1次元のベクトルに変換する。
    # これにより、後続の全結合層（Dense）に入力できるようになる。
    model.add(Flatten())

    # 128 個のニューロンを持つ全結合層で、画像から抽出した特徴を統合・変換する。
    model.add(Dense(128, activation="relu"))

    # 出力層：クラス数分のニューロンを持ち、各クラスに属する確率を出力する。
    # softmax はすべての出力の合計が 1 になるように正規化するため、確率として解釈できる。
    model.add(Dense(class_count, activation="softmax"))

    return model


def main(opts):
    # ── モデル生成 ───────────────────────────────────────────────────
    data_path = pathlib.Path(opts.data)

    # データディレクトリ直下のサブフォルダ一覧をクラスとして扱う。
    # 例: data/image/man/ と data/image/woman/ があれば cls の長さは 2 になる。
    cls = [d for d in data_path.iterdir() if d.is_dir()]
    print(cls)

    # クラス数をモデルに渡し、出力層のニューロン数を動的に決定する。
    model = create_model(len(cls))

    # モデルをコンパイル（学習の設定を確定）する。
    # - optimizer='adam'  : 学習率を自動調整する高性能な最適化アルゴリズム
    # - loss='categorical_crossentropy' : 多クラス分類で使われる損失関数
    # - metrics=['accuracy'] : 学習中に精度を表示する
    model.compile(optimizer='adam',
            loss='categorical_crossentropy',
            metrics=['accuracy'])

    # ── データセット準備 ─────────────────────────────────────────────
    # ImageDataGenerator はリアルタイムでデータ拡張（augmentation）を行うジェネレータ。
    # 訓練データに人工的なバリエーションを加えることで、過学習を防ぐ効果がある。
    image_gen = ImageDataGenerator(
            rescale=1./255,          # ピクセル値を [0, 255] → [0, 1] に正規化
            rotation_range=20,       # ±20° の範囲でランダムに回転
            width_shift_range=0.2,   # 横方向に最大 20% ランダムにシフト
            height_shift_range=0.2,  # 縦方向に最大 20% ランダムにシフト
            horizontal_flip=True,    # 左右反転をランダムに適用
            vertical_flip=True,      # 上下反転をランダムに適用
            validation_split=0.3)    # データ全体の 30% を検証用として確保

    # flow_from_directory はフォルダ構造からラベルを自動取得し、バッチを逐次生成する。
    # subset='training' で訓練用の 70% だけを使う。target_size で 32×32 にリサイズ。
    train_generator = image_gen.flow_from_directory(
            opts.data, target_size=(32, 32), batch_size=16, subset='training')

    # subset='validation' で検証用の 30% を使う。
    test_generator = image_gen.flow_from_directory(
            opts.data, target_size=(32, 32), batch_size=16, subset='validation')

    # ── 学習 & 評価 ──────────────────────────────────────────────────
    # model.fit でモデルを訓練する。
    # - steps_per_epoch : 1エポックあたりのバッチ数（= 訓練データ件数 / batch_size）
    # - epochs=5        : データセット全体を 5 回繰り返して学習する
    # - validation_data : 各エポック終了後に検証データで精度を評価する
    model.fit(
            train_generator,
            steps_per_epoch=len(train_generator),
            epochs=5,
            validation_data=test_generator,
            validation_steps=len(test_generator))

    # ── モデル保存 ───────────────────────────────────────────────────
    # 学習済みモデルを HDF5 形式（.h5）で保存する。
    # 保存したモデルは後から keras.models.load_model() で読み込んで推論に使える。
    model.save(opts.result)


def parse_args():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', required=True, help='path of image dataset')
    parser.add_argument('--result', required=True, help='path for result model data')
    return parser.parse_args()


if __name__ == "__main__":
    main(parse_args())
