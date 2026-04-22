#!/usr/bin/env python3
# -*- coding:utf-8 -*-

import argparse
import pathlib

import numpy as np
from keras.models import load_model
from keras.utils import img_to_array, load_img


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="path of trained model")
    parser.add_argument("--data", required=True, help="path of image dataset directory")
    parser.add_argument("--input", required=True, help="path of input image")
    return parser.parse_args()


def main(opts):
    data_path = pathlib.Path(opts.data)
    classes = sorted([d.name for d in data_path.iterdir() if d.is_dir()])
    if not classes:
        raise ValueError("no class directories found under --data")

    model = load_model(opts.model)
    img = load_img(opts.input, target_size=(32, 32))
    x = img_to_array(img).astype("float32") / 255.0
    x = np.expand_dims(x, axis=0)

    pred = model.predict(x, verbose=0)[0]
    top_index = int(np.argmax(pred))
    print("predicted_class={}".format(classes[top_index]))
    for i, class_name in enumerate(classes):
        print("{}={:.6f}".format(class_name, float(pred[i])))


if __name__ == "__main__":
    main(parse_args())
