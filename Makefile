all: build
# PREDICT_IMAGE ?= data/image/man/angry_fukureru_boy.png
PREDICT_IMAGE ?= data/image/woman/hime_takabisya_laugh.png

build:
	@docker build -t bokeneko/gihyo-201812 --force-rm=true .

image-classify:
	@mkdir -p result
	@docker run --rm -v `pwd`:/mnt/local -w=/mnt/local \
		bokeneko/gihyo-201812 \
		python3 script/image_classify.py --data=data/image --result=result/image_model.h5

download-image:
	@mkdir -p data/image
	@docker run --rm -v `pwd`:/mnt/local -w=/mnt/local/data \
		bokeneko/gihyo-201812 \
		sh -c "python3 download_image.py *.csv"

image-predict:
	@docker run --rm -v `pwd`:/mnt/local -w=/mnt/local \
		bokeneko/gihyo-201812 \
		python3 script/predict_image.py \
			--model=result/image_model.h5 \
			--data=data/image \
			--input=$(PREDICT_IMAGE)
