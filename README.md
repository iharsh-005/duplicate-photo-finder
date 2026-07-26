# Duplicate Photo Finder

A Python tool that finds exact and near-duplicate photos using MD5 hashing and perceptual hashing via OpenCV.

## Install
pip install Pillow opencv-python

## Usage
python duplicate_photo_finder.py /path/to/photos
python duplicate_photo_finder.py /path/to/photos --move-to ~/Duplicates
python duplicate_photo_finder.py /path/to/photos --delete
