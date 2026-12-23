# Moroccan Sign Language (MSL) detection

Sign in front of a webcam and read the meaning in Darija, in real time.

**لغة الإشارة المغربية** · Python · MediaPipe · scikit-learn · MIT license

<img src="docs/preview.jpg" alt="Webcam window: two hands tracked with MediaPipe, and the recognised phrase '2imta tzaditi' written above" width="560">

*The program recognising "2imta tzaditi" (when were you born?).*

## Why

There are few open tools for Moroccan Sign Language. This one started as a final year project, and its goal is to make conversations between deaf and hearing people in Morocco a little easier.

## What it does

- Tracks up to two hands with MediaPipe: 21 points per hand, each with x, y and z.
- Compares the hand position with recorded signs, using a K-Nearest Neighbors model.
- Writes the matching Darija word or phrase on the video.
- Has labels for 60 recordings, 55 of them different, such as `salaaaam 3alaykom`, `shno smitek` and `fin tzaditi`. The full list is in [`movement_labels.py`](movement_labels.py).

## Try it

You need Python 3.9 to 3.12 and a webcam.

```bash
git clone https://github.com/Marouane-elfadli/Moroccan-Sign-Language-MSL-detection.git
cd Moroccan-Sign-Language-MSL-detection
pip install -r requirements.txt
```

The recordings and the trained model are not in the repository yet, so for now you train it with your own signs:

1. Create a folder named `video` and put one short clip per sign in it: `1.mp4`, `2.mp4`, and so on. The number is the key in `movement_labels.py`, where you can write your own labels.
2. Run the scripts in this order:

```bash
python test-data.py      # videos -> hand points (CSV)
python etude-data.py     # CSV -> pickle files, with two plots
python knn-training.py   # trains and saves knn_model.pkl
python temp-reel.py      # opens the webcam, press Esc to quit
```

## How it works

```mermaid
flowchart LR
    A[Video or webcam] --> B[MediaPipe Hands]
    B --> C[63 numbers per hand]
    C --> D[KNN model]
    D --> E[Darija text]
```

## Limits today

This is an early prototype, and there is no measured accuracy yet.

- It looks at one image at a time, so signs that differ only by their movement can be confused.
- Each hand is read separately, not as a pair.
- The position of the hand in the picture matters: stand where you stood when recording.

## Next steps

- [ ] Publish the hand points and a trained model
- [ ] Measure accuracy on people the model has never seen
- [ ] Recognise movement with a sequence model (LSTM)
- [ ] Demo in the browser, with nothing to install

## Help wanted

Do you sign, study MSL, or know someone who does? Corrections to the labels are very welcome: please [open an issue](https://github.com/Marouane-elfadli/Moroccan-Sign-Language-MSL-detection/issues). Code contributions are welcome too.

If you find the project useful, a star helps other people find it.

## License

[MIT](LICENSE), by [Marouane El Fadli](https://github.com/Marouane-elfadli).
