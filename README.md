# Movie Spoiler Detector

A natural language processing project that detects whether a movie review contains spoilers. I used the IMDB Spoiler Dataset from Kaggle, which has user reviews labelled by the reviewers themselves as spoiler or not spoiler.

Dataset: https://www.kaggle.com/rmisra/imdb-spoiler-dataset

## What I did

- Loaded the first 100,000 reviews from IMDB_reviews.json. They cover 230 movies, and about 25% of them are spoilers.
- Explored the data. Spoiler reviews are longer, with an average of 341 words against 231 for normal reviews.
- Split the data by movie using GroupShuffleSplit, so the test movies are completely new to the model. A normal random split would let the model learn movie names and plot words, and the score would look better than it really is.
- Converted the review text to numbers using TF-IDF with single words and word pairs.
- Trained Logistic Regression and a Linear SVM and compared them.
- Added review length as an extra feature to the best model.
- Used class_weight="balanced" because spoilers are only a quarter of the data.

## Results

Scores are on the test set of 20,331 reviews from movies the model never saw. The spoiler class is the one that matters.

Logistic Regression: spoiler precision 0.47, recall 0.57, F1 0.52
Linear SVM: spoiler precision 0.45, recall 0.52, F1 0.48
Logistic Regression with review length: spoiler precision 0.47, recall 0.60, F1 0.53

Overall accuracy was around 73 to 74%. I did not use it as the main score, because a model that always says "no spoiler" would already get about 75%.

The final model is Logistic Regression with review length. It finds 60% of real spoilers.

## What I found

- Explicit warnings like "spoiler alert" and "spoilers ahead" are the strongest signals.
- Plot event words such as dies, killed, death, ending and kills also point to spoilers.
- Opinion words such as superb, special and humour point to non-spoilers.
- The word "spoil" points to non-spoiler, because reviewers write things like "I won't spoil it".
- On my own test sentences, the model gave very low scores to clean reviews (0.03 and 0.06) and high scores to reviews with plot reveals (0.9 and 1.0).

## Limitations

- The labels come from reviewers tagging their own reviews, so some labels are wrong.
- Word-based features cannot understand the plot, so spoilers written in neutral words can be missed.
- I used 100,000 of the reviews to keep training fast on a laptop.

## Tools used

Python, pandas, scikit-learn, seaborn, matplotlib, Jupyter Notebook

## How to run

Download IMDB_reviews.json from the Kaggle link above. The file is 908 MB, so it is not included in this repo. Open spoiler_detector.ipynb in Jupyter, change the file path in the first cell to where you saved the file, and run all the cells.

## What I want to improve

Try a transformer model like DistilBERT, which understands context better than word counts, and build a small web app where you can paste a review and see the spoiler score.
