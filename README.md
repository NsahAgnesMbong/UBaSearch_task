# UBaSearch

A Mini Search Engine developed for the Information Retrieval course at the University of Bamenda.

## Overview

UBaSearch is an information retrieval system developed using Python. It processes the Cranfield document collection and supports Boolean searching, phrase searching and ranked retrieval.

## Features

- Text preprocessing
- Inverted indexing
- Boolean retrieval
- Phrase retrieval
- TF-IDF ranking
- Cosine similarity
- BM25 ranking
- Search evaluation
- Query expansion
- Search interface

## Technologies

- Python 3
- NumPy
- NLTK
- Flask
- Pytest

## Dataset

The system uses the Cranfield collection.

Obtain the following files from the university LMS:

- cran.all.1400
- cran.qry
- cranqrel

Place all three files inside the data directory.

## Installation

1. Clone this repository.
2. Create and activate a Python virtual environment.
3. Install dependencies:

   pip install -r requirements.txt

4. Place the Cranfield files inside data/.
5. Follow the build and execution instructions.

## Project Structure

src/ contains the main system modules.
data/ contains the original dataset.
saved_index/ contains the generated index.
results/ contains evaluation outputs.
tests/ contains automated tests.

## Academic Project

University of Bamenda
Department of Computer Engineering
Information Retrieval – 2026/2027
