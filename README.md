# Topic-Modelling-Review-Summarization-for-Customer-Feedback
from google.colab import files
files.upload()  # Upload kaggle.json here

///

!mkdir -p ~/.kaggle
!cp kaggle.json ~/.kaggle/
!chmod 600 ~/.kaggle/kaggle.json

///

!kaggle datasets files -d snap/amazon-fine-food-reviews

///

!kaggle datasets download -d snap/amazon-fine-food-reviews --unzip

///

import pandas as pd
# Load the dataset
df = pd.read_csv("Reviews.csv")
# Preview
df.head()

///

# Keep only the 'Text' column
df = df[['Text']]
df.dropna(inplace=True)
df.drop_duplicates(inplace=True)
# Keep reviews longer than 30 characters
df = df[df['Text'].str.len() > 30]
df.reset_index(drop=True, inplace=True)
df.head()

///

import re
import nltk
nltk.download('stopwords')
nltk.download('punkt')
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

///

stop_words = set(stopwords.words('english'))
def clean_text(text):
    # Lowercase
    text = text.lower()
    # Remove punctuation and digits
    text = re.sub(r'[^a-z\s]', '', text)
    # Tokenize
    tokens = word_tokenize(text)
    # Remove stopwords
    tokens = [word for word in tokens if word not in stop_words and len(word) > 2]
    return " ".join(tokens)

    ///

# Confirm your dataset is already loaded
print(df.columns)  # should include 'Text'

///

import nltk
nltk.download('punkt')
nltk.download('punkt_tab')  # Force fetch the missing file

///

import nltk
nltk.download('punkt')  # Redownload tokenizer models
nltk.download('averaged_perceptron_tagger')  # Sometimes helps
nltk.download('wordnet')  # For lemmatization (if needed)
nltk.download('omw-1.4')  # Related dependency

///

print(f"Total Rows: {len(df)}")

///

df_sample = df.sample(1000, random_state=1)
df_sample['cleaned_text'] = df_sample['Text'].apply(clean_text)

///

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = text.split()  # Fast alternative
    tokens = [word for word in tokens if word not in stopwords.words('english') and len(word) > 2]
    return " ".join(tokens)

///

import re
import string
import nltk
from nltk.corpus import stopwords
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))
# Optimized cleaning function
def clean_text_fast(text):
    text = str(text).lower()
    text = re.sub(r'\d+', '', text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    tokens = re.findall(r'\b\w+\b', text)
    tokens = [word for word in tokens if word not in stop_words]
    return ' '.join(tokens)
# Apply cleaning
df['cleaned_text'] = df['Text'].apply(clean_text_fast)
# Preview
df[['Text', 'cleaned_text']].head()

///

from sklearn.feature_extraction.text import CountVectorizer
vectorizer = CountVectorizer(max_df=0.95, min_df=2, stop_words='english')
doc_term_matrix = vectorizer.fit_transform(df['cleaned_text'])
print("Document-Term Matrix Shape:", doc_term_matrix.shape)

///

!pip install gensim

///

import gensim
from gensim import corpora

///

# Tokenize the cleaned text column
df['tokens'] = df['cleaned_text'].apply(lambda x: x.split())

///

# Create dictionary
dictionary = corpora.Dictionary(df['tokens'])
# Create corpus
corpus = [dictionary.doc2bow(text) for text in df['tokens']]

///

sample_df = df.sample(1000, random_state=42)
sample_dictionary = corpora.Dictionary(sample_df['tokens'])
sample_dictionary.filter_extremes(no_below=5, no_above=0.5)
sample_corpus = [sample_dictionary.doc2bow(text) for text in sample_df['tokens']]
lda_model = LdaModel(corpus=sample_corpus,
                     id2word=sample_dictionary,
                     num_topics=5,
                     random_state=42,
                     passes=5,
                     per_word_topics=True)

///

# Step 5: Display topics
topics = lda_model.print_topics(num_words=10)
for idx, topic in topics:
    print(f"Topic {idx}: {topic}")

///

# Step 5: Display topics
topics = lda_model.print_topics(num_words=10)
for idx, topic in topics:
    print(f"Topic {idx}: {topic}")

///

!pip install pyLDAvis

///

from gensim.corpora import Dictionary
# Tokenize cleaned text
tokenized_text = [text.split() for text in df['cleaned_text']]
# Create dictionary and filter extremes
dictionary = Dictionary(tokenized_text)
dictionary.filter_extremes(no_below=5, no_above=0.5)
# Create corpus
corpus = [dictionary.doc2bow(text) for text in tokenized_text]

///

df_small = df.sample(500, random_state=42)  # reduce data size for fast training
tokenized_text = [text.split() for text in df_small['cleaned_text']]

///

import pyLDAvis
import pyLDAvis.gensim_models as gensimvis
from IPython.core.display import display, HTML

///

from gensim import corpora
# Tokenize the cleaned text
texts = [text.split() for text in df['cleaned_text']]
# Create Dictionary
dictionary = corpora.Dictionary(texts)
# Create Corpus
corpus = [dictionary.doc2bow(text) for text in texts]
# Preview
print("Dictionary size:", len(dictionary))
print("Sample corpus entry:", corpus[0])

///

from gensim.corpora import Dictionary
from gensim.models import LdaModel
# Step 1: Reduce dataset size for speed (optional)
df_small = df.sample(300, random_state=42)  # Use only 300 samples temporarily
tokenized_texts = [text.split() for text in df_small['cleaned_text']]
# Step 2: Create dictionary and corpus
dictionary = Dictionary(tokenized_texts)
dictionary.filter_extremes(no_below=5, no_above=0.5)  # Remove rare/frequent terms
corpus = [dictionary.doc2bow(text) for text in tokenized_texts]
# Step 3: Train the LDA model (faster)
lda_model = LdaModel(corpus=corpus,
                     id2word=dictionary,
                     num_topics=5,
                     random_state=42,
                     passes=3,            # Reduced from 10
                     iterations=50,       # Set explicitly
                     per_word_topics=True)

///

# See the topics
lda_model.print_topics()

///

# Install if not already installed
!pip install pyLDAvis
# Enable inline display for Colab
import pyLDAvis
import pyLDAvis.gensim_models as gensimvis
pyLDAvis.enable_notebook()

///

# Prepare visualization
lda_display = gensimvis.prepare(lda_model, corpus, dictionary)
# Display it
pyLDAvis.display(lda_display)

///

# Create a DataFrame to store results
import pandas as pd
# Function to get the dominant topic of each document
def format_topics_sentences(ldamodel, corpus, texts):
    topics_data = []
    for i, row in enumerate(ldamodel[corpus]):
        row = sorted(row[0], key=lambda x: x[1], reverse=True)
        # Get the dominant topic, its % contribution and keywords
        for topic_num, prop_topic in row[:1]:
            wp = ldamodel.show_topic(topic_num)
            topic_keywords = ", ".join([word for word, prop in wp])
            topics_data.append([i, int(topic_num), round(prop_topic, 4), topic_keywords, ' '.join(texts[i])])
    return pd.DataFrame(topics_data, columns=['Doc_ID', 'Dominant_Topic', 'Perc_Contribution', 'Topic_Keywords', 'Text'])
# Apply it
df_topic_results = format_topics_sentences(ldamodel=lda_model, corpus=corpus, texts=tokenized_texts)
# Show first few results
df_topic_results.head()
///

import matplotlib.pyplot as plt
import seaborn as sns
# Count documents per dominant topic
topic_counts = df_topic_results['Dominant_Topic'].value_counts().sort_index()
# Plot
plt.figure(figsize=(8, 5))
sns.barplot(x=topic_counts.index, y=topic_counts.values, palette='viridis')
plt.title('Number of Documents per Dominant Topic')
plt.xlabel('Topic Number')
plt.ylabel('Number of Documents')
plt.show()
///

import pandas as pd
import numpy as np
# Function to find dominant topic in each document
def format_topics_sentences(ldamodel, corpus, texts):
    sent_topics_df = pd.DataFrame()
    for i, row in enumerate(ldamodel[corpus]):
        row = sorted(row[0], key=lambda x: (x[1]), reverse=True)
        # Get the dominant topic, percentage and keywords
        for j, (topic_num, prop_topic) in enumerate(row):
            if j == 0:  # Only the dominant topic
                wp = ldamodel.show_topic(topic_num)
                topic_keywords = ", ".join([word for word, prop in wp])
                sent_topics_df = pd.concat([sent_topics_df, pd.DataFrame([[int(topic_num), round(prop_topic,4), topic_keywords]])], ignore_index=True)
            else:
                break
    sent_topics_df.columns = ['Dominant_Topic', 'Perc_Contribution', 'Topic_Keywords']
    # Add original text
    contents = pd.Series(texts)
    sent_topics_df = pd.concat([sent_topics_df, contents], axis=1)
    sent_topics_df.columns = ['Dominant_Topic', 'Perc_Contribution', 'Topic_Keywords', 'Text']
    return sent_topics_df
# Apply function
df_topic_sents_keywords = format_topics_sentences(lda_model, corpus, df['cleaned_text'])

# Save to CSV
df_topic_sents_keywords.to_csv("document_topic_report.csv", index=False)
print("✅ CSV file 'document_topic_report.csv' has been saved.")

# Display sample
df_topic_sents_keywords.head()
///





