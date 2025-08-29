import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns

# Try to import wordcloud, but provide alternative if not available
try:
    from wordcloud import WordCloud
    WORDCLOUD_AVAILABLE = True
except ImportError:
    WORDCLOUD_AVAILABLE = False
    print("WordCloud library not available. Using alternative visualizations.")

# Download NLTK data with error handling
try:
    nltk.download('punkt', quiet=True)
    # Removed invalid 'punkt_tab'
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('omw-1.4', quiet=True)
    print("NLTK resources downloaded successfully")
except Exception as e:
    print(f"Warning: Could not download NLTK resources: {e}")
    print("Some text preprocessing features may not work properly")

class NewsClassifier:
    def __init__(self):
        try:
            self.lemmatizer = WordNetLemmatizer()
            self.stop_words = set(stopwords.words('english'))
        except LookupError:
            print("Warning: NLTK resources not available. Stopwords and lemmatization disabled.")
            self.lemmatizer = None
            self.stop_words = set()
        self.vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
        self.label_encoder = LabelEncoder()
        self.models = {}
        
    def preprocess_text(self, text):
        """Clean and preprocess text data"""
        if pd.isna(text):
            return ""
            
        # Convert to lowercase
        text = str(text).lower()
        
        # Remove special characters and digits
        text = re.sub(r'[^a-zA-Z\s]', ' ', text)
        
        # Remove extra whitespace
        text = re.sub(r'\s+', ' ', text).strip()
        
        # Tokenize with fallback if NLTK resources are not available
        try:
            tokens = word_tokenize(text)
        except LookupError:
            # Fallback: simple space-based tokenization
            tokens = text.split()
            print("Warning: Using fallback tokenization (NLTK resources not available)")
        
        # Remove stopwords and lemmatize if possible
        if self.lemmatizer:
            tokens = [self.lemmatizer.lemmatize(token) for token in tokens 
                      if token not in self.stop_words and len(token) > 2]
        else:
            tokens = [token for token in tokens if len(token) > 2]
        
        return ' '.join(tokens)
    
    def load_and_preprocess_data(self, train_file, test_file):
        """Load and preprocess the dataset"""
        # Load data
        print("Loading data...")
        try:
            train_df = pd.read_csv(train_file)
            test_df = pd.read_csv(test_file)
        except FileNotFoundError as e:
            print(f"Error: {e}")
            print("Please make sure train.csv and test.csv are in the same directory.")
            return None, None
        
        print(f"Train shape: {train_df.shape}, Test shape: {test_df.shape}")
        print(f"Train columns: {train_df.columns.tolist()}")
        print(f"Test columns: {test_df.columns.tolist()}")
        
        # Handle different column naming conventions
        text_col = None
        label_col = None
        
        # Try to find text column
        for col in train_df.columns:
            if train_df[col].dtype == 'object' and len(train_df[col]) > 0:
                sample_text = str(train_df[col].iloc[0])
                if len(sample_text.split()) > 3:  # Likely a text column
                    text_col = col
                    break
        
        # Try to find label column
        for col in train_df.columns:
            if col != text_col and (train_df[col].dtype in ['int64', 'float64'] or 
                                   train_df[col].nunique() < 20):  # Likely a label column
                label_col = col
                break
        
        if text_col is None or label_col is None:
            # Use first two columns as fallback
            text_col = train_df.columns[0]
            label_col = train_df.columns[1]
        
        print(f"Using '{text_col}' as text column and '{label_col}' as label column")
        
        # Preprocess text
        print("Preprocessing text...")
        train_df['cleaned_text'] = train_df[text_col].apply(self.preprocess_text)
        test_df['cleaned_text'] = test_df[text_col].apply(self.preprocess_text)
        
        # Remove empty texts after preprocessing
        train_df = train_df[train_df['cleaned_text'].str.len() > 0]
        test_df = test_df[test_df['cleaned_text'].str.len() > 0]
        
        # Encode labels
        self.label_encoder.fit(train_df[label_col])
        train_df['encoded_label'] = self.label_encoder.transform(train_df[label_col])
        test_df['encoded_label'] = self.label_encoder.transform(test_df[label_col])
        
        print(f"Classes: {list(self.label_encoder.classes_)}")
        print(f"After preprocessing - Train shape: {train_df.shape}, Test shape: {test_df.shape}")
        
        return train_df, test_df, label_col
    
    def vectorize_data(self, train_text, test_text):
        """Convert text to TF-IDF vectors"""
        print("Vectorizing text...")
        X_train_tfidf = self.vectorizer.fit_transform(train_text)
        X_test_tfidf = self.vectorizer.transform(test_text)
        print(f"Vectorized shapes - Train: {X_train_tfidf.shape}, Test: {X_test_tfidf.shape}")
        return X_train_tfidf, X_test_tfidf
    
    def train_models(self, X_train, y_train):
        """Train multiple classification models"""
        print("Training models...")
        
        # Logistic Regression
        print("Training Logistic Regression...")
        lr_model = LogisticRegression(max_iter=1000, random_state=42)
        lr_model.fit(X_train, y_train)
        self.models['Logistic Regression'] = lr_model
        
        # Random Forest
        print("Training Random Forest...")
        rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
        rf_model.fit(X_train, y_train)
        self.models['Random Forest'] = rf_model
        
        # SVM
        print("Training SVM...")
        svm_model = SVC(kernel='linear', random_state=42, probability=True)
        svm_model.fit(X_train, y_train)
        self.models['SVM'] = svm_model
        
        return self.models
    
    def evaluate_models(self, X_test, y_test):
        """Evaluate all trained models"""
        results = {}
        print("\n" + "=" * 60)
        print("MODEL EVALUATION")
        print("=" * 60)
        
        for name, model in self.models.items():
            y_pred = model.predict(X_test)
            accuracy = accuracy_score(y_test, y_pred)
            results[name] = accuracy
            
            print(f"\n{name}:")
            print(f"Accuracy: {accuracy:.4f}")
            print("\nClassification Report:")
            print(classification_report(y_test, y_pred, 
                                      target_names=self.label_encoder.classes_))
            print("-" * 40)
        
        return results
    
    def visualize_confusion_matrix(self, X_test, y_test, model_name='Logistic Regression'):
        """Create confusion matrix visualization"""
        if model_name in self.models:
            y_pred = self.models[model_name].predict(X_test)
            
            plt.figure(figsize=(10, 8))
            cm = confusion_matrix(y_test, y_pred)
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                       xticklabels=self.label_encoder.classes_,
                       yticklabels=self.label_encoder.classes_)
            plt.title(f'Confusion Matrix - {model_name}')
            plt.ylabel('True Label')
            plt.xlabel('Predicted Label')
            plt.xticks(rotation=45)
            plt.yticks(rotation=0)
            plt.tight_layout()
            plt.show()
    
    def visualize_word_clouds(self, df, label_column='label', text_column='cleaned_text'):
        """Create word clouds for each category"""
        if not WORDCLOUD_AVAILABLE:
            print("WordCloud not available. Using alternative visualization.")
            self.visualize_top_words(df, label_column, text_column)
            return
            
        categories = df[label_column].unique()
        
        n_categories = min(4, len(categories))
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.flatten()
        
        for i, category in enumerate(categories[:n_categories]):
            category_text = ' '.join(df[df[label_column] == category][text_column])
            
            if len(category_text.strip()) > 0:
                wordcloud = WordCloud(width=400, height=300, 
                                    background_color='white').generate(category_text)
                
                axes[i].imshow(wordcloud, interpolation='bilinear')
                axes[i].set_title(f'Word Cloud - {category}')
                axes[i].axis('off')
            else:
                axes[i].set_title(f'No text data for {category}')
                axes[i].axis('off')
        
        plt.tight_layout()
        plt.show()
    
    def visualize_top_words(self, df, label_column='label', text_column='cleaned_text', top_n=15):
        """Visualize top words for each category"""
        categories = df[label_column].unique()
        
        n_categories = min(4, len(categories))
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.flatten()
        
        for i, category in enumerate(categories[:n_categories]):
            # Get all text for this category
            category_text = ' '.join(df[df[label_column] == category][text_column])
            
            if len(category_text.strip()) > 0:
                # Count word frequencies
                words = category_text.split()
                word_freq = pd.Series(words).value_counts().head(top_n)
                
                # Plot
                if len(word_freq) > 0:
                    axes[i].barh(range(len(word_freq)), word_freq.values)
                    axes[i].set_yticks(range(len(word_freq)))
                    axes[i].set_yticklabels(word_freq.index)
                    axes[i].set_title(f'Top {top_n} Words - {category}')
                    axes[i].set_xlabel('Frequency')
                else:
                    axes[i].set_title(f'No words found for {category}')
            else:
                axes[i].set_title(f'No text data for {category}')
        
        plt.tight_layout()
        plt.show()
    
    def show_data_distribution(self, df, label_column='label'):
        """Show distribution of classes"""
        plt.figure(figsize=(10, 6))
        df[label_column].value_counts().plot(kind='bar')
        plt.title('Class Distribution')
        plt.xlabel('Categories')
        plt.ylabel('Count')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()

# Main execution
if __name__ == "__main__":
    # Initialize classifier
    classifier = NewsClassifier()
    
    # Load and preprocess data
    train_df, test_df, label_col = classifier.load_and_preprocess_data('train.csv', 'test.csv')
    
    if train_df is None or test_df is None:
        exit()
    
    # Show data distribution
    classifier.show_data_distribution(train_df, label_col)
    
    # Vectorize data
    X_train, X_test = classifier.vectorize_data(train_df['cleaned_text'], test_df['cleaned_text'])
    y_train, y_test = train_df['encoded_label'], test_df['encoded_label']
    
    # Train models
    classifier.train_models(X_train, y_train)
    
    # Evaluate models
    results = classifier.evaluate_models(X_test, y_test)
    
    # Visualizations
    print("\nCreating visualizations...")
    
    # Confusion matrix for best model
    best_model = max(results, key=results.get)
    print(f"\nBest model: {best_model} (Accuracy: {results[best_model]:.4f})")
    classifier.visualize_confusion_matrix(X_test, y_test, best_model)
    
    # Word clouds or alternative
    classifier.visualize_word_clouds(train_df, label_col, 'cleaned_text')
    
    # Top words per category
    classifier.visualize_top_words(train_df, label_col, 'cleaned_text')
    
    # Print summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for model_name, accuracy in results.items():
        print(f"{model_name}: {accuracy:.4f}")
