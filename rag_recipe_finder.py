#!/usr/bin/env python3
"""
AI Recipe Finder - Retrieval-Augmented Generation (RAG) Pipeline
===============================================================

A complete RAG pipeline for semantic recipe search using FAISS vector database
and sentence transformers for embeddings.

Usage: python rag_recipe_finder.py
"""

import pandas as pd
import numpy as np
import json
import os
import re
from typing import List, Dict, Tuple, Optional
import logging
from pathlib import Path

# Core RAG libraries
import faiss
from sentence_transformers import SentenceTransformer
import openai
from transformers import AutoTokenizer

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class RecipeRAGPipeline:
    """
    Complete RAG pipeline for recipe search and retrieval.
    """
    
    def __init__(self, 
                 csv_path: str = "13k-recipes.csv",
                 embedding_model: str = "all-MiniLM-L6-v2",
                 index_path: str = "recipes.index",
                 metadata_path: str = "metadata.json",
                 max_chunk_tokens: int = 512):
        """
        Initialize the RAG pipeline.
        
        Args:
            csv_path: Path to the recipes CSV file
            embedding_model: Sentence transformer model name
            index_path: Path to save/load FAISS index
            metadata_path: Path to save/load metadata
            max_chunk_tokens: Maximum tokens per chunk
        """
        self.csv_path = csv_path
        self.embedding_model_name = embedding_model
        self.index_path = index_path
        self.metadata_path = metadata_path
        self.max_chunk_tokens = max_chunk_tokens
        
        # Initialize components
        self.embedding_model = None
        self.tokenizer = None
        self.index = None
        self.metadata = []
        self.df = None
        
        # Load or initialize components
        self._load_embedding_model()
        self._load_tokenizer()
        
    def _load_embedding_model(self):
        """Load the sentence transformer model."""
        logger.info(f"Loading embedding model: {self.embedding_model_name}")
        self.embedding_model = SentenceTransformer(self.embedding_model_name)
        
    def _load_tokenizer(self):
        """Load tokenizer for chunking."""
        logger.info("Loading tokenizer for text chunking")
        self.tokenizer = AutoTokenizer.from_pretrained('bert-base-uncased')
        
    def load_and_preprocess_data(self) -> pd.DataFrame:
        """
        Load and preprocess the recipe data from CSV.
        
        Returns:
            DataFrame with processed recipe data
        """
        logger.info(f"Loading recipe data from {self.csv_path}")
        
        try:
            # Load CSV with error handling
            self.df = pd.read_csv(self.csv_path)
            logger.info(f"Loaded {len(self.df)} recipes")
            
            # Display column info
            logger.info(f"Columns: {list(self.df.columns)}")
            
            # Clean and validate data
            self.df = self.df.dropna(subset=['Title', 'Cleaned_Ingredients', 'Instructions'])
            logger.info(f"After cleaning: {len(self.df)} recipes")
            
            # Fill missing values
            self.df['Cleaned_Ingredients'] = self.df['Cleaned_Ingredients'].fillna('')
            self.df['Instructions'] = self.df['Instructions'].fillna('')
            
            return self.df
            
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            raise
    
    def combine_recipe_text(self, row: pd.Series) -> str:
        """
        Combine recipe fields into a single searchable text.
        
        Args:
            row: DataFrame row containing recipe data
            
        Returns:
            Combined text string
        """
        title = str(row.get('Title', ''))
        ingredients = str(row.get('Cleaned_Ingredients', ''))
        instructions = str(row.get('Instructions', ''))
        
        combined_text = f"""Recipe: {title}
Ingredients: {ingredients}
Instructions: {instructions}"""
        
        return combined_text
    
    def chunk_text(self, text: str, recipe_id: str, title: str) -> List[Dict]:
        """
        Split text into chunks if it's too long.
        
        Args:
            text: Text to chunk
            recipe_id: Recipe ID
            title: Recipe title
            
        Returns:
            List of chunk dictionaries
        """
        # Tokenize text
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        
        if len(tokens) <= self.max_chunk_tokens:
            # No chunking needed
            return [{
                'text': text,
                'recipe_id': recipe_id,
                'title': title,
                'chunk_id': 0
            }]
        
        # Split into sentences for better chunking
        sentences = re.split(r'[.!?]+', text)
        chunks = []
        current_chunk = ""
        current_tokens = 0
        chunk_id = 0
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence:
                continue
                
            sentence_tokens = len(self.tokenizer.encode(sentence, add_special_tokens=False))
            
            if current_tokens + sentence_tokens > self.max_chunk_tokens and current_chunk:
                # Save current chunk
                chunks.append({
                    'text': current_chunk.strip(),
                    'recipe_id': recipe_id,
                    'title': title,
                    'chunk_id': chunk_id
                })
                chunk_id += 1
                current_chunk = sentence
                current_tokens = sentence_tokens
            else:
                current_chunk += " " + sentence
                current_tokens += sentence_tokens
        
        # Add final chunk
        if current_chunk.strip():
            chunks.append({
                'text': current_chunk.strip(),
                'recipe_id': recipe_id,
                'title': title,
                'chunk_id': chunk_id
            })
        
        return chunks
    
    def create_embeddings_and_index(self):
        """
        Create embeddings for all recipes and build FAISS index.
        """
        if self.df is None:
            self.load_and_preprocess_data()
        
        logger.info("Creating embeddings and building FAISS index...")
        
        all_chunks = []
        all_texts = []
        
        # Process each recipe
        for idx, row in self.df.iterrows():
            if idx % 1000 == 0:
                logger.info(f"Processing recipe {idx}/{len(self.df)}")
            
            # Combine recipe text
            combined_text = self.combine_recipe_text(row)
            
            # Create chunks
            recipe_id = str(row.get('id', idx))
            title = str(row.get('Title', ''))
            chunks = self.chunk_text(combined_text, recipe_id, title)
            
            all_chunks.extend(chunks)
            all_texts.extend([chunk['text'] for chunk in chunks])
        
        logger.info(f"Created {len(all_chunks)} text chunks")
        
        # Generate embeddings in batches
        logger.info("Generating embeddings...")
        batch_size = 64
        all_embeddings = []
        
        for i in range(0, len(all_texts), batch_size):
            batch_texts = all_texts[i:i+batch_size]
            batch_embeddings = self.embedding_model.encode(
                batch_texts,
                show_progress_bar=True,
                batch_size=32
            )
            all_embeddings.extend(batch_embeddings)
        
        # Convert to numpy array
        embeddings_matrix = np.array(all_embeddings).astype('float32')
        logger.info(f"Generated embeddings shape: {embeddings_matrix.shape}")
        
        # Create FAISS index
        logger.info("Building FAISS index...")
        dimension = embeddings_matrix.shape[1]
        self.index = faiss.IndexFlatIP(dimension)  # Inner product for cosine similarity
        
        # Normalize embeddings for cosine similarity
        faiss.normalize_L2(embeddings_matrix)
        self.index.add(embeddings_matrix)
        
        # Store metadata
        self.metadata = all_chunks
        
        logger.info(f"FAISS index built with {self.index.ntotal} vectors")
        
        # Save index and metadata
        self.save_index_and_metadata()
    
    def save_index_and_metadata(self):
        """Save FAISS index and metadata to disk."""
        logger.info(f"Saving FAISS index to {self.index_path}")
        faiss.write_index(self.index, self.index_path)
        
        logger.info(f"Saving metadata to {self.metadata_path}")
        with open(self.metadata_path, 'w', encoding='utf-8') as f:
            json.dump(self.metadata, f, ensure_ascii=False, indent=2)
    
    def load_index_and_metadata(self):
        """Load FAISS index and metadata from disk."""
        if os.path.exists(self.index_path) and os.path.exists(self.metadata_path):
            logger.info(f"Loading FAISS index from {self.index_path}")
            self.index = faiss.read_index(self.index_path)
            
            logger.info(f"Loading metadata from {self.metadata_path}")
            with open(self.metadata_path, 'r', encoding='utf-8') as f:
                self.metadata = json.load(f)
            
            logger.info(f"Loaded index with {self.index.ntotal} vectors and {len(self.metadata)} metadata entries")
            return True
        else:
            logger.warning("Index or metadata files not found")
            return False
    
    def search_recipes(self, query: str, top_k: int = 5, filters: Optional[Dict] = None) -> List[Dict]:
        """
        Search for recipes using semantic similarity.
        
        Args:
            query: Natural language search query
            top_k: Number of top results to return
            filters: Optional filters (e.g., {'keywords': ['vegan', 'breakfast']})
            
        Returns:
            List of search results with metadata
        """
        if self.index is None:
            raise ValueError("Index not loaded. Please build or load index first.")
        
        logger.info(f"Searching for: '{query}'")
        
        # Encode query
        query_embedding = self.embedding_model.encode([query])
        query_embedding = query_embedding.astype('float32')
        faiss.normalize_L2(query_embedding)
        
        # Search FAISS index
        scores, indices = self.index.search(query_embedding, min(top_k * 2, self.index.ntotal))
        
        # Retrieve results
        results = []
        seen_recipes = set()
        
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:  # Invalid index
                continue
                
            metadata = self.metadata[idx]
            recipe_id = metadata['recipe_id']
            
            # Avoid duplicate recipes
            if recipe_id in seen_recipes:
                continue
            seen_recipes.add(recipe_id)
            
            # Apply filters if provided
            if filters and not self._apply_filters(metadata, filters):
                continue
            
            result = {
                'recipe_id': recipe_id,
                'title': metadata['title'],
                'text': metadata['text'],
                'score': float(score),
                'chunk_id': metadata['chunk_id']
            }
            results.append(result)
            
            if len(results) >= top_k:
                break
        
        return results
    
    def _apply_filters(self, metadata: Dict, filters: Dict) -> bool:
        """
        Apply filters to search results.
        
        Args:
            metadata: Recipe metadata
            filters: Filter criteria
            
        Returns:
            True if metadata passes filters
        """
        if 'keywords' in filters:
            text = metadata['text'].lower()
            keywords = [kw.lower() for kw in filters['keywords']]
            return any(keyword in text for keyword in keywords)
        
        return True
    
    def generate_response(self, query: str, search_results: List[Dict], api_key: Optional[str] = None) -> str:
        """
        Generate a response using retrieved recipes and an LLM.
        
        Args:
            query: Original user query
            search_results: Retrieved recipe chunks
            api_key: OpenAI API key (optional, falls back to env variable)
            
        Returns:
            Generated response
        """
        if not search_results:
            return "I couldn't find any recipes matching your query. Please try entering different keywords."
        
        # Prepare context from search results
        context_parts = []
        for i, result in enumerate(search_results[:3]):  # Use top 3 results
            context_parts.append(f"Recipe {i+1}: {result['title']}\n{result['text']}")
        
        context = "\n\n".join(context_parts)
        
        # Try to use OpenAI if API key is available
        if api_key or os.getenv('OPENAI_API_KEY'):
            try:
                if api_key:
                    openai.api_key = api_key
                
                prompt = f"""Based on the following recipe information, please answer the user's query about recipes.

User Query: {query}

Recipe Information:
{context}

Please provide a helpful response that:
1. Directly answers the user's question
2. Mentions specific recipe names when relevant
3. Provides useful cooking tips or suggestions
4. Is concise but informative

Response:"""

                from openai import OpenAI
                client = OpenAI(api_key=api_key if api_key else os.getenv('OPENAI_API_KEY'))
                
                response = client.chat.completions.create(
                    model="gpt-3.5-turbo",
                    messages=[
                        {"role": "system", "content": "You are a helpful cooking assistant who provides recipe recommendations and cooking advice."},
                        {"role": "user", "content": prompt}
                    ],
                    max_tokens=500,
                    temperature=0.7
                )
                
                return response.choices[0].message.content.strip()
            
            except Exception as e:
                logger.warning(f"OpenAI API error: {e}. Falling back to template response.")
        
        # Fallback: Template-based response
        recipe_names = [result['title'] for result in search_results[:3]]
        
        response = f"""Based on your query "{query}", I found these relevant recipes:

"""
        for i, result in enumerate(search_results[:3]):
            response += f"{i+1}. **{result['title']}** (Match: {result['score']:.2f})\n"
            # Extract first few sentences of instructions
            text_lines = result['text'].split('\n')
            for line in text_lines:
                if line.strip() and 'Instructions:' in line:
                    instructions = line.replace('Instructions:', '').strip()
                    sentences = instructions.split('.')[:2]  # First 2 sentences
                    response += f"   {'. '.join(sentences)}.\n"
                    break
            response += "\n"
        
        return response.strip()
    
    def interactive_search(self):
        """
        Run an interactive search session.
        """
        print("\n🍳 Welcome to AI Recipe Finder!")
        print("Enter your recipe queries, or type 'quit' to exit.")
        print("Example queries:")
        print("  - 'low-calorie breakfast recipes with oats'")
        print("  - 'vegan dinner ideas with chickpeas'")
        print("  - 'quick desserts under 30 minutes'")
        print("-" * 50)
        
        while True:
            try:
                query = input("\n🔍 Enter your recipe query: ").strip()
                
                if query.lower() in ['quit', 'exit', 'q']:
                    print("👋 Happy cooking!")
                    break
                
                if not query:
                    continue
                
                # Parse filters from query
                filters = self._parse_filters(query)
                
                # Search for recipes
                results = self.search_recipes(query, top_k=5, filters=filters)
                
                if not results:
                    print("❌ No recipes found. Try different keywords.")
                    continue
                
                # Generate response
                response = self.generate_response(query, results)
                print(f"\n🤖 {response}")
                
            except KeyboardInterrupt:
                print("\n👋 Happy cooking!")
                break
            except Exception as e:
                print(f"❌ Error: {e}")
    
    def _parse_filters(self, query: str) -> Dict:
        """Parse potential filters from the query."""
        filters = {}
        
        # Common dietary filters
        dietary_keywords = ['vegan', 'vegetarian', 'gluten-free', 'keto', 'paleo', 'dairy-free']
        meal_keywords = ['breakfast', 'lunch', 'dinner', 'dessert', 'snack', 'appetizer']
        
        found_keywords = []
        query_lower = query.lower()
        
        for keyword in dietary_keywords + meal_keywords:
            if keyword in query_lower:
                found_keywords.append(keyword)
        
        if found_keywords:
            filters['keywords'] = found_keywords
        
        return filters


def main():
    """
    Main function to run the RAG pipeline.
    """
    print("🍳 AI Recipe Finder - RAG Pipeline")
    print("=" * 40)
    
    # Initialize pipeline
    pipeline = RecipeRAGPipeline()
    
    # Check if index exists, otherwise build it
    if not pipeline.load_index_and_metadata():
        print("\n📚 Building recipe database...")
        print("This may take a few minutes on first run...")
        
        # Load data and create index
        pipeline.load_and_preprocess_data()
        pipeline.create_embeddings_and_index()
        
        print("✅ Recipe database built successfully!")
    else:
        print("✅ Recipe database loaded successfully!")
    
    # Run interactive search
    pipeline.interactive_search()


if __name__ == "__main__":
    main() 