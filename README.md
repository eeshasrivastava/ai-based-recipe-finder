# 🍳 AI Recipe Finder - RAG Pipeline

A complete Retrieval-Augmented Generation (RAG) pipeline for semantic recipe search using FAISS vector database and sentence transformers.

## ✨ Features

- **Semantic Search**: Natural language queries to find recipes by meaning, not just keywords
- **Vector Database**: Fast similarity search using FAISS with 13k+ recipes
- **Smart Chunking**: Automatically splits long recipes into manageable chunks
- **LLM Integration**: Uses OpenAI GPT models for intelligent responses (optional)
- **Filtering**: Supports dietary filters (vegan, gluten-free, etc.) and meal types
- **Interactive CLI**: Easy-to-use command-line interface

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Set Up OpenAI API (Optional)

For enhanced LLM responses, set your OpenAI API key:

```bash
export OPENAI_API_KEY="your-api-key-here"
```

*Note: The system works without OpenAI API, using template-based responses as fallback.*

### 3. Run the Recipe Finder

```bash
python rag_recipe_finder.py
```

On first run, the system will:
1. Load and preprocess the 13k recipes
2. Generate embeddings using sentence transformers
3. Build and save the FAISS index
4. Start the interactive search interface

**Note**: First run may take 5-10 minutes to build the index. Subsequent runs load instantly.

## 🔍 Example Queries

Try these natural language queries:

- `"low-calorie breakfast recipes with oats"`
- `"vegan dinner ideas with chickpeas"`
- `"quick desserts under 30 minutes"`
- `"gluten-free pasta recipes"`
- `"keto-friendly chicken dishes"`
- `"healthy smoothie recipes"`

## 🛠️ Technical Architecture

### Pipeline Components

1. **Data Ingestion**: Loads and preprocesses 13k-recipes.csv
2. **Text Processing**: Combines title, ingredients, and instructions
3. **Chunking**: Splits long recipes into 512-token chunks
4. **Embedding**: Uses `all-MiniLM-L6-v2` sentence transformer
5. **Vector Store**: FAISS index for fast similarity search
6. **Retrieval**: Semantic search with cosine similarity
7. **Generation**: LLM-powered responses (OpenAI) or template fallback

### File Structure

```
ai-based-recipe-finder/
├── 13k-recipes.csv          # Recipe dataset
├── rag_recipe_finder.py     # Main RAG pipeline
├── requirements.txt         # Python dependencies
├── recipes.index           # FAISS vector index (generated)
├── metadata.json           # Recipe metadata (generated)
└── README.md               # This file
```

## ⚙️ Configuration

You can customize the pipeline by modifying the `RecipeRAGPipeline` initialization:

```python
pipeline = RecipeRAGPipeline(
    csv_path="13k-recipes.csv",           # Path to recipe data
    embedding_model="all-MiniLM-L6-v2",   # Sentence transformer model
    index_path="recipes.index",           # FAISS index file
    metadata_path="metadata.json",        # Metadata file
    max_chunk_tokens=512                  # Max tokens per chunk
)
```

### Alternative Embedding Models

For better performance, try these models:
- `"BAAI/bge-small-en"` - Better quality, slightly slower
- `"all-mpnet-base-v2"` - Highest quality, slower
- `"all-MiniLM-L6-v2"` - Fast, good quality (default)

## 🎯 Advanced Usage

### Programmatic API

```python
from rag_recipe_finder import RecipeRAGPipeline

# Initialize pipeline
pipeline = RecipeRAGPipeline()

# Load existing index or build new one
if not pipeline.load_index_and_metadata():
    pipeline.load_and_preprocess_data()
    pipeline.create_embeddings_and_index()

# Search for recipes
results = pipeline.search_recipes(
    query="healthy breakfast with eggs",
    top_k=5,
    filters={'keywords': ['breakfast', 'healthy']}
)

# Generate response
response = pipeline.generate_response(
    query="healthy breakfast with eggs",
    search_results=results
)
print(response)
```

### Custom Filters

```python
# Search with dietary filters
results = pipeline.search_recipes(
    query="dinner recipe",
    top_k=3,
    filters={'keywords': ['vegan', 'gluten-free']}
)
```

## 📊 Performance

- **Index Build Time**: ~5-10 minutes (one-time)
- **Search Speed**: <100ms per query
- **Memory Usage**: ~2GB RAM (with embeddings loaded)
- **Accuracy**: Semantic similarity with 384-dimensional vectors

## 🐛 Troubleshooting

### Common Issues

1. **Out of Memory**: Reduce batch size in `create_embeddings_and_index()`
2. **Slow Performance**: Use `faiss-gpu` instead of `faiss-cpu`
3. **OpenAI API Errors**: Check API key and rate limits
4. **CSV Loading Issues**: Ensure `13k-recipes.csv` is in the working directory

### Debug Mode

Enable detailed logging:

```python
import logging
logging.basicConfig(level=logging.DEBUG)
```

## 🚀 Deployment Options

### Local Development
```bash
python rag_recipe_finder.py
```

### Docker (Optional)
```dockerfile
FROM python:3.9-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt
COPY . .
CMD ["python", "rag_recipe_finder.py"]
```

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📝 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

- Recipe dataset: 13k-recipes.csv
- Sentence Transformers: Hugging Face
- Vector Search: Facebook FAISS
- LLM: OpenAI GPT models

---

**Happy Cooking! 🍳✨** 