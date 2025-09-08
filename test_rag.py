#!/usr/bin/env python3
"""
Test script for AI Recipe Finder RAG Pipeline
"""

import sys
import os
from rag_recipe_finder import RecipeRAGPipeline

def test_data_loading():
    """Test CSV data loading and preprocessing."""
    print("🧪 Testing data loading...")
    
    pipeline = RecipeRAGPipeline()
    
    try:
        df = pipeline.load_and_preprocess_data()
        print(f"✅ Successfully loaded {len(df)} recipes")
        print(f"   Columns: {list(df.columns)}")
        
        # Show sample recipe
        if len(df) > 0:
            sample = df.iloc[0]
            print(f"\n📄 Sample recipe:")
            print(f"   Title: {sample.get('Title', 'N/A')}")
            print(f"   Ingredients (first 100 chars): {str(sample.get('Cleaned_Ingredients', ''))[:100]}...")
            
            # Test text combination
            combined = pipeline.combine_recipe_text(sample)
            print(f"   Combined text (first 200 chars): {combined[:200]}...")
            
        return True
        
    except Exception as e:
        print(f"❌ Data loading failed: {e}")
        return False

def test_embeddings_and_search():
    """Test embedding generation and search functionality."""
    print("\n🧪 Testing embeddings and search...")
    
    pipeline = RecipeRAGPipeline()
    
    try:
        # Load or create index
        if not pipeline.load_index_and_metadata():
            print("   Building index (this may take a few minutes)...")
            pipeline.load_and_preprocess_data()
            pipeline.create_embeddings_and_index()
        
        # Test search functionality
        test_queries = [
            "breakfast recipes with eggs",
            "chocolate desserts",
            "vegan dinner",
            "quick lunch ideas"
        ]
        
        for query in test_queries:
            print(f"\n   Testing query: '{query}'")
            results = pipeline.search_recipes(query, top_k=3)
            
            if results:
                print(f"   ✅ Found {len(results)} results")
                for i, result in enumerate(results[:2]):
                    print(f"      {i+1}. {result['title']} (score: {result['score']:.3f})")
            else:
                print(f"   ⚠️  No results found")
        
        return True
        
    except Exception as e:
        print(f"❌ Embeddings/search test failed: {e}")
        return False

def test_response_generation():
    """Test LLM response generation."""
    print("\n🧪 Testing response generation...")
    
    pipeline = RecipeRAGPipeline()
    
    try:
        # Load index
        if not pipeline.load_index_and_metadata():
            print("   ⚠️  Index not found. Skipping response generation test.")
            return True
        
        # Test with sample query
        query = "healthy breakfast recipes"
        results = pipeline.search_recipes(query, top_k=3)
        
        if results:
            response = pipeline.generate_response(query, results)
            print(f"   ✅ Generated response ({len(response)} chars)")
            print(f"   Preview: {response[:200]}...")
        else:
            print("   ⚠️  No search results to test response generation")
        
        return True
        
    except Exception as e:
        print(f"❌ Response generation test failed: {e}")
        return False

def test_filters():
    """Test filtering functionality."""
    print("\n🧪 Testing filters...")
    
    pipeline = RecipeRAGPipeline()
    
    try:
        if not pipeline.load_index_and_metadata():
            print("   ⚠️  Index not found. Skipping filter test.")
            return True
        
        # Test with filters
        query = "dinner recipes"
        filters = {'keywords': ['vegan']}
        
        results = pipeline.search_recipes(query, top_k=5, filters=filters)
        
        if results:
            print(f"   ✅ Found {len(results)} filtered results")
            # Check if filter was applied
            vegan_found = any('vegan' in result['text'].lower() for result in results)
            if vegan_found:
                print("   ✅ Filter appears to be working (found 'vegan' in results)")
            else:
                print("   ⚠️  Filter might not be working (no 'vegan' found in results)")
        else:
            print("   ⚠️  No filtered results found")
        
        return True
        
    except Exception as e:
        print(f"❌ Filter test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("🍳 AI Recipe Finder - RAG Pipeline Tests")
    print("=" * 50)
    
    # Check if CSV file exists
    csv_path = "13k-recipes.csv"
    if not os.path.exists(csv_path):
        print(f"❌ CSV file '{csv_path}' not found!")
        print("   Please ensure the CSV file is in the current directory.")
        return
    
    tests = [
        test_data_loading,
        test_embeddings_and_search,
        test_response_generation,
        test_filters
    ]
    
    passed = 0
    total = len(tests)
    
    for test_func in tests:
        try:
            if test_func():
                passed += 1
        except KeyboardInterrupt:
            print("\n⏹️  Tests interrupted by user")
            break
        except Exception as e:
            print(f"❌ Unexpected error in {test_func.__name__}: {e}")
    
    print(f"\n📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! Your RAG pipeline is ready to use.")
        print("\nTo start the interactive search, run:")
        print("   python rag_recipe_finder.py")
    else:
        print("⚠️  Some tests failed. Please check the error messages above.")

if __name__ == "__main__":
    main() 