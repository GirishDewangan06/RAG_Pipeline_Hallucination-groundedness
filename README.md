# Explainable RAG Pipeline for Hallucination & Groundedness Evaluation

## RAG Pipeline Details

### Pipeline Description

Explainable RAG Pipeline is an evaluation-focused Retrieval-Augmented Generation (RAG) system designed to detect hallucination, measure groundedness score, analyze semantic similarity, and explain token-level influence in LLM-generated responses using SHAP and LIME.

The pipeline combines LangChain, Gemini, ChromaDB, and embedding-based semantic evaluation techniques to improve the reliability, transparency, and interpretability of AI-generated answers.

---

### Developed by:
GIRISH KUMAR DEWANGAN

### Pipeline type:
Explainable Retrieval-Augmented Generation (RAG) Evaluation Pipeline

### Language(s):
Python, Natural Language Processing

### Used for:
- Hallucination Detection
- Groundedness Evaluation
- Semantic Similarity Analysis
- Retrieval Relevance Validation
- Explainable AI for LLM Outputs
- Token Influence Analysis
- AI Reliability Testing

---

# Pipeline Sources

### Repository:
[Colab Notebook Link] https://colab.research.google.com/drive/1IXw7zzwU_hJp6eHtm5vrtBVmHM90MXmy#scrollTo=u2LR7bl7gPEv

---

# Uses

## Direct Use

- RAG response evaluation
- Hallucination detection
- Groundedness scoring
- Semantic similarity analysis
- Retrieval quality validation
- Explainable AI analysis
- Token importance evaluation

---

## Downstream Use

- Enterprise AI evaluation systems
- Internal model testing workflows
- Explainable AI platforms
- AI reliability benchmarking
- LLM observability systems
- Research-oriented GenAI systems

---


# Bias, Risks, and Limitations

- Similarity scores depend on embedding quality
- Hallucination scores are semantic approximations
- Retrieval quality affects evaluation accuracy
- LIME/SHAP explanations may vary across prompts
- Output depends heavily on retrieved context
- Groundedness does not guarantee factual correctness

---

# Recommendations

- Use high-quality retrieved documents
- Validate generated responses manually
- Use structured prompts for better grounding
- Optimize chunking strategy for retrieval quality
- Use low temperature for reduced hallucination

---

# Explainability Framework

The pipeline evaluates:
- Generated Answer
- Retrieved Context
- Ground Truth

using semantic similarity and explainability techniques.

---

# Core Evaluation Function

```python
#Function to Compute Groundedness & Hallucination
def compute_groundedness_and_hallucination(generated_answer, retrieved_context, ground_truth, temperature):
    """Compute how grounded the answer is in the retrieved context and hallucination rate."""
    
    # Compute embeddings
    gen_embed = embedding_model.encode(generated_answer, convert_to_tensor=True)
    ctx_embed = embedding_model.encode(retrieved_context, convert_to_tensor=True)
    gt_embed = embedding_model.encode(ground_truth, convert_to_tensor=True)
    
    # Compute similarities
    context_similarity = util.pytorch_cos_sim(gen_embed, ctx_embed).item()
    ground_truth_similarity = util.pytorch_cos_sim(gen_embed, gt_embed).item()
    
    # Groundedness Score: How well does the generated answer align with retrieved context?
    groundedness_score = context_similarity  # Higher is better
    
    # Hallucination Rate: How much does the answer deviate from ground truth?
    hallucination_rate = 1 - ground_truth_similarity 
    
    #Adjust hallucination rate based on temperature
    hallucination_rate *= (1 + temperature * 0.5) 

    return groundedness_score, min(hallucination_rate, 1.0)
```

---


# Example Evaluation Output

## User Question

```text
How has GST impacted the tax system in India?
```

---

## Gemini Answer

```text
##User Question:-
 How has GST impacted the tax system in India?

##Gemini Answer:-
 Based on the provided documents, GST has significantly impacted the tax system in India by:

*   **Creating a unified common market:** GST is designed as an indirect tax for the whole of India, aiming to create one unified common market.
*   **Improving the tax system:** GST is designed to give India a world-class tax system and improve tax collections.
*   **Ending distortions:** It ends the long-standing distortions of differential treatment of the manufacturing and services sectors.
*   **Facilitating seamless credit:** GST facilitates seamless credit across the entire supply chain and across all States under a common tax base.
*   **Eliminating cascading effects:** It has established a continuous chain of set-off, eliminating the burden of all cascading or pyramiding effects of an indirect tax system.
*   **Reducing production costs:** By avoiding the cascading of taxes (tax-on-tax), GST helps cut down production costs.


```

---

## Ground Truth

```text
GST has replaced a number of Central and State taxes, made India more of a national integrated market, and brought more producers into the tax net.
```

---

# Evaluation Results

| Metric | Score |
|---|---|
| Groundedness Score | 88.12% |
| Hallucination Rate | 15.98% |

---

# Visualization

The pipeline visualizes:
- Groundedness vs Hallucination scatter plots
- Comparative evaluation graphs
- Similarity analysis trends

These visualizations help interpret:
- response reliability,
- retrieval quality,
- hallucination behavior,
- semantic grounding.

  <img width="1266" height="567" alt="image" src="https://github.com/user-attachments/assets/6634161f-8957-4bd8-a7d2-233687f62f63" />


---

# Technical Specifications

## Architecture

- Retrieval-Augmented Generation (RAG)
- Explainable AI Evaluation System
- Embedding-based Semantic Similarity Framework

---

## Hardware

- GPU Recommended
- CPU Supported

---

## Software

- LangChain
- Gemini 2.0 Flash
- ChromaDB
- Sentence Transformers
- SHAP
- LIME
- PyTorch
- Python

---

# Environmental Impact

- Lightweight evaluation framework
- Efficient embedding-based similarity computation
- Reduced computational overhead compared to full fine-tuning systems

---

# Citation

```bibtex
@misc{explainable_rag_pipeline,
  author = {Girish},
  title = {Explainable RAG Pipeline for Hallucination and Groundedness Evaluation},
  year = {2025},
  publisher = {GitHub}
}
```

---

# Pipeline Author

GIRISH KUMAR DEWANGAN

---

# Framework Versions

- LangChain
- ChromaDB
- SHAP
- LIME
- PyTorch
- Sentence Transformers
- Gemini API
