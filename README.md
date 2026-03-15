# Live Comment AI Demos

Small, self-contained Python examples for analysing live YouTube comments with AI.
The repo focuses on simple end-to-end scripts for:

- live moment grouping
- sentiment grouping and scoring
- learned retrieval on top of embeddings

## Quick start

```powershell
pip install openai numpy scikit-learn
$env:OPENAI_API_KEY="your-key"
py -3 .\youtube_live_moment_tracking.py
```

## Scripts

- `youtube_comment_learned_retrieval.py`: embeddings plus LLM reranking for comment retrieval
- `youtube_comment_category_grouping.py`: anchor-based grouping into broad YouTube comment categories
- `youtube_story_moment_grouping.py`: anchor-based grouping into more specific story moments
- `youtube_fan_moment_clustering.py`: cluster YouTube comments and name the resulting fan moments
- `youtube_live_moment_tracking.py`: incrementally assign live YouTube comments into evolving moments
- `youtube_live_moments_with_news.py`: live moment tracking with external news context mixed in
- `youtube_live_moment_learned_retrieval.py`: embedding shortlist plus learned routing for live moments
- `youtube_live_attention_tracking.py`: rolling five-minute attention model across transcript, comments, events, and polls
- `youtube_live_attention_workflow.py`: use an attention snapshot to steer downstream live-workflow outputs
- `youtube_live_narrative_tracking.py`: track competing narrative hypotheses and update belief from events, attention, and polls
- `youtube_live_narrative_workflow.py`: build a compact reasoning packet, generate candidate narratives, critique them, and select the best output
- `review_sentiment_anchor_grouping.py`: simple sentiment grouping with embedding anchors
- `review_sentiment_anchor_scoring.py`: positive-to-negative sentiment scoring with anchor vectors
- `review_embedding_clustering.py`: basic clustering example for review embeddings
