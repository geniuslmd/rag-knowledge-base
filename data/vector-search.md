# Vector Search in Practice

A vector search engine answers one question: given a query vector, which
stored vectors are closest to it? With a few thousand items, the engine
can simply compare the query against every item. This exact search is
slow for millions of items, so most systems use approximate nearest
neighbor (ANN) search, which trades a little accuracy for a large gain in
speed.

## Distance Metrics

Closeness is measured with a distance or similarity function. Cosine
similarity compares only the direction of two vectors, the dot product
also rewards length, and Euclidean (L2) distance measures the straight
line between two points. When all vectors are normalized to unit length,
the three produce the same ranking, which is why many pipelines
normalize vectors before storing them.

## Approximate Index Structures

HNSW (Hierarchical Navigable Small World) builds a layered graph in which
each vector is linked to a few of its neighbors. A search starts in the
sparse top layer and walks greedily toward the query, moving down layer
by layer. A larger search breadth (often called ef) explores more of the
graph, which finds more of the true neighbors but takes longer.

IVF (inverted file) indexes first cluster the vectors, then search only
the clusters closest to the query. Product quantization compresses each
vector into a short code, so far more vectors fit in memory at the cost
of some precision. The quality of an ANN index is usually reported as
the share of the true nearest neighbors it returns, measured against an
exact search.

## Hybrid Search and Filtering

Dense vectors capture meaning but can miss exact terms such as product
codes or rare names. Hybrid search runs a keyword search such as BM25
next to the vector search and merges the two ranked lists, for example
with reciprocal rank fusion, which scores each item by the sum of
1 / (constant + rank) over the lists it appears in. Metadata filters,
such as a date range or a document type, narrow the candidates before or
during the vector search.
